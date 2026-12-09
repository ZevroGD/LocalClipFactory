"""Milestone 1 pipeline: acquire -> probe -> audio -> proxy. Each stage is resumable and idempotent."""
import hashlib
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Callable, Optional

from . import camera as cam_mod, captions as cap, live, downloader, highlights as hl, media, metadata as md, qc as qcm, render as rd, transcribe as tr
from .llm import LlamaServer
from .models import ModelManager
from .errors import LCFError, VideoUnavailable

log = logging.getLogger("lcf.pipeline")
RENDER_VERSION = 3      # bump when rendering/caption logic changes so existing clips are re-rendered
Progress = Callable[[str, float], None]   # (label, 0..1)


class Pipeline:
    def __init__(self, paths, cfg, db, progress: Optional[Progress] = None):
        self.paths, self.cfg, self.db = paths, cfg, db
        self.progress = progress or (lambda label, f: None)

    # ---- entry points -------------------------------------------------
    def process(self, target: str, force: bool = False) -> str:
        """target is a URL or an existing local file. Returns the video id."""
        local = Path(target)
        if local.is_file():
            vid = "local-" + hashlib.sha1(str(local.resolve()).encode()).hexdigest()[:10]
            self.db.upsert_video(vid, str(local.resolve()), title=local.stem)
            acquire = lambda: self._copy_local(vid, local)
        else:
            info = downloader.fetch_info(self.paths, self.cfg, target)
            vid = info["id"]
            limit = self.cfg["limits"]["max_video_duration_s"]
            if info["duration"] > limit:
                raise VideoUnavailable(f"video is {info['duration']/60:.0f} min; limit is {limit/60:.0f} min "
                                       f"(limits.max_video_duration_s)")
            self.db.upsert_video(vid, target, info["title"], info["channel"], info["duration"])
            acquire = lambda: downloader.download(self.paths, self.cfg, target,
                                                  self.paths.video_download_dir(vid),
                                                  lambda f: self.progress("download", f))
        self._run(vid, acquire, force)
        return vid

    def reprocess(self, vid: str, force: bool = False) -> str:
        """Run the preparation stages again for a known video (download / copy, probe, audio, proxy)."""
        row = self.db.get_video(vid)
        if not row:
            raise LCFError(f"Unknown video {vid}.")
        source = row["source"]
        if vid.startswith("local-"):
            orig = Path(source)
            existing = self._find_source(vid)
            if not orig.is_file() and existing:
                acquire = lambda: existing                      # the original file moved: use our copy
            elif orig.is_file():
                acquire = lambda: self._copy_local(vid, orig)
            else:
                raise LCFError("The original file and our copy are both gone; add the video again.")
        else:
            acquire = lambda: downloader.download(self.paths, self.cfg, source, self.paths.video_download_dir(vid),
                                                  lambda f: self.progress("download", f))
        self._run(vid, acquire, force)
        return vid

    # ---- stages --------------------------------------------------------
    def _run(self, vid: str, acquire, force: bool) -> None:
        work = self.paths.video_work_dir(vid)
        work.mkdir(parents=True, exist_ok=True)
        self.db.set_video_status(vid, "processing")
        try:
            src = self._stage(vid, "download", force, None, acquire)
            self.db.set_artifact(vid, "source", self.paths.rel(src))
            meta_path = work / "metadata.json"
            meta = self._stage(vid, "probe", force, meta_path, lambda: self._probe(src, meta_path))
            self.db.upsert_video(vid, self.db.get_video(vid)["source"], duration=meta["duration"])
            dur = meta["duration"]
            if not meta["audio"]:
                log.warning("%s has no audio stream; skipping audio extraction", vid)
            else:
                wav = work / "audio.wav"
                self._stage(vid, "audio", force, wav, lambda: self._audio(src, wav, dur))
                self.db.set_artifact(vid, "audio", self.paths.rel(wav))
            proxy = work / "proxy.mp4"
            self._stage(vid, "proxy", force, proxy, lambda: self._proxy(src, proxy, dur))
            self.db.set_artifact(vid, "proxy", self.paths.rel(proxy))
            self.db.set_artifact(vid, "metadata", self.paths.rel(meta_path))
            self.db.set_video_status(vid, "ready")
        except (LCFError, KeyboardInterrupt, Exception) as e:
            self.db.set_video_status(vid, "failed", str(e) or type(e).__name__)
            raise

    def _stage(self, vid, name, force, output: Optional[Path], fn):
        """Skip if recorded done and output still exists; otherwise run and record."""
        st = self.db.get_stage(vid, name)
        if not force and st and st["status"] == "done":
            if name == "download":
                existing = self._find_source(vid)
                if existing:
                    log.info("%s: stage %s already done", vid, name)
                    return existing
            elif output and output.exists():
                log.info("%s: stage %s already done", vid, name)
                return json.loads(output.read_text("utf-8")) if output.suffix == ".json" else output
        self.db.stage_start(vid, name)
        try:
            result = fn()
        except BaseException as e:
            self.db.stage_finish(vid, name, error=str(e) or type(e).__name__)
            raise
        self.db.stage_finish(vid, name)
        return result

    def _find_source(self, vid) -> Optional[Path]:
        d = self.paths.video_download_dir(vid)
        for p in sorted(d.glob("source.*")) if d.exists() else []:
            if p.suffix not in (".json", ".part"):
                return p
        return None

    def _copy_local(self, vid, src: Path) -> Path:
        d = self.paths.video_download_dir(vid)
        d.mkdir(parents=True, exist_ok=True)
        dst = d / ("source" + src.suffix.lower())
        if not dst.exists():
            part = dst.with_name(dst.name + ".part")
            shutil.copy2(src, part)          # original is only read, never modified
            part.replace(dst)
        return dst

    def _probe(self, src: Path, out: Path) -> dict:
        meta = media.probe(self.paths, self.cfg, src)
        meta["source_file"] = src.name
        out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta

    def _audio(self, src, out, dur):
        media.extract_audio(self.paths, self.cfg, src, out, dur, lambda f: self.progress("audio", f))

    def _proxy(self, src, out, dur):
        media.make_proxy(self.paths, self.cfg, src, out, dur, lambda f: self.progress("proxy", f))

    # ---- Milestone 2: transcription ------------------------------------
    def transcribe(self, vid: str, model_key: Optional[str] = None, language: Optional[str] = None,
                   force: bool = False, say=print) -> dict:
        """Transcribe processing/<id>/audio.wav. Re-runs only if missing, forced, or model/language changed."""
        w = self.cfg["whisper"]
        model_key = model_key or w["model"]
        if language:
            w["language"] = language
        arts = self.db.artifacts(vid)
        if "audio" not in arts:
            raise LCFError(f"{vid} has no extracted audio (run `process` first; the video may have no audio track).")
        wav = self.paths.abs(arts["audio"])
        if not wav.exists():
            raise LCFError(f"Audio file missing: {arts['audio']}. Re-run `process --force`.")
        out = self.paths.video_work_dir(vid) / "transcript.json"
        st = self.db.get_stage(vid, "transcribe")
        if not force and st and st["status"] == "done" and out.exists():
            cur = json.loads(out.read_text("utf-8"))
            if cur.get("model") == model_key and cur.get("language_requested") == w["language"]:
                log.info("%s: transcript already done", vid)
                self.db.set_artifact(vid, "transcript", self.paths.rel(out))
                return cur
        mm = ModelManager(self.paths, self.cfg)
        model_path = mm.ensure(model_key, say=say, progress=lambda f: self.progress("model", f))
        live.set_task(f"Transcribing the audio with whisper.cpp (model {model_key}); text appears as it is decoded")
        self.db.stage_start(vid, "transcribe")
        try:
            result = tr.transcribe(self.paths, self.cfg, wav, model_path, model_key, out,
                                   lambda f: self.progress("whisper", f))
        except BaseException as e:
            self.db.stage_finish(vid, "transcribe", error=str(e) or type(e).__name__)
            raise
        self.db.stage_finish(vid, "transcribe")
        self.db.set_artifact(vid, "transcript", self.paths.rel(out))
        return result

    # ---- Milestone 3: highlight detection ------------------------------
    def highlights(self, vid: str, model_key: Optional[str] = None, count: Optional[int] = None,
                   force: bool = False, say=print, confirm=None) -> dict:
        """Transcript -> ranked clip candidates (candidates.json + DB). Skipped if inputs and settings are unchanged."""
        hc = self.cfg["highlights"]
        if count:
            hc["final_count"] = count
        model_key = model_key or self.cfg["llm"]["model"]
        arts = self.db.artifacts(vid)
        if "transcript" not in arts or not self.paths.abs(arts["transcript"]).exists():
            raise LCFError(f"{vid} has no transcript. Run `transcribe` first.")
        tpath = self.paths.abs(arts["transcript"])
        transcript = json.loads(tpath.read_text("utf-8"))
        meta = json.loads(self.paths.abs(arts["metadata"]).read_text("utf-8")) if "metadata" in arts else {}
        has_audio = "audio" in arts and self.paths.abs(arts["audio"]).exists()
        fingerprint = hashlib.sha1(json.dumps([hashlib.sha1(tpath.read_bytes()).hexdigest(), model_key, hc, self.cfg["llm"]["ctx"]],
                                              sort_keys=True).encode()).hexdigest()
        out = self.paths.video_work_dir(vid) / "candidates.json"
        st = self.db.get_stage(vid, "highlights")
        if not force and st and st["status"] == "done" and out.exists():
            cur = json.loads(out.read_text("utf-8"))
            if cur.get("fingerprint") == fingerprint:
                log.info("%s: highlights already done", vid)
                return cur
        mm = ModelManager(self.paths, self.cfg)
        model_path = mm.ensure(model_key, say=say, progress=lambda f: self.progress("model", f), confirm=confirm)
        self.db.stage_start(vid, "highlights")
        try:
            with LlamaServer(self.paths, self.cfg, model_path) as llm:
                result = hl.analyse(transcript["segments"], float(meta.get("duration") or 0), has_audio, hc, llm,
                                    model_key, lambda f: self.progress("analyse", f))
        except BaseException as e:
            self.db.stage_finish(vid, "highlights", error=str(e) or type(e).__name__)
            raise
        result["fingerprint"] = fingerprint
        part = out.with_suffix(".json.part")
        part.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(part, out)
        self.db.replace_candidates(vid, result["candidates"])
        self.db.set_artifact(vid, "candidates", self.paths.rel(out))
        self.db.stage_finish(vid, "highlights")
        return result

    # ---- facecam detection ---------------------------------------------
    def camera(self, vid: str, force: bool = False, say=print) -> dict:
        """Find the streamer's webcam overlay (OpenCV, optional). A rectangle drawn by the user is never overwritten
        unless force=True. Result: processing/<id>/camera.json."""
        existing = cam_mod.load(self.paths, vid)
        if existing and not force and (existing.get("manual") or existing.get("found") is not None):
            return existing
        arts = self.db.artifacts(vid)
        if "source" not in arts or "metadata" not in arts:
            raise LCFError(f"{vid} has not been prepared yet (run `process` first).")
        meta = json.loads(self.paths.abs(arts["metadata"]).read_text("utf-8"))
        self.db.stage_start(vid, "camera")
        try:
            res = cam_mod.detect(self.paths, self.cfg, vid, self.paths.abs(arts["source"]), float(meta["duration"]),
                                 lambda f: self.progress("camera", f))
        except BaseException as e:
            self.db.stage_finish(vid, "camera", error=str(e) or type(e).__name__)
            raise
        self.db.stage_finish(vid, "camera")
        self.db.set_artifact(vid, "camera", self.paths.rel(cam_mod.path_for(self.paths, vid)))
        say(cam_mod.describe(res))
        return res

    # ---- Milestone 4: clip production ----------------------------------
    def produce(self, vid: str, clip_ids=None, count=None, layout=None, preset=None, width=None,
                skip_qc=False, force=False, say=print, confirm=None) -> list[dict]:  # noqa: D401
        """Render selected candidates to vertical captioned MP4s, then generate metadata and run QC.
        Phase 1 (FFmpeg only) renders every clip; phase 2 loads the LLM once for metadata + QC of all clips, so a
        heavy AI model and heavy FFmpeg work never run at the same time. Each stage is skipped if its inputs are
        unchanged (fingerprints in clip.json)."""
        import copy
        cfg = copy.deepcopy(self.cfg)
        if layout: cfg["render"]["layout"] = layout
        if preset: cfg["captions"]["preset"] = preset
        if width:
            cfg["render"]["width"], cfg["render"]["height"] = (720, 1280) if int(width) == 720 else (1080, 1920)
        if skip_qc: cfg["qc"]["enabled"] = False
        arts = self.db.artifacts(vid)
        for need in ("candidates", "transcript", "source"):
            if need not in arts or not self.paths.abs(arts[need]).exists():
                raise LCFError(f"{vid} has no {need}. Run `highlights {vid}` first." if need != "source" else f"{vid}: source missing.")
        cdata = json.loads(self.paths.abs(arts["candidates"]).read_text("utf-8"))
        if cdata.get("schema") != 2:
            raise LCFError(f"{vid}: candidates.json comes from an older version of the clip finder. "
                           f"Run `highlights {vid}` again before `produce`.")
        cands = cdata["candidates"]
        if clip_ids:
            chosen = [c for c in cands if c["id"] in clip_ids]
            missing = set(clip_ids) - {c["id"] for c in chosen}
            if missing:
                raise LCFError(f"Unknown clip id(s): {', '.join(sorted(missing))}. See candidates.json or `highlights`.")
            bad = [c["id"] for c in chosen if c["status"] == "rejected"]
            if bad:
                raise LCFError(f"Clip(s) {', '.join(bad)} failed the highlight checks and cannot be produced.")
        else:
            chosen = [c for c in cands if c["status"] == "selected"]
            if count: chosen = chosen[:count]
        if not chosen:
            raise LCFError("No clip cleared the quality bar, so nothing is selected. Pick one manually with --clip <id> (see `highlights`), or lower highlights.min_score in config.json.")
        src = self.paths.abs(arts["source"])
        tpath = self.paths.abs(arts["transcript"])
        transcript = json.loads(tpath.read_text("utf-8"))
        meta = json.loads(self.paths.abs(arts["metadata"]).read_text("utf-8"))
        video = self.db.get_video(vid)
        vdur = float(meta["duration"])
        has_audio = bool(meta.get("audio"))
        sw, sh = meta["video"]["width"], meta["video"]["height"]
        rc, cc = cfg["render"], cfg["captions"]
        style = cap.resolve_style(cc)
        W, H = int(rc["width"]), int(rc["height"])
        camera = None
        if rc["layout"] in ("auto", "cam_top") and rc["camera"] != "off":
            camera = cam_mod.load(self.paths, vid)
            if camera is None and cam_mod.available(self.paths):
                say("Looking for the facecam ...")
                try:
                    camera = self.camera(vid, say=say)
                except LCFError as e:
                    say(f"Camera detection skipped: {e}")
            elif camera is None and rc["layout"] == "auto":
                say("No camera region known (OpenCV not installed): using the standard layout. You can draw the camera region by hand.")
            if camera is not None and not camera.get("found"):
                camera = None
        if rc["layout"] == "cam_top" and camera is None:
            raise LCFError("The 'cam_top' layout needs a camera region: detect it (install OpenCV first) or draw it by hand "
                           "(GUI: Adjust camera).")
        tsha = hashlib.sha1(tpath.read_bytes()).hexdigest()
        results = []

        def sha(obj): return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()

        # ---- phase 1: render
        for i, c in enumerate(chosen, 1):
            d = self.paths.exports / vid / c["id"]
            d.mkdir(parents=True, exist_ok=True)
            state_path = d / "clip.json"
            st = json.loads(state_path.read_text("utf-8")) if state_path.exists() else {}
            ss = max(0.0, c["start"] - rc["pad_start_s"])
            end_t = min(vdur, c["end"] + rc["pad_end_s"])
            rfp = sha([RENDER_VERSION, camera, c["start"], c["end"], rc, cc if cc["enabled"] else None, style, tsha, src.stat().st_size, W, H])
            mp4, ass, srt = d / "clip.mp4", d / "captions.ass", d / "captions.srt"
            words = cap.gather_words(transcript, c["start"] - 0.05, c["end"] + 0.1) if cc["enabled"] else []
            # word times in gather_words are relative to its `a`; shift so they are relative to the clip start `ss`
            shift = (c["start"] - 0.05) - ss
            for w in words: w["start"] += shift; w["end"] += shift
            events, cstats = [], None
            if cc["enabled"]:
                events = cap.build_events(words, cc, style, W, H, transcript.get("language_detected"))
                cap.write_ass(events, cc, style, W, H, transcript.get("language_detected"), ass)
                cap.write_srt(events, srt)
                cstats = cap.stats(events, cap.effective_max_chars(cc, style, W, H), style, cc, W, H)
            if not force and st.get("render_fp") == rfp and mp4.exists():
                say(f"[{i}/{len(chosen)}] {c['id']}: render up to date")
            else:
                say(f"[{i}/{len(chosen)}] rendering {c['id']} ({end_t - ss:.0f}s) ...")
                live.set_task(f"Rendering clip {c['id']} ({end_t - ss:.0f}s) with FFmpeg")
                used = rd.render(self.paths, cfg, src, mp4, ss, end_t - ss, layout, sw, sh,
                                 ass if cc["enabled"] and events else None, has_audio,
                                 lambda f: self.progress("render", f), camera)
                st.update(render_fp=rfp, layout=used, qc_fp=None)
            st.update(ss=ss, end=end_t, caption_stats=cstats)
            confs = [w["p"] for w in words if "p" in w]
            st["word_conf"] = round(sum(confs) / len(confs), 3) if confs else None
            state_path.write_text(json.dumps(st, indent=1), encoding="utf-8")
            results.append({"cand": c, "dir": d, "state": st, "mp4": mp4, "state_path": state_path})
            self.db.save_clip(vid, c["id"], None, self.paths.rel(mp4), c["title"], {"stage": "rendered"})

        # ---- phase 2: metadata + QC with one LLM session
        need_llm = [r for r in results if force or r["state"].get("meta_fp") is None or
                    (cfg["qc"]["enabled"] and r["state"].get("qc_fp") is None) or
                    r["state"].get("meta_model") != self.cfg["llm"]["model"]]
        ctxmgr = None
        llm = None
        try:
            if need_llm or any(not (r["dir"] / "metadata.json").exists() for r in results):
                model_key = self.cfg["llm"]["model"]
                mm = ModelManager(self.paths, self.cfg)
                mpath = mm.ensure(model_key, say=say, progress=lambda f: self.progress("model", f), confirm=confirm)
                ctxmgr = LlamaServer(self.paths, self.cfg, mpath)
                llm = ctxmgr.__enter__()
            for i, r in enumerate(results, 1):
                c, d, st = r["cand"], r["dir"], r["state"]
                model_key = self.cfg["llm"]["model"]
                mfp = sha([c["transcript"], video["title"], video["channel"], c["title"], c["hook"], cfg["metadata"],
                           model_key])
                mpath_ = d / "metadata.json"
                if not force and st.get("meta_fp") == mfp and mpath_.exists():
                    md_ = json.loads(mpath_.read_text("utf-8"))
                else:
                    say(f"[{i}/{len(results)}] metadata for {c['id']} ...")
                    live.set_task(f"Writing title, description and hashtags for clip {c['id']}")
                    ctx = {"source_title": video["title"] or "", "channel": video["channel"], "source_url": video["source"],
                           "transcript": c["transcript"], "hint": c["title"], "duration": c["duration"],
                           "start": c["start"], "end": c["end"]}
                    md_ = md.generate(llm, ctx, cfg["metadata"])
                    mpath_.write_text(json.dumps(md_, ensure_ascii=False, indent=1), encoding="utf-8")
                    st.update(meta_fp=mfp, meta_model=model_key, qc_fp=None)
                r["meta"] = md_
                qpath = d / "qc.json"
                qfp = sha([st["render_fp"], mfp, cfg["qc"], model_key])
                if not cfg["qc"]["enabled"]:
                    decision, qcdata = None, None
                elif not force and st.get("qc_fp") == qfp and qpath.exists():
                    qcdata = json.loads(qpath.read_text("utf-8")); decision = qcdata["decision"]
                else:
                    say(f"[{i}/{len(results)}] quality check for {c['id']} ...")
                    live.set_task(f"Quality review of clip {c['id']}")
                    det = qcm.deterministic(self.paths, cfg, r["mp4"], st["end"] - st["ss"], st.get("caption_stats"), c,
                                            st.get("word_conf"), md_)
                    review = qcm.model_review(llm, c["transcript"], md_, det) if llm and not det["hard"] else None
                    decision, reasons = qcm.decide(det, review, cfg["qc"], md_.get("grounded", True))
                    qcdata = {"decision": decision, "reasons": reasons, "deterministic": det, "model_review": review,
                              "note": "Scores are estimated quality, not predicted views; AI judgements are not objective."}
                    qpath.write_text(json.dumps(qcdata, ensure_ascii=False, indent=1), encoding="utf-8")
                    st["qc_fp"] = qfp
                r["state_path"].write_text(json.dumps(st, indent=1), encoding="utf-8")
                self.db.save_clip(vid, c["id"], decision, self.paths.rel(r["mp4"]), md_["title"],
                                  {"metadata": md_, "qc": qcdata, "layout": st.get("layout")})
                r["decision"], r["qc"] = decision, qcdata
                live.emit("clip", id=c["id"], decision=decision, title=md_["title"])
        finally:
            if ctxmgr:
                ctxmgr.__exit__(None, None, None)
        return [{"id": r["cand"]["id"], "decision": r.get("decision"), "title": r["meta"]["title"],
                 "path": self.paths.rel(r["mp4"]), "dir": self.paths.rel(r["dir"]), "qc": r.get("qc"),
                 "meta": r["meta"]} for r in results]
