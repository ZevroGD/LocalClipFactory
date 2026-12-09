"""Application core shared by the desktop window and the web GUI: validation, job submission, queries.
Everything here is synchronous and fast; slow work is submitted to the single-worker JobRunner."""
import contextlib
import json
import re
from pathlib import Path

from . import camera as cam_mod, config, live, settings as settings_mod, tools
from .db import DB
from .errors import LCFError
from .models import REGISTRY, ModelManager
from .pipeline import Pipeline
from .gui.jobs import JobRunner, StdoutToJob

ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
VERDICTS = ("good", "bad", "maybe", "clear")

class ApiError(Exception):
    def __init__(self, status: int, message: str, **extra): super().__init__(message); self.status, self.extra = status, extra


class App:
    def __init__(self, paths, token: str):
        self.paths, self.token = paths, token
        self.runner = JobRunner()
        self.server = None
        self.model_updates: dict = {}

    def cfg(self) -> dict: return config.load(self.paths)
    def db(self) -> DB: return DB(self.paths.db_file, recover=False)

    # ---------------------------------------------------------------- reads
    def state(self) -> dict:
        cfg, db = self.cfg(), self.db()
        try:
            videos = []
            for v in db.list_videos():
                n_sel = db.conn.execute("SELECT COUNT(*) FROM candidates WHERE video_id=? AND status='selected'", (v["id"],)).fetchone()[0]
                n_clips = db.conn.execute("SELECT COUNT(*) FROM clips WHERE video_id=?", (v["id"],)).fetchone()[0]
                stages = {s["stage"]: s["status"] for s in db.conn.execute("SELECT stage,status FROM stages WHERE video_id=?", (v["id"],))}
                videos.append({"id": v["id"], "title": v["title"], "channel": v["channel"], "duration": v["duration"],
                               "status": v["status"], "error": v["error"], "stages": stages, "selected": n_sel,
                               "clips": n_clips, "created": v["created"]})
        finally:
            db.close()
        mm = ModelManager(self.paths, cfg)
        keys = ("whisper.model", "whisper.language", "whisper.beam_size", "llm.model", "highlights.final_count",
                "highlights.min_score", "highlights.min_payoff", "highlights.min_hook", "highlights.min_standalone",
                "highlights.max_evaluations", "highlights.min_s", "highlights.max_s", "render.layout",
                "render.camera", "render.cam_game", "captions.preset", "qc.enabled", "metadata.add_shorts_tag")
        settings = {k: _get(cfg, k) for k in keys}
        settings["render.resolution"] = 720 if int(cfg["render"]["width"]) == 720 else 1080
        return {"root": str(self.paths.root), "paths": {"root": str(self.paths.root), "config": str(self.paths.config_file),
                "logs": str(self.paths.logs), "exports": str(self.paths.exports), "models": str(self.paths.models),
                "database": str(self.paths.db_file)}, "model_updates": dict(self.model_updates),
                "tools": tools.status(self.paths, cfg), "models": mm.table(),
                "videos": videos, "jobs": self.runner.snapshot(), "settings": settings,
                "registry": {k: {"kind": s.kind, "license": s.license, "note": s.note, "approx_mb": s.approx_mb}
                             for k, s in REGISTRY.items()}}

    def video(self, vid: str) -> dict:
        db = self.db()
        try:
            v = db.get_video(vid)
            if not v:
                raise ApiError(404, "Unknown video.")
            cands = [json.loads(r["data"]) for r in db.list_candidates(vid)]
            clips = []
            for r in db.list_clips(vid):
                d = json.loads(r["data"] or "{}")
                clips.append({"id": r["cand_id"], "decision": r["decision"], "title": r["title"], "path": r["path"],
                              "metadata": d.get("metadata"), "qc": d.get("qc"), "layout": d.get("layout")})
            fb = {f"{r['kind']}:{r['cand_id']}": {"verdict": r["verdict"], "note": r["note"]} for r in db.list_feedback(vid)}
            arts = db.artifacts(vid)
        finally:
            db.close()
        src = self._source(vid)
        return {"video": dict(v), "candidates": cands, "clips": clips, "feedback": fb, "camera": cam_mod.load(self.paths, vid),
                "has_transcript": "transcript" in arts, "has_source": bool(src),
                "source_url": f"/media/{vid}/source" if src else None}

    def transcript(self, vid: str) -> dict:
        db = self.db()
        try:
            arts = db.artifacts(vid)
        finally:
            db.close()
        if "transcript" not in arts or not self.paths.abs(arts["transcript"]).exists():
            raise ApiError(404, "No transcript yet.")
        t = json.loads(self.paths.abs(arts["transcript"]).read_text("utf-8"))
        return {"model": t.get("model"), "language": t.get("language_detected"),
                "segments": [{"start": s["start"], "end": s["end"], "text": s["text"]} for s in t["segments"][:6000]]}

    def _source(self, vid: str):
        d = self.paths.video_download_dir(vid)
        if d.is_dir():
            for p in sorted(d.glob("source.*")):
                if p.suffix not in (".json", ".part"):
                    return p
        return None

    def log_tail(self, n: int = 200) -> str:
        f = self.paths.logs / "lcf.log"
        if not f.exists():
            return ""
        return "\n".join(f.read_text("utf-8", errors="replace").splitlines()[-n:])

    # ---------------------------------------------------------------- actions
    def _need_models(self, cfg: dict, keys: list[str]) -> None:
        mm = ModelManager(self.paths, cfg)
        missing = [{"key": k, "approx_mb": REGISTRY[k].approx_mb, "license": REGISTRY[k].license, "note": REGISTRY[k].note}
                   for k in keys if not mm.installed(REGISTRY[k])]
        if missing:
            raise ApiError(409, "Models need to be downloaded first.", missing_models=missing)

    def _pipeline(self, job):
        cfg = self.cfg()
        db = self.db()
        return cfg, db, Pipeline(self.paths, cfg, db, progress=job.report)

    def add_video(self, body: dict) -> dict:
        target = str(body.get("target", "")).strip().strip('"')
        if not target:
            raise ApiError(400, "Enter a video URL or a local file path.")
        if not (target.startswith(("http://", "https://")) or Path(target).is_file()):
            raise ApiError(400, "That is neither an http(s) URL nor an existing file.")
        analyse = bool(body.get("analyse", True))
        cfg = self.cfg()
        if analyse and not body.get("models_ok"):
            self._need_models(cfg, [cfg["whisper"]["model"], cfg["llm"]["model"]])

        def work(job):
            _, db, pl = self._pipeline(job)
            try:
                stages = ["Download / prepare"] + (["Transcribe", "Find clips"] if analyse else [])
                job.stage(stages[0], 0, len(stages))
                vid = pl.process(target); job.video_id = vid
                if analyse:
                    job.stage(stages[1], 1, len(stages)); pl.transcribe(vid, say=job.say)
                    job.stage(stages[2], 2, len(stages)); pl.highlights(vid, say=job.say)
            finally:
                db.close()
        return self.runner.submit("add", f"Add: {target[-60:]}", work).to_dict()

    def analyse(self, vid: str, body: dict) -> dict:
        self._known(vid)
        cfg = self.cfg()
        if not body.get("models_ok"):
            self._need_models(cfg, [cfg["whisper"]["model"], cfg["llm"]["model"]])
        force = bool(body.get("force"))

        def work(job):
            _, db, pl = self._pipeline(job)
            try:
                job.video_id = vid
                job.stage("Transcribe", 0, 2); pl.transcribe(vid, force=force, say=job.say)
                job.stage("Find clips", 1, 2); pl.highlights(vid, force=force, say=job.say)
            finally:
                db.close()
        return self.runner.submit("analyse", f"Analyse {vid}", work).to_dict()

    def produce(self, vid: str, body: dict) -> dict:
        self._known(vid)
        clips = body.get("clips") or []
        if not isinstance(clips, list) or not clips or not all(isinstance(c, str) and ID_RE.match(c) for c in clips):
            raise ApiError(400, "Select at least one clip.")
        cfg = self.cfg()
        if not body.get("models_ok"):
            self._need_models(cfg, [cfg["llm"]["model"]])      # metadata (and QC) always use the local LLM
        opts = {"layout": body.get("layout") or None, "preset": body.get("preset") or None,
                "width": body.get("res") or None, "skip_qc": bool(body.get("no_qc")), "force": bool(body.get("force"))}
        if opts["layout"] not in (None, "auto", "blur_fit", "center_crop", "cam_top") or opts["preset"] not in (None, "classic", "bold", "boxed", "karaoke") \
                or opts["width"] not in (None, 720, 1080):
            raise ApiError(400, "Invalid layout / preset / resolution.")

        def work(job):
            _, db, pl = self._pipeline(job)
            try:
                job.video_id = vid
                job.stage("Produce clips", 0, 1)
                pl.produce(vid, clip_ids=clips, say=job.say, **opts)
            finally:
                db.close()
        return self.runner.submit("produce", f"Produce {len(clips)} clip(s) of {vid}", work).to_dict()

    def preview(self, vid: str, cid: str) -> dict:
        """Cut a small 480p preview of a candidate from the source (cached) so it can be opened in any player."""
        self._known(vid)
        if not ID_RE.match(cid):
            raise ApiError(400, "Bad id.")
        db = self.db()
        try:
            row = next((r for r in db.list_candidates(vid) if r["cand_id"] == cid), None)
        finally:
            db.close()
        src = self._source(vid)
        if not row or not src:
            raise ApiError(404, "Candidate or source video not found.")
        start, end = float(row["start"]), float(row["end"])
        out = self.paths.cache / "previews" / f"{vid}_{cid}.mp4"

        def work(job):
            from . import media
            job.video_id = vid
            job.stage("Preview", 0, 1)
            out.parent.mkdir(parents=True, exist_ok=True)
            if not out.exists():
                cfg = self.cfg()
                media._ffmpeg(self.paths, cfg, ["-ss", f"{start:.2f}", "-t", f"{end - start:.2f}", "-i", str(src),
                                                "-vf", "scale=-2:480", "-c:v", "libx264", "-preset", "ultrafast",
                                                "-crf", "28", "-c:a", "aac", "-b:a", "96k"],
                              out, end - start, lambda f: job.report("cutting preview", f))
            job.result = str(out)
        return self.runner.submit("preview", f"Preview {cid}", work).to_dict()

    # ---------------------------------------------------------------- facecam
    def camera_detect(self, vid: str) -> dict:
        self._known(vid)
        if not cam_mod.available(self.paths):
            raise ApiError(409, "Camera detection needs OpenCV (optional, ~100 MB). Install it first, or draw the camera region by hand.",
                           need_opencv=True)

        def work(job):
            _, db, pl = self._pipeline(job)
            try:
                job.video_id = vid; job.stage("Find the camera", 0, 1)
                job.say(cam_mod.describe(pl.camera(vid, force=True, say=job.say)))
            finally:
                db.close()
        return self.runner.submit("camera", f"Find the camera in {vid}", work).to_dict()

    def camera_set(self, vid: str, body: dict) -> dict:
        self._known(vid)
        try:
            if body.get("off"):
                return cam_mod.set_none(self.paths, vid)
            return cam_mod.set_manual(self.paths, vid, body.get("rect"))
        except LCFError as e:
            raise ApiError(400, str(e))

    def camera_frame(self, vid: str) -> str:
        """A still frame (960 px wide PNG) for drawing the camera region by hand."""
        self._known(vid)
        src = self._source(vid)
        if not src:
            raise ApiError(404, "Source video not found.")
        out = self.paths.cache / "previews" / f"{vid}_frame.png"
        if not out.exists():
            from . import proc
            db = self.db()
            try:
                dur = float((db.get_video(vid)["duration"]) or 60)
            finally:
                db.close()
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.stem + ".part.png")
            code, lines = proc.run([tools.find(self.paths, self.cfg(), "ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-ss",
                                    f"{dur * 0.3:.2f}", "-i", str(src), "-frames:v", "1", "-vf", "scale=960:-2", str(tmp)])
            if code != 0 or not tmp.exists():
                raise ApiError(500, "Could not read a frame from the video.")
            tmp.replace(out)
        return str(out)

    def install_opencv(self) -> dict:
        def work(job):
            cam_mod.install_opencv(self.paths, say=job.say)
        return self.runner.submit("opencv", "Install camera detection (OpenCV)", work).to_dict()

    def run_step(self, vid: str, body: dict) -> dict:
        """Run one step (or both analysis steps) with optional per-run overrides: model, language, count, force."""
        self._known(vid)
        step = body.get("step")
        if step not in ("prepare", "transcribe", "highlights", "analyse"):
            raise ApiError(400, "Unknown step.")
        force = bool(body.get("force"))
        cfg = self.cfg()
        wmodel = body.get("whisper_model") or None
        lmodel = body.get("llm_model") or None
        for key, kind in ((wmodel, "whisper"), (lmodel, "llm")):
            if key and (key not in REGISTRY or REGISTRY[key].kind != kind):
                raise ApiError(400, f"Unknown {kind} model: {key}")
        lang = body.get("language") or None
        if lang:
            try:
                settings_mod.validate_value("whisper.language", lang)
            except ValueError as e:
                raise ApiError(400, f"Invalid language: {e}")
        count = body.get("count")
        if count not in (None, "") and (not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= 20):
            raise ApiError(400, "Number of clips must be between 1 and 20.")
        count = count or None
        need = []
        if step in ("transcribe", "analyse"): need.append(wmodel or cfg["whisper"]["model"])
        if step in ("highlights", "analyse"): need.append(lmodel or cfg["llm"]["model"])
        if need and not body.get("models_ok"):
            self._need_models(cfg, need)

        def work(job):
            _, db, pl = self._pipeline(job)
            try:
                job.video_id = vid
                names = {"prepare": ["Prepare"], "transcribe": ["Transcribe"], "highlights": ["Find clips"], "analyse": ["Transcribe", "Find clips"]}[step]
                i = 0
                if step == "prepare":
                    job.stage(names[0], 0, 1); pl.reprocess(vid, force=force)
                    return
                if step in ("transcribe", "analyse"):
                    job.stage(names[i], i, len(names)); i += 1
                    pl.transcribe(vid, model_key=wmodel, language=lang, force=force, say=job.say)
                if step in ("highlights", "analyse"):
                    job.stage(names[i], i, len(names))
                    pl.highlights(vid, model_key=lmodel, count=count, force=force, say=job.say)
            finally:
                db.close()
        title = {"prepare": "Prepare", "transcribe": "Transcribe", "highlights": "Find clips in", "analyse": "Analyse"}[step]
        return self.runner.submit(step, f"{title} {vid}", work).to_dict()

    def remove_video(self, vid: str, delete_files: bool = False) -> dict:
        self._known(vid)
        if self.runner.busy():
            raise ApiError(409, "Wait for running jobs to finish first.")
        db = self.db()
        try:
            db.remove_video(vid)
        finally:
            db.close()
        removed = []
        if delete_files:
            import shutil
            for d in (self.paths.video_download_dir(vid), self.paths.video_work_dir(vid), self.paths.exports / vid):
                if d.is_dir():
                    shutil.rmtree(d, ignore_errors=True); removed.append(d.name)
            for f in (self.paths.cache / "previews").glob(f"{vid}_*"):
                f.unlink(missing_ok=True)
        return {"ok": True, "deleted_folders": removed}

    def check_model_updates(self) -> dict:
        def work(job):
            job.stage("Checking Hugging Face", 0, 1)
            self.model_updates = ModelManager(self.paths, self.cfg()).check_updates()
            job.say("; ".join(f"{k}: {v}" for k, v in self.model_updates.items()) or "No models installed.")
        return self.runner.submit("model_check", "Check models for updates", work).to_dict()

    def install_tools(self) -> dict:
        def work(job):
            cfg = self.cfg()
            with contextlib.redirect_stdout(StdoutToJob(job)):
                tools.install(self.paths, say=job.say)
                tools.install_whisper(self.paths, cfg, say=job.say)
                tools.install_llama(self.paths, cfg, say=job.say)
        return self.runner.submit("tools", "Install tools (FFmpeg, yt-dlp, whisper.cpp, llama.cpp)", work).to_dict()

    def download_model(self, key: str) -> dict:
        if key not in REGISTRY:
            raise ApiError(404, "Unknown model.")

        def work(job):
            ModelManager(self.paths, self.cfg()).ensure(key, say=job.say, progress=lambda f: job.report("downloading", f))
        return self.runner.submit("model", f"Download model {key}", work).to_dict()

    def delete_model(self, key: str) -> dict:
        if key not in REGISTRY:
            raise ApiError(404, "Unknown model.")
        if self.runner.busy():
            raise ApiError(409, "Wait for running jobs to finish first.")
        return {"deleted": ModelManager(self.paths, self.cfg()).delete(key)}

    def feedback(self, body: dict) -> dict:
        vid, cid, kind, verdict = (str(body.get(k, "")) for k in ("video_id", "cand_id", "kind", "verdict"))
        if not (ID_RE.match(vid) and ID_RE.match(cid)) or kind not in ("candidate", "clip") or verdict not in VERDICTS:
            raise ApiError(400, "Invalid feedback.")
        note = str(body.get("note", ""))[:500]
        db = self.db()
        try:
            if not db.get_video(vid):
                raise ApiError(404, "Unknown video.")
            if verdict == "clear":
                db.clear_feedback(vid, cid, kind)
            else:
                cand = next((json.loads(r["data"]) for r in db.list_candidates(vid) if r["cand_id"] == cid), None)
                snap = {"candidate": cand}
                if kind == "clip":
                    row = next((r for r in db.list_clips(vid) if r["cand_id"] == cid), None)
                    snap["clip"] = json.loads(row["data"]) if row else None
                if kind == "candidate" and cand is None:
                    raise ApiError(404, "Unknown candidate.")
                db.set_feedback(vid, cid, kind, verdict, note, snap)
        finally:
            db.close()
        return {"ok": True}

    def set_config(self, body: dict) -> dict:
        try:
            keys = settings_mod.save(self.paths, body)
        except ValueError as e:
            raise ApiError(400, str(e))
        except LCFError as e:
            raise ApiError(400, str(e))
        if "logging.level" in keys:
            self._apply_logging()
        return {"ok": True, "saved": keys}

    def settings_all(self) -> list[dict]:
        return settings_mod.describe_all(self.cfg())

    def reset_settings(self, keys: list) -> dict:
        try:
            done = settings_mod.reset(self.paths, [str(k) for k in keys])
        except (ValueError, LCFError) as e:
            raise ApiError(400, str(e))
        if "logging.level" in done:
            self._apply_logging()
        return {"ok": True, "reset": done}

    def _apply_logging(self) -> None:
        from . import log as logsetup
        lvl = self.cfg()["logging"]["level"]
        logsetup.setup(self.paths, lvl, debug=(lvl == "DEBUG"))

    def set_debug(self, on: bool) -> dict:
        return self.set_config({"logging.level": "DEBUG" if on else "INFO"})

    def _known(self, vid: str) -> None:
        if not ID_RE.match(vid):
            raise ApiError(400, "Bad id.")
        db = self.db()
        try:
            if not db.get_video(vid):
                raise ApiError(404, "Unknown video.")
        finally:
            db.close()


def _get(cfg: dict, dotted: str):
    sec, key = dotted.split(".")
    return cfg[sec][key]
