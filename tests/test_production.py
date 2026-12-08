import json
import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

from localclipfactory import captions as cap, config, media, metadata as md, qc
from localclipfactory.db import DB
from localclipfactory.paths import Paths
from localclipfactory.pipeline import Pipeline
from localclipfactory.models import REGISTRY
from test_highlights import FAKE_SERVER, FakeLLM, units

CC = config.DEFAULTS["captions"]
MD = config.DEFAULTS["metadata"]


def transcript(n=6, step=8.5, lang="en"):
    segs = []
    for u in units(n, step):
        toks = u["text"].split()
        d = (u["end"] - u["start"]) / len(toks)
        segs.append({"start": u["start"], "end": u["end"], "text": u["text"],
                     "words": [{"word": t, "start": u["start"] + i * d, "end": u["start"] + (i + 1) * d, "p": 0.9}
                               for i, t in enumerate(toks)]})
    return {"segments": segs, "language_detected": lang}


class Captions(unittest.TestCase):
    def setUp(self):
        self.style = cap.resolve_style(CC)

    def test_gather_words_skips_nonspeech_and_is_relative(self):
        t = transcript(3)
        t["segments"].insert(0, {"start": 0, "end": 1, "text": "*sad music*"})
        w = cap.gather_words(t, 8.5, 25.0)
        self.assertEqual(w[0]["word"], "This"); self.assertAlmostEqual(w[0]["start"], 0.0, places=1)
        self.assertFalse(any("music" in x["word"] for x in w))

    def test_events_respect_lines_and_safe_area(self):
        t = transcript(4)
        words = cap.gather_words(t, 0, 40)
        for width, height in ((1080, 1920), (720, 1280)):
            ev = cap.build_events(words, CC, self.style, width, height, "en")
            st = cap.stats(ev, cap.effective_max_chars(CC, self.style, width, height), self.style, CC, width, height)
            self.assertLessEqual(st["est_max_line_px"], st["safe_width_px"])
            self.assertTrue(all(len(e["lines"]) <= CC["max_lines"] for e in ev))
            self.assertTrue(all(e["end"] > e["start"] for e in ev))
            self.assertTrue(all(a["end"] <= b["start"] + 1e-6 for a, b in zip(ev, ev[1:])))

    def test_ass_and_srt(self):
        d = Path(tempfile.mkdtemp())
        words = cap.gather_words(transcript(2), 0, 20)
        ev = cap.build_events(words, CC, self.style, 1080, 1920, "en")
        cap.write_ass(ev, CC, self.style, 1080, 1920, "en", d / "a.ass"); cap.write_srt(ev, d / "a.srt")
        ass = (d / "a.ass").read_text("utf-8")
        self.assertIn("PlayResX: 1080", ass); self.assertIn("Dialogue: 0,0:00:00.00", ass)
        self.assertIn(f",{int(1080 * 0.12)},{int(1080 * 0.12)},{int(1920 * 0.26)},1", ass)   # safe margins / vertical position
        self.assertIn("1\n00:00:00,000 -->", (d / "a.srt").read_text("utf-8"))

    def test_karaoke_and_escaping(self):
        d = Path(tempfile.mkdtemp())
        style = cap.resolve_style({**CC, "preset": "karaoke"})
        words = [{"word": "{evil}", "start": 0.0, "end": 0.5, "p": 1}, {"word": "back\\slash", "start": 0.5, "end": 1.0, "p": 1}]
        ev = cap.build_events(words, CC, style, 1080, 1920, "en")
        cap.write_ass(ev, CC, style, 1080, 1920, "en", d / "k.ass")
        line = [l for l in (d / "k.ass").read_text().splitlines() if l.startswith("Dialogue")][0]
        self.assertIn("{\\k50}(evil)", line); self.assertIn("back/slash", line)

    def test_old_transcripts_with_special_tokens_are_repaired(self):
        t = {"segments": [{"start": 0, "end": 3, "text": "Hello world [_TT_374]", "words": [
            {"word": "Hello[_TT_374]", "start": 0.0, "end": 0.5, "p": 0.9}, {"word": "[_TT_653]", "start": 0.5, "end": 0.6, "p": 1},
            {"word": "world<|en|>", "start": 0.6, "end": 1.2, "p": 0.9}]}]}
        words = cap.gather_words(t, 0, 3)
        self.assertEqual([w["word"] for w in words], ["Hello", "world"])
        t2 = {"segments": [{"start": 0, "end": 3, "text": "No words here [_TT_9]"}]}      # fallback path (no word timing)
        self.assertEqual([w["word"] for w in cap.gather_words(t2, 0, 3)], ["No", "words", "here"])

    def test_cjk_joins_without_spaces(self):
        words = [{"word": "你好", "start": 0, "end": 0.5, "p": 1}, {"word": "世界", "start": 0.5, "end": 1, "p": 1}]
        ev = cap.build_events(words, CC, self.style, 1080, 1920, "zh")
        self.assertEqual(ev[0]["text"], "你好世界")

    def test_unknown_preset(self):
        with self.assertRaises(ValueError): cap.resolve_style({**CC, "preset": "nope"})


class Metadata(unittest.TestCase):
    CTX = {"source_title": "My Streaming Session", "channel": "Chan", "source_url": "https://youtu.be/x",
           "transcript": "This is sentence number one about the topic. Everyone gets rich today.", "hint": "Craft Dawn client",
           "duration": 24, "start": 10, "end": 34}

    def reply(self, **kw):
        d = {"title": "Sentence about the topic", "summary": "Everyone gets rich today.",
             "hashtags": ["topic", "#Sentence", "madeupword", "topic"], "pinned_comment": "What topic next?"}
        d.update(kw); return json.dumps(d)

    def test_grounded_success_and_hashtag_filter(self):
        r = md.generate(FakeLLM([self.reply()]), self.CTX, MD)
        self.assertTrue(r["grounded"]); self.assertEqual(r["flags"], [])
        self.assertEqual(r["hashtags"], ["#topic", "#Sentence", "#Shorts"])
        self.assertIn("madeupword", r["dropped_hashtags"])
        self.assertIn("Clipped from: My Streaming Session (Chan)\nhttps://youtu.be/x", r["description"])

    def test_ungrounded_retry_then_fallback_flagged(self):
        bad = self.reply(title="Billionaire Dragons Attack Kingdom")
        llm = FakeLLM([bad, bad])
        r = md.generate(llm, self.CTX, MD)
        self.assertEqual(len(llm.calls), 2); self.assertFalse(r["grounded"])
        self.assertTrue(r["flags"]); self.assertNotIn("Dragons", r["title"])
        self.assertTrue(r["title"].startswith("This is sentence number one"))

    def test_ungrounded_then_good_retry(self):
        r = md.generate(FakeLLM([self.reply(title="Dragons conquer everything"), self.reply()]), self.CTX, MD)
        self.assertTrue(r["grounded"]); self.assertEqual(len(r["notes"]), 1)

    def test_invalid_json_twice_falls_back(self):
        r = md.generate(FakeLLM(["nope", "{"]), self.CTX, MD)
        self.assertFalse(r["grounded"]); self.assertTrue(r["flags"])

    def test_title_cleaning(self):
        self.assertEqual(md.clean_title('"Great clip #shorts"', 100), "Great clip")
        self.assertLessEqual(len(md.clean_title("word " * 50, 40)), 40)


class QCDecision(unittest.TestCase):
    def det(self, hard=(), soft=()): return {"hard": list(hard), "soft": list(soft)}

    def test_matrix(self):
        ok = {"decision": "ACCEPT", "scores": {k: 8 for k in qc.QC_KEYS}, "reasoning": "fine"}
        self.assertEqual(qc.decide(self.det(), ok)[0], "ACCEPT")
        self.assertEqual(qc.decide(self.det(hard=["x"]), ok)[0], "REJECT")
        # a model REJECT alone (scores not low) is not final; it needs corroborating low scores
        self.assertEqual(qc.decide(self.det(), {**ok, "decision": "REJECT"})[0], "NEEDS_REVIEW")
        mid = {**ok, "decision": "REJECT", "scores": {k: 5 for k in qc.QC_KEYS}}
        self.assertEqual(qc.decide(self.det(), mid)[0], "NEEDS_REVIEW")
        low = {**ok, "decision": "REJECT", "scores": {**{k: 2 for k in ("hook", "context")}, "interest": 6, "ending": 6,
                                                       "metadata_relevance": 9}}
        self.assertEqual(qc.decide(self.det(), low)[0], "REJECT")
        one_low = {**low, "scores": {**low["scores"], "context": 8}}
        self.assertEqual(qc.decide(self.det(), one_low)[0], "NEEDS_REVIEW")
        # metadata relevance is not a core score: a low value there cannot cause a rejection
        meta_low = {**ok, "decision": "REJECT", "scores": {**ok["scores"], "metadata_relevance": 0}}
        self.assertEqual(qc.decide(self.det(), meta_low)[0], "NEEDS_REVIEW")
        self.assertEqual(qc.decide(self.det(soft=["quiet"]), ok)[0], "NEEDS_REVIEW")
        self.assertEqual(qc.decide(self.det(), {**ok, "decision": "NEEDS_REVIEW"})[0], "NEEDS_REVIEW")
        low = {**ok, "scores": {**ok["scores"], "ending": 2}}
        self.assertEqual(qc.decide(self.det(), low)[0], "NEEDS_REVIEW")

    def test_model_review_validation(self):
        good = json.dumps({"decision": "ACCEPT", "scores": {k: 7 for k in qc.QC_KEYS}, "reasoning": "ok"})
        r = qc.model_review(FakeLLM([good]), "t", {"title": "T", "summary": "S"}, {"soft": [], "hard": []})
        self.assertTrue(r["ok"])
        bad = json.dumps({"decision": "MAYBE", "scores": {k: 7 for k in qc.QC_KEYS}, "reasoning": "?"})
        r = qc.model_review(FakeLLM([bad, bad]), "t", {"title": "T", "summary": "S"}, {"soft": [], "hard": []})
        self.assertFalse(r["ok"]); self.assertEqual(r["decision"], "NEEDS_REVIEW")


def meta_reply(): return json.dumps(Metadata().reply and {"title": "Sentence about the topic", "summary": "Sentence about the topic.",
                                                           "hashtags": ["topic"], "pinned_comment": ""})
def qc_reply(decision="ACCEPT", score=8): return json.dumps({"decision": decision, "scores": {k: score for k in qc.QC_KEYS}, "reasoning": "Looks fine."})


@unittest.skipUnless(shutil.which("ffmpeg") and os.name != "nt", "needs ffmpeg and POSIX shebang")
class ProduceEndToEnd(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp(prefix="lcf m4 "))
        self.paths = Paths(self.home).ensure()
        self.cfg = config.load(self.paths)
        self.cfg["llm"]["startup_timeout_s"] = 20
        self.cfg["render"]["preset"] = "ultrafast"
        d = self.paths.tools / "llama"; d.mkdir()
        exe = d / "llama-server"; exe.write_text(FAKE_SERVER); exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
        self.srv = d
        spec = REGISTRY["qwen2.5-1.5b"]
        mp = self.paths.models / "llm" / spec.filename; mp.parent.mkdir(parents=True); mp.write_bytes(b"gguf-fake")
        (self.paths.models / "manifest.json").write_text(json.dumps({spec.key: {"size": 9, "sha256": "x", "commit": "c"}}))
        self.db = DB(self.paths.db_file)

    def tearDown(self):
        self.db.close(); shutil.rmtree(self.home, ignore_errors=True)

    def video(self, audio=True, name="v.mp4"):
        p = self.home / name
        args = ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=640x360:rate=10:duration=40"]
        if audio: args += ["-f", "lavfi", "-i", "sine=frequency=300:duration=40", "-c:a", "aac", "-shortest"]
        subprocess.run(args + ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(p)], check=True)
        pl = Pipeline(self.paths, self.cfg, self.db)
        vid = pl.process(str(p))
        work = self.paths.video_work_dir(self.vid_dir(vid))
        (work / "transcript.json").write_text(json.dumps(transcript(5)))
        self.db.set_artifact(vid, "transcript", self.paths.rel(work / "transcript.json"))
        t = transcript(5)["segments"]
        cand = {"id": "cabc12345", "start": t[0]["start"], "end": t[2]["end"], "duration": t[2]["end"] - t[0]["start"],
                "title": "Sentence about the topic", "hook": "h", "reason": "r", "scores": {}, "model_score": 70,
                "final_score": 70, "penalties": [], "status": "selected", "rank": 1,
                "transcript": " ".join(s["text"] for s in t[:3])}
        (work / "candidates.json").write_text(json.dumps({"schema": 2, "candidates": [cand]}))
        self.db.set_artifact(vid, "candidates", self.paths.rel(work / "candidates.json"))
        return pl, vid

    def vid_dir(self, vid): return vid
    def replies(self, *r): (self.srv / "replies.json").write_text(json.dumps(list(r)))
    def nreq(self):
        f = self.srv / "requests.log"; return f.read_text().count("\n") if f.exists() else 0

    def test_full_run_skip_and_rerender(self):
        pl, vid = self.video()
        self.replies(meta_reply(), qc_reply())
        res = pl.produce(vid, width=720, say=lambda *_: None)
        self.assertEqual(len(res), 1)
        out = self.paths.abs(res[0]["path"])
        info = media.probe(self.paths, self.cfg, out)
        self.assertEqual((info["video"]["width"], info["video"]["height"]), (720, 1280))
        self.assertIsNotNone(info["audio"]); self.assertAlmostEqual(info["duration"], 25.5, delta=1.0)
        d = self.paths.abs(res[0]["dir"])
        for f in ("clip.mp4", "captions.ass", "captions.srt", "metadata.json", "qc.json", "clip.json"):
            self.assertTrue((d / f).exists(), f)
        self.assertIn(res[0]["decision"], ("ACCEPT", "NEEDS_REVIEW"))
        self.assertEqual(res[0]["title"], "Sentence about the topic")
        self.assertEqual(self.db.list_clips(vid)[0]["cand_id"], "cabc12345")
        self.assertEqual(self.nreq(), 2)
        # unchanged inputs -> nothing re-rendered, no LLM request
        mt = out.stat().st_mtime_ns
        pl.produce(vid, width=720, say=lambda *_: None)
        self.assertEqual(out.stat().st_mtime_ns, mt); self.assertEqual(self.nreq(), 2)
        # new caption preset -> re-render and only QC re-runs (metadata unchanged)
        self.replies(qc_reply())
        pl.produce(vid, width=720, preset="karaoke", say=lambda *_: None)
        self.assertNotEqual(out.stat().st_mtime_ns, mt); self.assertEqual(self.nreq(), 3)
        self.assertIn("\\k", (d / "captions.ass").read_text())
        self.assertEqual(subprocess.run(["pgrep", "-f", str(self.srv / "llama-server")], capture_output=True,
                                        text=True).stdout.strip(), "")

    def test_no_audio_is_rejected_without_model_review(self):
        pl, vid = self.video(audio=False, name="silent.mp4")
        self.replies(meta_reply())
        res = pl.produce(vid, width=720, say=lambda *_: None)
        self.assertEqual(res[0]["decision"], "REJECT")
        self.assertIn("no audio stream", " ".join(res[0]["qc"]["reasons"]))
        self.assertIsNone(res[0]["qc"]["model_review"]); self.assertEqual(self.nreq(), 1)

    def test_model_can_reject(self):
        pl, vid = self.video()
        self.replies(meta_reply(), qc_reply("REJECT", 2))
        res = pl.produce(vid, width=720, say=lambda *_: None)
        self.assertEqual(res[0]["decision"], "REJECT")

    def test_weak_model_reject_goes_to_review(self):
        pl, vid = self.video()
        self.replies(meta_reply(), qc_reply("REJECT", 5))
        res = pl.produce(vid, width=720, say=lambda *_: None)
        self.assertEqual(res[0]["decision"], "NEEDS_REVIEW")
        self.assertIn("not low enough", " ".join(res[0]["qc"]["reasons"]))

    def test_camera_region_puts_the_camera_on_top_and_changes_trigger_rerender(self):
        from localclipfactory import camera
        pl, vid = self.video()
        camera.set_manual(self.paths, vid, [0.55, 0.05, 0.4, 0.4])
        self.replies(meta_reply(), qc_reply())
        res = pl.produce(vid, width=720, say=lambda *_: None)
        d = self.paths.abs(res[0]["dir"])
        self.assertEqual(json.loads((d / "clip.json").read_text())["layout"], "cam_top")
        mt = (d / "clip.mp4").stat().st_mtime_ns
        pl.produce(vid, width=720, say=lambda *_: None)                                   # unchanged -> nothing re-rendered
        self.assertEqual((d / "clip.mp4").stat().st_mtime_ns, mt)
        camera.set_manual(self.paths, vid, [0.05, 0.05, 0.4, 0.4])                        # camera moved -> re-render (+ QC only)
        self.replies(qc_reply())
        pl.produce(vid, width=720, say=lambda *_: None)
        self.assertNotEqual((d / "clip.mp4").stat().st_mtime_ns, mt)
        camera.set_none(self.paths, vid)                                                  # camera switched off -> standard layout
        self.replies(qc_reply())
        pl.produce(vid, width=720, say=lambda *_: None)
        self.assertEqual(json.loads((d / "clip.json").read_text())["layout"], "blur_fit")

    def test_cam_top_without_camera_is_a_clear_error(self):
        from unittest import mock
        from localclipfactory import camera
        from localclipfactory.errors import LCFError
        pl, vid = self.video()
        with mock.patch.object(camera, "available", return_value=None), self.assertRaisesRegex(LCFError, "camera region"):
            pl.produce(vid, layout="cam_top", width=720, say=lambda *_: None)

    def test_auto_layout_without_opencv_falls_back_and_says_so(self):
        from unittest import mock
        from localclipfactory import camera
        pl, vid = self.video()
        self.replies(meta_reply(), qc_reply())
        said = []
        with mock.patch.object(camera, "available", return_value=None):
            pl.produce(vid, width=720, say=said.append)
        self.assertTrue(any("No camera region known" in m for m in said))

    def test_old_candidates_file_is_refused(self):
        pl, vid = self.video()
        f = self.paths.video_work_dir(vid) / "candidates.json"
        d = json.loads(f.read_text()); d["schema"] = 1; f.write_text(json.dumps(d))
        from localclipfactory.errors import LCFError
        with self.assertRaisesRegex(LCFError, "older version"):
            pl.produce(vid, width=720, say=lambda *_: None)

    def test_layouts_and_unknown_layout(self):
        pl, vid = self.video()
        self.replies(meta_reply(), qc_reply())
        pl.produce(vid, width=720, layout="center_crop", skip_qc=True, say=lambda *_: None)
        from localclipfactory.errors import LCFError
        with self.assertRaises(LCFError):
            pl.produce(vid, width=720, layout="face_aware", say=lambda *_: None)


if __name__ == "__main__":
    unittest.main()
