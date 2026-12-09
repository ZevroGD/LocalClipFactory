import json
import os
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from localclipfactory import config, live
from localclipfactory.core import ApiError, App
from localclipfactory.db import DB
from localclipfactory.errors import LCFError
from localclipfactory.models import REGISTRY
from localclipfactory.paths import Paths
from localclipfactory.pipeline import Pipeline


def wait(app, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        js = list(app.runner.jobs.values())
        if js and all(j.status not in ("queued", "running") for j in js):
            return js
        time.sleep(0.1)
    raise AssertionError("jobs did not finish")


def install_models(paths, *keys):
    man = {}
    for k in keys:
        s = REGISTRY[k]; p = paths.models / s.kind / s.filename; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b"x")
        man[k] = {"size": 1, "sha256": "x", "commit": "c"}
    (paths.models / "manifest.json").write_text(json.dumps(man))


class Actions(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp(prefix="lcf core "))
        self.paths = Paths(self.home).ensure(); config.load(self.paths); DB(self.paths.db_file).close()
        self.app = App(self.paths, "")

    def tearDown(self):
        self.app.runner.shutdown(); shutil.rmtree(self.home, ignore_errors=True)

    def video(self):
        if not shutil.which("ffmpeg"): self.skipTest("needs ffmpeg")
        p = self.home / "my clip.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=5:duration=4", "-f", "lavfi", "-i", "sine=frequency=300:duration=4",
                        "-c:v", "libx264", "-c:a", "aac", "-shortest", str(p)], check=True)
        db = DB(self.paths.db_file, recover=False)
        vid = Pipeline(self.paths, config.load(self.paths), db).process(str(p)); db.close()
        return vid, p

    # ---- single steps with per-run overrides
    def test_step_validation(self):
        db = DB(self.paths.db_file, recover=False); db.upsert_video("v1", "src"); db.close()
        bad = [{"step": "nope"}, {"step": "transcribe", "whisper_model": "qwen2.5-1.5b"}, {"step": "highlights", "llm_model": "tiny"},
               {"step": "highlights", "count": 0}, {"step": "highlights", "count": 99}, {"step": "highlights", "count": "5"},
               {"step": "transcribe", "language": "english"}, {"step": "transcribe", "whisper_model": "../x"}]
        for body in bad:
            with self.assertRaises(ApiError, msg=str(body)) as cm:
                self.app.run_step("v1", {**body, "models_ok": True})
            self.assertEqual(cm.exception.status, 400)
        with self.assertRaises(ApiError) as cm: self.app.run_step("nope", {"step": "prepare"})
        self.assertEqual(cm.exception.status, 404)

    def test_missing_models_follow_the_chosen_overrides(self):
        db = DB(self.paths.db_file, recover=False); db.upsert_video("v1", "src"); db.close()
        with self.assertRaises(ApiError) as cm: self.app.run_step("v1", {"step": "transcribe", "whisper_model": "tiny"})
        self.assertEqual([m["key"] for m in cm.exception.extra["missing_models"]], ["tiny"])
        with self.assertRaises(ApiError) as cm: self.app.run_step("v1", {"step": "analyse", "whisper_model": "base.en", "llm_model": "qwen2.5-3b"})
        self.assertEqual({m["key"] for m in cm.exception.extra["missing_models"]}, {"base.en", "qwen2.5-3b"})
        with self.assertRaises(ApiError) as cm: self.app.run_step("v1", {"step": "prepare"}) if False else self.app.run_step("v1", {"step": "highlights"})
        self.assertEqual([m["key"] for m in cm.exception.extra["missing_models"]], ["qwen2.5-1.5b"])

    def test_overrides_reach_the_pipeline(self):
        db = DB(self.paths.db_file, recover=False); db.upsert_video("v1", "src"); db.close()
        calls = {}
        with mock.patch.object(Pipeline, "transcribe", lambda self, vid, **kw: calls.setdefault("t", kw)), \
             mock.patch.object(Pipeline, "highlights", lambda self, vid, **kw: calls.setdefault("h", kw)):
            self.app.run_step("v1", {"step": "analyse", "whisper_model": "tiny", "llm_model": "qwen2.5-3b", "language": "it", "count": 3, "force": True, "models_ok": True})
            self.assertEqual(wait(self.app)[0].status, "done")
        self.assertEqual((calls["t"]["model_key"], calls["t"]["language"], calls["t"]["force"]), ("tiny", "it", True))
        self.assertEqual((calls["h"]["model_key"], calls["h"]["count"], calls["h"]["force"]), ("qwen2.5-3b", 3, True))

    def test_single_steps_run_only_that_step(self):
        db = DB(self.paths.db_file, recover=False); db.upsert_video("v1", "src"); db.close()
        seen = []
        with mock.patch.object(Pipeline, "transcribe", lambda self, vid, **kw: seen.append("t")), \
             mock.patch.object(Pipeline, "highlights", lambda self, vid, **kw: seen.append("h")):
            self.app.run_step("v1", {"step": "transcribe", "models_ok": True}); wait(self.app)
            self.app.runner.clear_finished()
            self.app.run_step("v1", {"step": "highlights", "models_ok": True}); wait(self.app)
        self.assertEqual(seen, ["t", "h"])

    def test_prepare_step_redoes_the_preparation(self):
        vid, src = self.video()
        proxy = self.paths.video_work_dir(vid) / "proxy.mp4"; mt = proxy.stat().st_mtime_ns
        self.app.run_step(vid, {"step": "prepare"}); self.assertEqual(wait(self.app)[0].status, "done")
        self.assertEqual(proxy.stat().st_mtime_ns, mt)                                  # already done: skipped
        self.app.runner.clear_finished()
        self.app.run_step(vid, {"step": "prepare", "force": True}); self.assertEqual(wait(self.app)[0].status, "done")
        self.assertNotEqual(proxy.stat().st_mtime_ns, mt)
        src.unlink()                                                                    # the original file moved away
        self.app.runner.clear_finished()
        self.app.run_step(vid, {"step": "prepare", "force": True}); self.assertEqual(wait(self.app)[0].status, "done")

    # ---- produce force, removal, updates, debug logging
    def test_produce_force_is_passed_on(self):
        vid, _ = self.video(); install_models(self.paths, "qwen2.5-1.5b")
        got = {}
        with mock.patch.object(Pipeline, "produce", lambda self, v, **kw: got.update(kw) or []):
            self.app.produce(vid, {"clips": ["cabc1"], "force": True}); wait(self.app)
        self.assertTrue(got["force"])

    def test_remove_video_keeps_ratings_and_can_delete_files(self):
        vid, p = self.video()
        db = DB(self.paths.db_file, recover=False)
        db.replace_candidates(vid, [{"id": "cabc1", "start": 1, "end": 2, "title": "t", "status": "selected", "final_score": 5}])
        db.set_feedback(vid, "cabc1", "candidate", "good", "", {"x": 1}); db.close()
        (self.paths.exports / vid).mkdir(parents=True, exist_ok=True)
        r = self.app.remove_video(vid, delete_files=True)
        self.assertEqual(set(r["deleted_folders"]), {vid})
        self.assertEqual([v["id"] for v in self.app.state()["videos"]], [])
        db = DB(self.paths.db_file, recover=False)
        self.assertEqual(len(db.list_feedback(vid)), 1); self.assertEqual(db.list_candidates(vid), []); db.close()
        self.assertFalse(self.paths.video_download_dir(vid).exists()); self.assertFalse(self.paths.video_work_dir(vid).exists())
        self.assertTrue(p.exists())                                                     # the user's own file is never touched
        # adding it again works
        self.app.add_video({"target": str(p), "analyse": False}); self.assertEqual(wait(self.app)[0].status, "done")
        self.assertEqual([v["status"] for v in self.app.state()["videos"]], ["ready"])

    def test_remove_refused_while_a_job_runs(self):
        db = DB(self.paths.db_file, recover=False); db.upsert_video("v1", "src"); db.close()
        gate = __import__("threading").Event()
        self.app.runner.submit("t", "slow", lambda j: gate.wait(5)); time.sleep(0.3)
        with self.assertRaises(ApiError) as cm: self.app.remove_video("v1")
        self.assertEqual(cm.exception.status, 409); gate.set()

    def test_model_update_check_is_shown_in_state(self):
        with mock.patch("localclipfactory.core.ModelManager.check_updates", return_value={"base": "update available"}):
            self.app.check_model_updates(); self.assertEqual(wait(self.app)[0].status, "done")
        self.assertEqual(self.app.state()["model_updates"], {"base": "update available"})

    def test_debug_logging_switch(self):
        import logging
        from localclipfactory import log as logsetup
        logsetup.setup(self.paths, "INFO")
        fh = [h for h in logging.getLogger("lcf").handlers if hasattr(h, "baseFilename")][0]
        self.app.set_debug(True)
        fh = [h for h in logging.getLogger("lcf").handlers if hasattr(h, "baseFilename")][0]
        self.assertEqual(fh.level, logging.DEBUG); self.assertEqual(config.load(self.paths)["logging"]["level"], "DEBUG")
        self.app.set_debug(False)
        fh = [h for h in logging.getLogger("lcf").handlers if hasattr(h, "baseFilename")][0]
        self.assertEqual(fh.level, logging.INFO)

    def test_settings_api_and_reset(self):
        self.app.set_config({"render.crf": 18, "captions.size": ""})
        items = {i["key"]: i for i in self.app.settings_all()}
        self.assertTrue(items["render.crf"]["changed"]); self.assertEqual(items["render.crf"]["value"], 18)
        self.assertEqual(self.app.reset_settings(["render.crf"])["reset"], ["render.crf"])
        self.assertEqual(config.load(self.paths)["render"]["crf"], 20)
        with self.assertRaises(ApiError): self.app.set_config({"render.crf": 99})
        with self.assertRaises(ApiError): self.app.reset_settings(["version"])

    def test_paths_for_the_status_panel(self):
        st = self.app.state()
        self.assertEqual(set(st["paths"]), {"root", "config", "logs", "exports", "models", "database"})
        self.assertTrue(Path(st["paths"]["config"]).exists())


if __name__ == "__main__":
    unittest.main()
