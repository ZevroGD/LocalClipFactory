import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

try:
    import tkinter as tk
    _root = tk.Tk(); _root.destroy()
    HAVE_TK = True
except Exception:                          # no tkinter or no display
    HAVE_TK = False

from localclipfactory import config, live
from localclipfactory.db import DB
from localclipfactory.paths import Paths


@unittest.skipUnless(HAVE_TK, "needs tkinter and a display (run with xvfb-run on a headless machine)")
class Window(unittest.TestCase):
    def setUp(self):
        from localclipfactory.ui.app import UI
        self.home = Path(tempfile.mkdtemp(prefix="lcf ui "))
        self.paths = Paths(self.home).ensure(); config.load(self.paths)
        db = DB(self.paths.db_file)
        db.upsert_video("vid1", "src", "A long stream", "Chan", 1200.0)
        cand = {"id": "cabc1", "start": 10, "end": 45, "duration": 35, "title": "He eats a lemon", "reason": "bites it", "reject_reason": None,
                "status": "selected", "rank": 1, "final_score": 77, "model_score": 77, "penalties": [], "transcript": "x y z",
                "moment": {"kind": "joke_or_funny", "why": "w"}, "evaluation": {"verdict": "KEEP"}}
        db.replace_candidates("vid1", [cand, {**cand, "id": "cabc2", "status": "rejected", "rank": None, "final_score": 0, "title": "thanks!", "reject_reason": "filler"}])
        db.save_clip("vid1", "cabc1", "NEEDS_REVIEW", "exports/vid1/cabc1/clip.mp4", "He eats a lemon",
                     {"metadata": {"title": "He eats a lemon", "description": "desc text", "flags": ["f1"]}, "qc": {"reasons": ["r1"]}})
        db.close()
        self.ui = UI(self.paths)

    def tearDown(self):
        self.ui.shutdown(); import gc; gc.collect(); shutil.rmtree(self.home, ignore_errors=True)

    def pump(self, n=10):
        for _ in range(n):
            self.ui.root.update(); time.sleep(0.02)

    def text(self, w): return w.get("1.0", "end")

    def test_live_events_appear_in_the_right_panes(self):
        ui = self.ui
        live.emit("job_start", id=1, kind="analyse", title="Analyse vid1")
        live.set_task("Judging candidate 1/2 (00:10-00:45, joke)")
        live.emit("llm_start", label=live.current_task())
        for t in ['{"what', '_happens": "x"}']: live.emit("token", text=t)
        live.emit("llm_end", tokens=2, seconds=1.0, tps=2.0, finish="stop")
        live.emit("segment", start=65.0, end=70.0, text="live words")
        live.emit("log", src="ffmpeg", text="Error: boom"); live.emit("log", src="ffmpeg", text="frame=10"); live.emit("log", src="ffmpeg", text="speed=2.5x")
        live.emit("log", src="whisper-cli", text="[00:00:00.000 --> 00:00:02.000]   should not be in console")
        live.emit("candidate", c=dict(id="cX", start=1, end=30, duration=29, status="pending", rank=None, score=0, title="t", reason=None, kind="insight"))
        ui._pump(); ui.root.update()
        self.assertIn('{"what_happens": "x"}', self.text(ui.t_model)); self.assertIn("2.0 tokens/s", self.text(ui.t_model))
        self.assertIn("[1:05] live words", self.text(ui.t_trans))
        con = self.text(ui.t_console)
        self.assertIn("[ffmpeg] Error: boom", con); self.assertNotIn("frame=10", con); self.assertNotIn("should not be in console", con)
        self.assertTrue(ui.t_console.tag_ranges("error"))
        self.assertIn("speed 2.5x", ui.stats["ffmpeg"])
        self.assertTrue(ui.tv_live.exists("cX")); self.assertIn("Judging candidate", ui.l_task.cget("text"))

    def test_job_start_clears_live_panes_and_selects_tab(self):
        ui = self.ui
        live.emit("segment", start=0, end=1, text="old"); ui._pump()
        live.emit("job_start", id=2, kind="analyse", title="Next"); ui._pump(); ui.root.update()
        self.assertNotIn("old", self.text(ui.t_trans)); self.assertEqual(ui.nb.select(), str(ui.tab_live))

    def test_real_job_output_is_streamed_to_console_and_status_bar(self):
        ui = self.ui
        def work(job):
            from localclipfactory import proc
            job.stage("Demo", 0, 1)
            proc.run([sys.executable, "-u", "-c", "import time\nfor i in range(3): print('line', i, flush=True); time.sleep(0.3)"])
        job = ui.core.runner.submit("demo", "Demo job", work)
        seen_running = False
        end = time.time() + 15
        while job.status in ("queued", "running") and time.time() < end:
            ui.root.update(); ui._pump()
            if "Demo job" in ui.l_job.cget("text"): seen_running = True
            time.sleep(0.05)
        for _ in range(5): ui._pump(); ui.root.update()
        self.assertEqual(job.status, "done"); self.assertTrue(seen_running)
        con = self.text(ui.t_console)
        self.assertIn("line 0", con); self.assertIn("line 2", con); self.assertIn("✓ finished", con)

    def test_video_selection_loads_candidates_and_clips(self):
        ui = self.ui
        ui.refresh_all(); ui.tv_videos.selection_set("vid1"); ui.on_select_video(); ui.root.update()
        self.assertEqual(ui.tv_cand.get_children(), ("cabc1", "cabc2"))                  # selected first
        self.assertEqual(ui.tv_clips.get_children(), ("cabc1",))
        ui.tv_cand.selection_set("cabc1"); ui.on_select_cand()
        self.assertIn("He eats a lemon", self.text(ui.t_cand)); self.assertIn("KEEP", self.text(ui.t_cand))
        ui.tv_clips.selection_set("cabc1"); ui.on_select_clip()
        t = self.text(ui.t_clip); self.assertIn("r1", t); self.assertIn("f1", t); self.assertIn("desc text", t)

    def test_rating_is_stored_and_shown(self):
        ui = self.ui
        ui.refresh_all(); ui.tv_videos.selection_set("vid1"); ui.on_select_video()
        ui.tv_cand.selection_set("cabc1"); ui.rate("candidate", "good")
        self.assertEqual(ui.tv_cand.set("cabc1", "rating"), "good")
        db = DB(self.paths.db_file, recover=False)
        self.assertEqual(db.list_feedback("vid1")[0]["verdict"], "good"); db.close()
        ui.rate("candidate", "clear"); self.assertEqual(ui.tv_cand.set("cabc1", "rating"), "")
        ui.tv_clips.selection_set("cabc1"); ui.rate("clip", "bad"); self.assertEqual(ui.tv_clips.set("cabc1", "rating"), "rejected")

    def test_metrics_label_updates(self):
        ui = self.ui
        deadline = time.time() + 5
        while "LocalClip" not in ui.l_metrics.cget("text") and time.time() < deadline:
            ui._pump(); ui.root.update(); time.sleep(0.1)
        self.assertIn("RAM", ui.l_metrics.cget("text")); self.assertIn("LocalClip", ui.l_metrics.cget("text"))

    def test_settings_saved_and_validated(self):
        ui = self.ui
        ui.refresh_all()
        ui.set_vars["highlights.min_score"][0].set("72"); ui.set_vars["render.resolution"][0].set("720"); ui.save_settings()
        cfg = config.load(self.paths)
        self.assertEqual((cfg["highlights"]["min_score"], cfg["render"]["width"]), (72, 720))
        ui.set_vars["highlights.min_score"][0].set("abc"); ui.save_settings()
        self.assertIn("enter a number", ui.l_setmsg.cget("text"))
        ui.set_vars["highlights.min_score"][0].set("500"); ui.save_settings()
        self.assertIn("Invalid", ui.l_setmsg.cget("text"))

    def test_camera_label_follows_the_selected_video_and_errors_are_clear(self):
        from unittest import mock
        from localclipfactory import camera
        from localclipfactory.core import ApiError
        ui = self.ui
        ui.refresh_all(); ui.tv_videos.selection_set("vid1"); ui.on_select_video()
        self.assertIn("not checked", ui.l_cam.cget("text"))
        ui.core.camera_set("vid1", {"rect": [0.7, 0.02, 0.28, 0.3]}); ui.load_video("vid1")
        self.assertIn("top-right", ui.l_cam.cget("text")); self.assertIn("drawn by you", ui.l_cam.cget("text"))
        with self.assertRaises(ApiError): ui.core.camera_set("vid1", {"rect": [0.9, 0.9, 0.5, 0.5]})
        with self.assertRaises(ApiError) as cm: ui.core.camera_frame("vid1")                # the fixture has no source video
        self.assertEqual(cm.exception.status, 404)
        with mock.patch.object(camera, "available", return_value=None), self.assertRaises(ApiError) as cm:
            ui.core.camera_detect("vid1")
        self.assertTrue(cm.exception.extra["need_opencv"])
        ui.core.camera_set("vid1", {"off": True}); ui.load_video("vid1")
        self.assertIn("none", ui.l_cam.cget("text"))

    # ---- advanced settings, jobs, dialogs, folders
    def test_advanced_tab_edits_every_setting(self):
        from localclipfactory import settings
        ui = self.ui; ui.refresh_all(); ui.nb.select(ui.tab_adv); ui.root.update(); ui.fill_adv()
        leaves = [i for i in ui.tv_adv.get_children() for i in ui.tv_adv.get_children(i)]
        self.assertEqual(len(leaves), len(settings.DEFAULT_LEAVES) - 1)                       # every editable setting is listed
        ui.v_filter.set("crf"); ui.root.update()
        shown = [k for sec in ui.tv_adv.get_children() for k in ui.tv_adv.get_children(sec)]
        self.assertTrue(shown and all("crf" in k.lower() or "crf" in settings.HELP[k].lower() for k in shown)); self.assertLess(len(shown), 8)
        ui.v_filter.set("")
        ui.tv_adv.selection_set("render.crf"); ui.adv_select()
        self.assertIn("0 to 51", ui.l_adv_help.cget("text"))
        ui.adv_var.set("abc"); ui.adv_apply(); self.assertIn("whole number", ui.l_adv_msg.cget("text"))
        ui.adv_var.set("99"); ui.adv_apply(); self.assertIn("between 0 and 51", ui.l_adv_msg.cget("text"))
        ui.adv_var.set("18"); ui.adv_apply(); self.assertEqual(ui.adv_pending, {"render.crf": 18}); self.assertIn("pending", ui.tv_adv.item("render.crf", "tags"))
        ui.adv_save(); self.assertEqual(config.load(self.paths)["render"]["crf"], 18); self.assertEqual(ui.adv_pending, {})
        self.assertIn("Saved 1", ui.l_adv_msg.cget("text")); self.assertIn("changed", ui.tv_adv.item("render.crf", "tags"))
        ui.v_only_changed.set(True); ui.fill_adv()
        self.assertEqual([k for sec in ui.tv_adv.get_children() for k in ui.tv_adv.get_children(sec)], ["render.crf"])
        ui.tv_adv.selection_set("render.crf"); ui.adv_select(); ui.adv_reset()
        self.assertEqual(config.load(self.paths)["render"]["crf"], 20)
        ui.v_only_changed.set(False); ui.fill_adv()
        ui.tv_adv.selection_set("render.cam_hide"); ui.adv_select(); ui.adv_var.set(False); ui.adv_apply(); ui.adv_save()
        self.assertFalse(config.load(self.paths)["render"]["cam_hide"])
        ui.tv_adv.selection_set("captions.size"); ui.adv_select(); ui.adv_var.set("64"); ui.adv_apply(); ui.adv_save()
        ui.adv_var.set(""); ui.adv_apply(); ui.adv_save(); self.assertIsNone(config.load(self.paths)["captions"]["size"])
        ui.tv_adv.selection_set("render.layout"); ui.adv_select(); ui.adv_var.set("cam_top"); ui.adv_apply(); ui.adv_discard()
        self.assertEqual(ui.adv_pending, {})

    def test_basic_settings_follow_advanced_changes(self):
        ui = self.ui; ui.refresh_all()
        ui.tv_adv.selection_set("highlights.min_score") if ui.tv_adv.exists("highlights.min_score") else (ui.fill_adv(), ui.tv_adv.selection_set("highlights.min_score"))
        ui.adv_select(); ui.adv_var.set("77"); ui.adv_apply(); ui.adv_save()
        self.assertEqual(ui.set_vars["highlights.min_score"][0].get(), "77")

    def test_jobs_tab_lists_cancels_and_clears(self):
        import threading
        ui = self.ui; gate = threading.Event()
        j1 = ui.core.runner.submit("t", "first job", lambda j: gate.wait(5)); j2 = ui.core.runner.submit("t", "second job", lambda j: None)
        time.sleep(0.3); ui.fill_jobs()
        self.assertEqual(ui.tv_jobs.item(str(j1.id), "values")[0], "running"); self.assertEqual(ui.tv_jobs.item(str(j2.id), "values")[0], "queued")
        ui.tv_jobs.selection_set(str(j2.id)); ui.jobs_cancel(); self.assertEqual(ui.tv_jobs.item(str(j2.id), "values")[0], "cancelled")
        gate.set(); end = time.time() + 5
        while j1.status != "done" and time.time() < end: time.sleep(0.05)
        ui.fill_jobs(); self.assertEqual(ui.tv_jobs.item(str(j1.id), "values")[0], "done")
        ui.core.runner.clear_finished(); ui.fill_jobs(); self.assertEqual(ui.tv_jobs.get_children(), ())

    def test_dialogs_open_and_close_without_errors(self):
        ui = self.ui; ui.refresh_all(); ui.tv_videos.selection_set("vid1"); ui.on_select_video(); ui.tv_cand.selection_set("cabc1")
        for fn in (ui.step_dialog, ui.remove_video, ui.produce_dialog):
            before = set(ui.root.winfo_children()); fn(); ui.root.update()
            new = [w for w in ui.root.winfo_children() if w not in before and w.winfo_class() == "Toplevel"]
            self.assertEqual(len(new), 1, fn.__name__)
            new[0].destroy()

    def test_models_tab_shows_update_check_results_and_status(self):
        ui = self.ui; ui.core.model_updates = {"base": "update available"}; ui.refresh_all()
        self.assertEqual(ui.tv_models.set("base", "update"), "update available")
        self.assertIn(str(self.paths.root), ui.l_status.cget("text")); self.assertIn("Videos:", ui.l_status.cget("text"))

    def test_folder_buttons_open_the_right_things(self):
        from unittest import mock
        ui = self.ui; ui.refresh_all()
        with mock.patch("localclipfactory.ui.app.open_path") as op:
            ui.open_known("config"); ui.open_known("logs")
        self.assertEqual([str(c.args[0]) for c in op.call_args_list], [str(self.paths.config_file), str(self.paths.logs)])

    def test_debug_checkbox_switches_logging(self):
        ui = self.ui
        ui.v_debug.set(True); ui.nb.select(ui.tab_log); ui.root.update()
        ui.core.set_debug(ui.v_debug.get()); self.assertEqual(config.load(self.paths)["logging"]["level"], "DEBUG")
        ui.core.set_debug(False)

    def test_models_tab_lists_models_and_tools(self):
        ui = self.ui; ui.refresh_all()
        self.assertIn("qwen2.5-1.5b", ui.tv_models.get_children()); self.assertTrue(ui.tv_tools.get_children())

    def test_text_widgets_are_capped(self):
        ui = self.ui
        for i in range(4600): ui._append(ui.t_console, f"line {i}\n", cap=4000)
        n = int(ui.t_console.index("end-1c").split(".")[0])
        self.assertLess(n, 4100); self.assertIn("line 4599", self.text(ui.t_console))


if __name__ == "__main__":
    unittest.main()
