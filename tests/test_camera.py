import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

try:
    import numpy as np
    HAVE_NP = True
except ImportError:
    HAVE_NP = False

from localclipfactory import camera, config, render as rd
from localclipfactory.errors import LCFError
from localclipfactory.paths import Paths

ASSET = Path(__file__).parent / "assets" / "face_nasa.jpg"


def frames_with_camera(n=14, w=960, h=540, rect=(700, 20, 240, 180), wall=True, seed=1):
    """Noise 'game' that changes every frame + a static camera rectangle with a bright border."""
    rng = np.random.default_rng(seed)
    x, y, cw, ch = rect
    out = []
    for _ in range(n):
        f = rng.integers(0, 256, (h, w), dtype=np.uint8)
        cam = np.full((ch, cw), 120, np.uint8)
        cam[:3, :] = cam[-3:, :] = cam[:, :3] = cam[:, -3:] = 255
        if wall:                       # a strong vertical edge INSIDE the camera picture, covering ~80% of the rows
            cam[40:ch - 60, int(cw * 0.75):cw - 4] = 40
        f[y:y + ch, x:x + cw] = cam
        out.append(f)
    return np.stack(out)


def static_face(n, box):
    return [[box] for _ in range(n)]


@unittest.skipUnless(HAVE_NP, "needs numpy")
class Analysis(unittest.TestCase):
    def setUp(self):
        from localclipfactory import camdetect
        self.cd = camdetect

    def close(self, rect, truth, w=960, h=540, tol=0.013):
        x, y, cw, ch = rect
        tx, ty, tcw, tch = truth
        got = (x, y, x + cw, y + ch); want = (tx / w, ty / h, (tx + tcw) / w, (ty + tch) / h)
        for g, t in zip(got, want):
            self.assertAlmostEqual(g, t, delta=tol, msg=f"{got} vs {want}")

    def test_finds_static_camera_and_ignores_decoy_faces(self):
        fr = frames_with_camera(wall=False)
        rng = np.random.default_rng(5)
        boxes = [[(770, 60, 60, 60)] + [(int(rng.integers(0, 600)), int(rng.integers(200, 450)), 70, 70)] for _ in range(len(fr))]
        res = self.cd.analyse(fr, boxes)
        self.assertTrue(res["found"]); self.assertEqual(res["mode"], "overlay")
        self.close(res["rect"], (700, 20, 240, 180))
        self.assertEqual(set(res["sides"].values()), {"edge"}); self.assertEqual(res["method"], "edges")
        self.assertGreater(res["confidence"], 0.9)

    def test_edge_inside_the_camera_picture_is_not_mistaken_for_the_border(self):
        res = self.cd.analyse(frames_with_camera(wall=True), static_face(14, (770, 60, 60, 60)))
        self.assertTrue(res["found"])
        self.close(res["rect"], (700, 20, 240, 180))      # the real border (x=940), not the wall at x=880

    def test_camera_in_the_corner_touching_the_frame(self):
        res = self.cd.analyse(frames_with_camera(rect=(720, 0, 240, 180), wall=False), static_face(14, (790, 40, 60, 60)))
        self.assertTrue(res["found"]); self.close(res["rect"], (720, 0, 240, 180), tol=0.015)
        self.assertLessEqual(res["rect"][1], 0.015); self.assertGreaterEqual(res["rect"][0] + res["rect"][2], 0.985)

    def test_no_stable_face_means_no_camera(self):
        fr = frames_with_camera(wall=False); rng = np.random.default_rng(9)
        boxes = [[(int(rng.integers(0, 800)), int(rng.integers(0, 450)), 60, 60)] for _ in range(len(fr))]
        res = self.cd.analyse(fr, boxes)
        self.assertFalse(res["found"]); self.assertIn("no face stayed", res["reason"])

    def test_rare_detections_are_ignored(self):
        fr = frames_with_camera(wall=False)
        boxes = [[(770, 60, 60, 60)] if i in (2, 9) else [] for i in range(len(fr))]
        self.assertFalse(self.cd.analyse(fr, boxes)["found"])

    def test_no_faces_at_all(self):
        res = self.cd.analyse(frames_with_camera(wall=False), [[] for _ in range(14)])
        self.assertFalse(res["found"]); self.assertEqual(res["reason"], "no faces found")

    def test_full_frame_speaker(self):
        fr = np.random.default_rng(3).integers(0, 256, (14, 540, 960), dtype=np.uint8)
        moving = [[(300 + 25 * (i % 5), 120, 300, 300)] for i in range(14)]          # big, moves around a bit
        res = self.cd.analyse(fr, moving)
        self.assertTrue(res["found"]); self.assertEqual(res["mode"], "full_frame")
        still = self.cd.analyse(fr, static_face(14, (320, 100, 330, 330)))             # big and still
        self.assertEqual(still["mode"], "full_frame")


class HostSide(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp(prefix="lcf cam "))
        self.paths = Paths(self.home).ensure(); self.cfg = config.load(self.paths)

    def tearDown(self): shutil.rmtree(self.home, ignore_errors=True)

    def test_manual_rectangle_validation_and_persistence(self):
        for bad in ([0.1, 0.1, 0.0, 0.5], [0.9, 0.1, 0.3, 0.3], [0.1, 0.1], "x", [0.1, 0.1, 0.3, True], [-0.1, 0, 0.3, 0.3]):
            with self.assertRaises(camera.CameraError): camera.set_manual(self.paths, "v1", bad)
        d = camera.set_manual(self.paths, "v1", [0.73, 0.02, 0.25, 0.34])
        self.assertEqual((d["mode"], d["manual"], d["found"]), ("overlay", True, True))
        self.assertEqual(camera.load(self.paths, "v1")["rect"], [0.73, 0.02, 0.25, 0.34])
        self.assertEqual(camera.set_manual(self.paths, "v1", [0, 0, 1, 1])["mode"], "full_frame")
        self.assertFalse(camera.set_none(self.paths, "v1")["found"])
        self.assertIsNone(camera.load(self.paths, "nope"))

    def test_describe(self):
        self.assertIn("not checked", camera.describe(None))
        self.assertIn("none", camera.describe({"found": False, "reason": "turned off by you"}))
        self.assertIn("top-right", camera.describe({"found": True, "mode": "overlay", "rect": [0.73, 0.02, 0.25, 0.34], "manual": True}))
        self.assertIn("bottom-left", camera.describe({"found": True, "mode": "overlay", "rect": [0.02, 0.6, 0.25, 0.34], "confidence": 0.9}))
        self.assertIn("whole frame", camera.describe({"found": True, "mode": "full_frame"}))

    def test_crop_x_keeps_the_face_in_the_middle(self):
        mk = lambda fx: {"found": True, "face": [fx, 0.3, 0.1, 0.2]}
        self.assertAlmostEqual(camera.crop_x_for(mk(0.45), 1920, 1080), 0.5, delta=0.01)
        self.assertEqual(camera.crop_x_for(mk(0.0), 1920, 1080), 0.0); self.assertEqual(camera.crop_x_for(mk(0.9), 1920, 1080), 1.0)
        self.assertEqual(camera.crop_x_for({"found": True, "face": [0.2, 0.2, 0.1, 0.1]}, 1080, 1920), 0.5)   # already portrait
        self.assertIsNone(camera.crop_x_for(None, 1920, 1080)); self.assertIsNone(camera.crop_x_for({"found": True}, 1920, 1080))

    def test_availability_is_checked_in_a_subprocess_and_cached(self):
        with mock.patch.object(camera.subprocess, "run", side_effect=OSError("no python")):
            self.assertIsNone(camera.available(self.paths, refresh=True))
        lib = camera.pylibs(self.paths); lib.mkdir(parents=True)
        fake = ('__version__ = "9.9.9"\nclass _D: haarcascades = ""\ndata = _D\nEMPTY = False\n'
                'class CascadeClassifier:\n    def __init__(self, p): pass\n    def empty(self): return EMPTY\n')
        (lib / "cv2.py").write_text(fake); (lib / "numpy.py").write_text("")
        self.assertEqual(camera.available(self.paths, refresh=True), "9.9.9")
        (lib / "cv2.py").write_text(fake.replace("EMPTY = False", "EMPTY = True"))                   # OpenCV 5 style: no face model
        self.assertIsNone(camera.available(self.paths, refresh=True))
        (lib / "cv2.py").write_text(fake); camera.available(self.paths, refresh=True)
        shutil.rmtree(lib)
        self.assertEqual(camera.available(self.paths), "9.9.9")                       # a positive answer is cached

    def test_detect_without_opencv_explains_what_to_do(self):
        with mock.patch.object(camera, "available", return_value=None), self.assertRaisesRegex(camera.CameraError, "OpenCV"):
            camera.detect(self.paths, self.cfg, "v1", Path("x.mp4"), 60)

    def test_layout_choice(self):
        ov = {"found": True, "mode": "overlay", "rect": [0.7, 0.0, 0.3, 0.3]}; ff = {"found": True, "mode": "full_frame", "face": [0.4, 0.2, 0.1, 0.2]}
        self.assertEqual(rd.pick_layout("auto", 1920, 1080, ov), "cam_top")
        self.assertEqual(rd.pick_layout("auto", 1920, 1080, ff), "center_crop")
        self.assertEqual(rd.pick_layout("auto", 1920, 1080, None), "blur_fit")
        self.assertEqual(rd.pick_layout("auto", 1920, 1080, {"found": False}), "blur_fit")
        self.assertEqual(rd.pick_layout("auto", 1080, 1920, None), "center_crop")
        self.assertEqual(rd.pick_layout("blur_fit", 1920, 1080, ov), "blur_fit")           # explicit choices win
        with self.assertRaisesRegex(rd.RenderError, "camera region"): rd.pick_layout("cam_top", 1920, 1080, None)
        with self.assertRaises(rd.RenderError): rd.pick_layout("face_aware", 1920, 1080, ov)

    def test_geometry_stays_inside_the_frame_and_the_short(self):
        for (sw, sh) in ((1920, 1080), (1280, 720), (2560, 1440)):
            for rect in ([0.73, 0.02, 0.25, 0.34], [0.75, 0.0, 0.25, 0.25], [0.0, 0.7, 0.2, 0.3], [0.3, 0.3, 0.4, 0.4], [0.96, 0.9, 0.04, 0.1]):
                for (W, H) in ((1080, 1920), (720, 1280)):
                    g = rd.cam_geometry({"rect": rect}, sw, sh, W, H)
                    self.assertTrue(0 <= g["cx"] and g["cx"] + g["cw"] <= sw and 0 <= g["cy"] and g["cy"] + g["ch"] <= sh, (rect, g))
                    self.assertTrue(0 <= g["bx"] and g["bx"] + g["bw"] <= sw and 0 <= g["by"] and g["by"] + g["bh"] <= sh, (rect, g))
                    self.assertTrue(int(0.28 * H) - 1 <= g["Hc"] <= int(0.46 * H), g)
                    self.assertEqual(g["Hc"] + g["Hg"], H)
                    self.assertTrue(all(g[k] % 2 == 0 for k in ("cx", "cy", "cw", "ch", "Hc", "bx", "by", "bw", "bh")), g)

    def test_filter_graph(self):
        g = rd.cam_geometry({"rect": [0.73, 0.02, 0.25, 0.34]}, 1920, 1080, 1080, 1920)
        f = rd.build_filter("cam_top", 1080, 1920, 0.5, "processing/x/a.ass", None, g, "fit", True)
        self.assertTrue(f.endswith("[v]")); self.assertIn("[cam]", f); self.assertIn("boxblur", f); self.assertIn("overlay=0:0", f)
        self.assertIn("decrease", f); self.assertIn("ass=filename='processing/x/a.ass'", f)
        self.assertNotIn("boxblur", rd.build_filter("cam_top", 1080, 1920, 0.5, None, None, g, "fit", False))
        fill = rd.build_filter("cam_top", 1080, 1920, 0.3, None, None, g, "fill", True)
        self.assertNotIn("decrease", fill); self.assertIn("(in_w-1080)*0.3", fill)


def pixel(paths, cfg, mp4, x, y):
    exe = shutil.which("ffmpeg")
    r = subprocess.run([exe, "-v", "error", "-i", str(mp4), "-vf", f"select=eq(n\\,0),crop=2:2:{x}:{y}", "-frames:v", "1",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True)
    return tuple(r.stdout[:3])


@unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg")
class RealRender(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp(prefix="lcf camr "))
        self.paths = Paths(self.home).ensure(); self.cfg = config.load(self.paths)
        self.cfg["render"].update(width=720, height=1280, preset="ultrafast")
        self.src = self.home / "stream.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                        "color=c=green:s=640x360:r=5:d=2,drawbox=x=420:y=10:w=200:h=150:color=red@1:t=fill", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        str(self.src)], check=True)
        self.cam = {"found": True, "mode": "overlay", "rect": [420 / 640, 10 / 360, 200 / 640, 150 / 360]}

    def tearDown(self): shutil.rmtree(self.home, ignore_errors=True)

    def test_camera_ends_up_on_top_and_game_below(self):
        out = self.home / "o.mp4"
        used = rd.render(self.paths, self.cfg, self.src, out, 0, 1.0, None, 640, 360, None, False, None, self.cam)
        self.assertEqual(used, "cam_top")
        r, g, b = pixel(self.paths, self.cfg, out, 360, 100)
        self.assertTrue(r > 180 and g < 90, (r, g, b))                         # top band: the red camera
        r, g, b = pixel(self.paths, self.cfg, out, 100, 900)
        self.assertTrue(g > 120 and r < 90, (r, g, b))                         # game area: green
        r, g, b = pixel(self.paths, self.cfg, out, 360, 1240)
        self.assertTrue(g > r, (r, g, b))                                      # blurred background below

    def test_fill_mode_and_camera_hidden_in_game(self):
        self.cfg["render"]["cam_game"] = "fill"
        out = self.home / "o2.mp4"
        rd.render(self.paths, self.cfg, self.src, out, 0, 1.0, "cam_top", 640, 360, None, False, None, self.cam)
        r, g, b = pixel(self.paths, self.cfg, out, 360, 100)
        self.assertTrue(r > 180 and g < 90)
        self.cfg["render"]["cam_hide"] = False; self.cfg["render"]["cam_game"] = "fit"
        out3 = self.home / "o3.mp4"
        rd.render(self.paths, self.cfg, self.src, out3, 0, 1.0, "cam_top", 640, 360, None, False, None, self.cam)
        self.assertTrue(out3.exists())


@unittest.skipUnless(HAVE_NP and shutil.which("ffmpeg") and ASSET.exists(), "needs numpy, ffmpeg and the test face")
class RealDetector(unittest.TestCase):
    """Runs the real worker with OpenCV (skipped when OpenCV is not installed; set LCF_TEST_PYLIBS to a folder that has it)."""
    @classmethod
    def setUpClass(cls):
        cls.home = Path(tempfile.mkdtemp(prefix="lcf camd "))
        cls.paths = Paths(cls.home).ensure(); cls.cfg = config.load(cls.paths)
        extra = os.environ.get("LCF_TEST_PYLIBS")
        if extra:
            os.symlink(extra, camera.pylibs(cls.paths))
        if not camera.available(cls.paths, refresh=True):
            shutil.rmtree(cls.home, ignore_errors=True)
            raise unittest.SkipTest("OpenCV not available")
        cls.src = cls.home / "stream.mp4"          # grainy 'game' + the NASA portrait as a webcam overlay with a white border
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "nullsrc=size=1280x720:rate=5,geq=lum='random(1)*255':cb=128:cr=128",
                        "-i", str(ASSET), "-filter_complex",
                        "[1:v]crop=384:288:0:20,scale=320:240,pad=328:248:4:4:white[cam];[0:v][cam]overlay=x=932:y=12,format=yuv420p[v]",
                        "-map", "[v]", "-t", "12", "-c:v", "libx264", "-preset", "ultrafast", str(cls.src)], check=True)

    @classmethod
    def tearDownClass(cls): shutil.rmtree(cls.home, ignore_errors=True)

    def test_detects_the_overlay_with_a_real_face(self):
        from localclipfactory import tools
        exe = tools.find(self.paths, self.cfg, "ffmpeg")
        out = self.home / "r.json"
        r = subprocess.run([sys.executable, str(Path(camera.__file__).with_name("camdetect.py")), "--src", str(self.src), "--ffmpeg", exe,
                            "--out", str(out), "--duration", "12", "--samples", "8"], capture_output=True, text=True, env=camera._env(self.paths))
        self.assertEqual(r.returncode, 0, r.stderr)
        res = json.loads(out.read_text())
        self.assertTrue(res["found"]); self.assertEqual(res["mode"], "overlay")
        x, y, w, h = res["rect"]
        truth = (932 / 1280, 12 / 720, (932 + 328) / 1280, (12 + 248) / 720)
        ix = max(0, min(x + w, truth[2]) - max(x, truth[0])); iy = max(0, min(y + h, truth[3]) - max(y, truth[1]))
        inter = ix * iy; union = w * h + (truth[2] - truth[0]) * (truth[3] - truth[1]) - inter
        self.assertGreater(inter / union, 0.85, res)

    def test_pipeline_detect_caches_and_records_the_stage(self):
        from localclipfactory.db import DB
        from localclipfactory.pipeline import Pipeline
        db = DB(self.paths.db_file); pl = Pipeline(self.paths, self.cfg, db)
        vid = pl.process(str(self.src))
        res = pl.camera(vid, say=lambda *_: None)
        self.assertTrue(res["found"]); self.assertFalse(res["manual"])
        self.assertEqual(camera.load(self.paths, vid)["mode"], "overlay"); self.assertIn("camera", db.artifacts(vid))
        self.assertEqual(db.get_stage(vid, "camera")["status"], "done")
        self.assertEqual(pl.camera(vid, say=lambda *_: None), res)                      # cached: no second detection
        manual = camera.set_manual(self.paths, vid, [0.5, 0.0, 0.5, 0.5])
        self.assertEqual(pl.camera(vid, say=lambda *_: None), manual)                    # a hand-drawn region is never overwritten
        db.close()


if __name__ == "__main__":
    unittest.main()
