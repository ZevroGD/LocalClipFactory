import http.client
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path

from localclipfactory import config, proc
from localclipfactory.db import DB
from localclipfactory.errors import LCFError
from localclipfactory.gui.jobs import JobRunner
from localclipfactory.gui.server import make_server
from localclipfactory.paths import Paths

TOKEN = "testtoken123"


class Base(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp(prefix="lcf gui "))
        self.paths = Paths(self.home).ensure()
        config.load(self.paths)
        DB(self.paths.db_file).close()
        self.srv, self.app = make_server(self.paths, 0, TOKEN)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def tearDown(self):
        self.app.runner.shutdown(); self.srv.shutdown(); self.srv.server_close(); shutil.rmtree(self.home, ignore_errors=True)

    def req(self, method, path, body=None, headers=None, cookie=True, host=None, raw=False):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        h = {"Host": host or f"127.0.0.1:{self.port}", **(headers or {})}
        if cookie: h["Cookie"] = f"lcf_token={TOKEN}"
        data = None
        if body is not None:
            data = json.dumps(body).encode(); h["Content-Type"] = "application/json"
        c.request(method, path, data, h)
        r = c.getresponse(); payload = r.read()
        c.close()
        if raw: return r.status, r, payload
        try: return r.status, json.loads(payload)
        except ValueError: return r.status, payload

    def wait_jobs(self, timeout=60):
        end = time.time() + timeout
        while time.time() < end:
            jobs = self.req("GET", "/api/jobs")[1]["jobs"]
            if jobs and all(j["status"] not in ("queued", "running") for j in jobs):
                return jobs
            time.sleep(0.2)
        self.fail("jobs did not finish")


class Security(Base):
    def test_requires_token_and_host(self):
        self.assertEqual(self.req("GET", "/api/state", cookie=False)[0], 403)
        self.assertEqual(self.req("GET", "/", cookie=False)[0], 403)
        self.assertEqual(self.req("GET", "/api/state", host="evil.example:80")[0], 403)
        status, r, _ = self.req("GET", f"/?t={TOKEN}", cookie=False, raw=True)
        self.assertEqual(status, 302)
        self.assertIn("HttpOnly", r.getheader("Set-Cookie")); self.assertIn("SameSite=Strict", r.getheader("Set-Cookie"))
        self.assertEqual(self.req("GET", "/?t=wrong", cookie=False)[0], 403)

    def test_cross_origin_post_blocked_and_json_required(self):
        self.assertEqual(self.req("POST", "/api/feedback", {}, {"Origin": "http://evil.example"})[0], 403)
        c = http.client.HTTPConnection("127.0.0.1", self.port)
        c.request("POST", "/api/videos", b"target=x", {"Host": f"127.0.0.1:{self.port}", "Cookie": f"lcf_token={TOKEN}",
                                                         "Content-Type": "text/plain"})
        self.assertEqual(c.getresponse().status, 415)

    def test_index_and_state(self):
        status, body = self.req("GET", "/")
        self.assertEqual(status, 200); self.assertIn(b"LocalClip Factory", body)
        status, st = self.req("GET", "/api/state")
        self.assertEqual(status, 200)
        for k in ("tools", "models", "videos", "jobs", "settings", "registry"): self.assertIn(k, st)
        self.assertEqual(st["settings"]["render.resolution"], 1080)

    def test_media_path_safety(self):
        for p in ("/media/../../etc/passwd", "/media/%2e%2e/x/clip.mp4", "/media/abc/def/evil.txt", "/media/a%20b/source",
                  "/media/abc/../clip.mp4", "/api/videos/%2e%2e"):
            self.assertIn(self.req("GET", p)[0], (400, 404), p)

    def test_unknown_routes(self):
        self.assertEqual(self.req("GET", "/api/nope")[0], 404)
        self.assertEqual(self.req("POST", "/api/nope", {})[0], 404)


@unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg")
class Flow(Base):
    def make_video(self):
        p = self.home / "my video.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=5:duration=6",
                        "-f", "lavfi", "-i", "sine=frequency=300:duration=6", "-c:v", "libx264", "-c:a", "aac", "-shortest", str(p)], check=True)
        return p

    def test_add_local_video_job_detail_media_feedback(self):
        p = self.make_video()
        status, job = self.req("POST", "/api/videos", {"target": str(p), "analyse": False})
        self.assertEqual(status, 200); self.assertEqual(job["kind"], "add")
        jobs = self.wait_jobs()
        self.assertEqual(jobs[0]["status"], "done", jobs[0])
        vid = jobs[0]["video_id"]
        st = self.req("GET", "/api/state")[1]
        self.assertEqual([v["id"] for v in st["videos"]], [vid]); self.assertEqual(st["videos"][0]["status"], "ready")
        d = self.req("GET", f"/api/videos/{vid}")[1]
        self.assertTrue(d["has_source"]); self.assertEqual(d["candidates"], [])
        # media with Range support
        status, r, body = self.req("GET", f"/media/{vid}/source", raw=True)
        self.assertEqual(status, 200); size = len(body); self.assertGreater(size, 1000)
        status, r, part = self.req("GET", f"/media/{vid}/source", headers={"Range": "bytes=10-109"}, raw=True)
        self.assertEqual((status, len(part), r.getheader("Content-Range")), (206, 100, f"bytes 10-109/{size}"))
        self.assertEqual(part, body[10:110])
        self.assertEqual(self.req("GET", f"/media/{vid}/source", headers={"Range": f"bytes={size + 5}-"}, raw=True)[0], 416)
        # feedback on a candidate stored with a snapshot, and cleared again
        cand = {"id": "cabc12345", "start": 1, "end": 5, "duration": 4, "title": "t", "status": "selected", "rank": 1,
                "final_score": 70, "transcript": "x", "moment": {"kind": "insight"}}
        db = DB(self.paths.db_file, recover=False); db.replace_candidates(vid, [cand]); db.close()
        self.assertEqual(self.req("POST", "/api/feedback", {"video_id": vid, "cand_id": "cabc12345", "kind": "candidate", "verdict": "good"})[0], 200)
        self.assertEqual(self.req("GET", f"/api/videos/{vid}")[1]["feedback"]["candidate:cabc12345"]["verdict"], "good")
        db = DB(self.paths.db_file, recover=False)
        snap = json.loads(db.conn.execute("SELECT snapshot FROM feedback").fetchone()[0]); db.close()
        self.assertEqual(snap["candidate"]["moment"]["kind"], "insight")
        self.req("POST", "/api/feedback", {"video_id": vid, "cand_id": "cabc12345", "kind": "candidate", "verdict": "clear"})
        self.assertEqual(self.req("GET", f"/api/videos/{vid}")[1]["feedback"], {})
        for bad in ({"video_id": vid, "cand_id": "cabc12345", "kind": "candidate", "verdict": "love"},
                    {"video_id": vid, "cand_id": "../x", "kind": "candidate", "verdict": "good"},
                    {"video_id": vid, "cand_id": "nope", "kind": "candidate", "verdict": "good"}):
            self.assertIn(self.req("POST", "/api/feedback", bad)[0], (400, 404))

    def test_add_validation(self):
        self.assertEqual(self.req("POST", "/api/videos", {"target": ""})[0], 400)
        self.assertEqual(self.req("POST", "/api/videos", {"target": "C:\\no\\such\\file.mp4"})[0], 400)

    def test_analyse_needs_models_then_accepts_models_ok(self):
        p = self.make_video()
        status, body = self.req("POST", "/api/videos", {"target": str(p), "analyse": True})
        self.assertEqual(status, 409)
        self.assertEqual({m["key"] for m in body["missing_models"]}, {"base", "qwen2.5-1.5b"})
        # the user agreed to download: job is accepted (the download itself would run in the queue first)
        self.assertEqual(self.req("POST", "/api/videos", {"target": str(p), "analyse": False, "models_ok": True})[0], 200)
        self.wait_jobs()

    def test_produce_validation(self):
        p = self.make_video()
        self.req("POST", "/api/videos", {"target": str(p), "analyse": False}); vid = self.wait_jobs()[0]["video_id"]
        self.assertEqual(self.req("POST", f"/api/videos/{vid}/produce", {"clips": []})[0], 400)
        self.assertEqual(self.req("POST", f"/api/videos/{vid}/produce", {"clips": ["../x"]})[0], 400)
        self.assertEqual(self.req("POST", f"/api/videos/{vid}/produce", {"clips": ["cabc"], "layout": "face"})[0], 409)  # models first
        self.assertEqual(self.req("POST", "/api/videos/unknown/produce", {"clips": ["cabc"]})[0], 404)

    def test_config_roundtrip_and_validation(self):
        ok = {"highlights.min_score": 70, "render.resolution": 720, "captions.preset": "karaoke", "qc.enabled": False}
        self.assertEqual(self.req("PUT", "/api/config", ok)[0], 200)
        cfg = config.load(self.paths)
        self.assertEqual((cfg["highlights"]["min_score"], cfg["render"]["width"], cfg["render"]["height"], cfg["captions"]["preset"], cfg["qc"]["enabled"]),
                         (70, 720, 1280, "karaoke", False))
        self.assertEqual(self.req("GET", "/api/state")[1]["settings"]["render.resolution"], 720)
        for bad in ({"highlights.min_score": 500}, {"nope.key": 1}, {"whisper.model": "../x"}, {"highlights.min_s": 70},
                    {"render.layout": "face_aware"}, {"qc.enabled": "yes"}, {}):
            self.assertEqual(self.req("PUT", "/api/config", bad)[0], 400, bad)
        self.assertEqual(config.load(self.paths)["highlights"]["min_score"], 70)

    def test_model_delete_unknown_and_download_job_fails_cleanly(self):
        self.assertEqual(self.req("DELETE", "/api/models/nope")[0], 404)
        self.app.cfg = lambda: {**config.load(self.paths), "models": {"hf_endpoint": "http://127.0.0.1:9"}}
        self.assertEqual(self.req("POST", "/api/models/tiny/download", {})[0], 200)
        jobs = self.wait_jobs()
        self.assertEqual(jobs[0]["status"], "failed"); self.assertIn("Cannot reach", jobs[0]["error"])


class Jobs(unittest.TestCase):
    def test_sequential_and_cancel_queued(self):
        r = JobRunner(); gate = threading.Event(); order = []
        j1 = r.submit("t", "one", lambda j: (order.append(1), gate.wait(5)))
        j2 = r.submit("t", "two", lambda j: order.append(2))
        j3 = r.submit("t", "three", lambda j: order.append(3))
        time.sleep(0.3)
        self.assertEqual((j1.status, j2.status), ("running", "queued"))
        self.assertTrue(r.cancel(j2.id)); gate.set()
        end = time.time() + 5
        while j3.status != "done" and time.time() < end: time.sleep(0.05)
        self.assertEqual(order, [1, 3]); self.assertEqual(j2.status, "cancelled"); r.shutdown()

    def test_cancel_running_subprocess(self):
        r = JobRunner()
        j = r.submit("t", "sleepy", lambda job: proc.run(["python3", "-c", "import time; time.sleep(60)"]))
        time.sleep(0.5); self.assertEqual(j.status, "running")
        t0 = time.time(); r.cancel(j.id)
        while j.status == "running" and time.time() - t0 < 10: time.sleep(0.05)
        self.assertEqual(j.status, "cancelled"); self.assertLess(time.time() - t0, 5)
        j2 = r.submit("t", "next", lambda job: None)          # runner keeps working after a cancel
        end = time.time() + 5
        while j2.status != "done" and time.time() < end: time.sleep(0.05)
        self.assertEqual(j2.status, "done"); r.shutdown()

    def test_failure_modes(self):
        r = JobRunner()
        def boom(job): raise LCFError("friendly message")
        def crash(job): raise RuntimeError("secret internals")
        a, b = r.submit("t", "a", boom), r.submit("t", "b", crash)
        end = time.time() + 5
        while b.status in ("queued", "running") and time.time() < end: time.sleep(0.05)
        self.assertEqual((a.status, a.error), ("failed", "friendly message"))
        self.assertEqual(b.status, "failed"); self.assertIn("lcf.log", b.error); r.shutdown()


if __name__ == "__main__":
    unittest.main()
