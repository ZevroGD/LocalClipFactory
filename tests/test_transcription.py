import hashlib
import http.server
import json
import os
import shutil
import stat
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path

from localclipfactory import config
from localclipfactory.db import DB
from localclipfactory.models import ModelError, ModelManager, get_spec
from localclipfactory.paths import Paths
from localclipfactory.pipeline import Pipeline

MODEL_BYTES = os.urandom(300_000)
SHA = hashlib.sha256(MODEL_BYTES).hexdigest()
STATE = {"etag": SHA, "ignore_range": False, "fail_once": False}


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _headers(self, status, length):
        self.send_response(status)
        self.send_header("Content-Length", str(length))
        self.send_header("X-Linked-Etag", f'"{STATE["etag"]}"')
        self.send_header("X-Linked-Size", str(len(MODEL_BYTES)))
        self.send_header("X-Repo-Commit", "c0ffee")
        self.end_headers()

    def do_HEAD(self): self._headers(200, len(MODEL_BYTES))

    def do_GET(self):
        rng = self.headers.get("Range")
        if rng and not STATE["ignore_range"]:
            start = int(rng.split("=")[1].split("-")[0])
            self._headers(206, len(MODEL_BYTES) - start)
            self.wfile.write(MODEL_BYTES[start:])
        else:
            self._headers(200, len(MODEL_BYTES))
            self.wfile.write(MODEL_BYTES)


FAKE_WHISPER = r'''#!/usr/bin/env python3
import json, sys, os
a = sys.argv[1:]
get = lambda k: a[a.index(k) + 1]
counter = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calls")
n = int(open(counter).read()) if os.path.exists(counter) else 0
open(counter, "w").write(str(n + 1))
if os.path.exists(counter + ".failfirst") and n == 0:
    sys.stderr.write("boom\n"); sys.exit(3)
assert os.path.exists(get("-m")) and os.path.exists(get("-f"))
sys.stderr.write("whisper_print_progress_callback: progress =  50%\n")
print("[00:00:00.000 --> 00:00:02.500]   Hello world, ciao è così![_TT_125]", flush=True)
print("[00:00:04.000 --> 00:01:01.000]   Second one.", flush=True)
def tok(t, a, b, i=1): return {"text": t, "timestamps": {}, "offsets": {"from": a, "to": b}, "id": i, "p": 0.9}
def sp(t, a, b): return {"text": t, "timestamps": {}, "offsets": {"from": a, "to": b}, "id": 50400, "p": 1.0}   # real special tokens have offsets
seg1 = {"timestamps": {}, "offsets": {"from": 0, "to": 2500}, "text": " Hello world, ciao è così!",
        "tokens": [sp("[_BEG_]", 0, 0), tok(" Hel", 0, 400), tok("lo", 400, 800), sp("[_TT_374]", 800, 800),
                   tok(" world", 900, 1500), tok(",", 1500, 1550), sp("[_TT_653]", 1550, 1550), tok(" ciao", 1600, 1900),
                   tok(" è", 1900, 2000), tok(" così", 2000, 2400), tok("!", 2400, 2500), sp("[_TT_125]", 2500, 2500),
                   sp("[_EOT_]", 2500, 2500)]}
seg2 = {"timestamps": {}, "offsets": {"from": 2500, "to": 4000}, "text": "  ", "tokens": []}
seg3 = {"timestamps": {}, "offsets": {"from": 4000, "to": 61000}, "text": " Second one.", "tokens": [tok(" Second", 4000, 4500), tok(" one", 4500, 5000), tok(".", 5000, 5100)]}
json.dump({"result": {"language": "it" if get("-l") == "auto" else get("-l")}, "transcription": [seg1, seg2, seg3]},
          open(get("-of") + ".json", "w", encoding="utf-8"), ensure_ascii=False)
'''


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls): cls.srv.shutdown()

    def setUp(self):
        STATE.update(etag=SHA, ignore_range=False)
        self.home = Path(tempfile.mkdtemp(prefix="lcf m2 "))
        self.paths = Paths(self.home).ensure()
        self.cfg = config.load(self.paths)
        self.cfg["models"]["hf_endpoint"] = f"http://127.0.0.1:{self.srv.server_address[1]}"
        self.mm = ModelManager(self.paths, self.cfg)

    def tearDown(self): shutil.rmtree(self.home, ignore_errors=True)


class ModelTests(Base):
    def test_download_verify_list_delete(self):
        p = self.mm.ensure("tiny", say=lambda *_: None)
        self.assertEqual(p.read_bytes(), MODEL_BYTES)
        row = next(r for r in self.mm.table() if r["key"] == "tiny")
        self.assertTrue(row["installed"]); self.assertEqual(row["commit"], "c0ffee")
        self.assertEqual(self.mm.check_updates()["tiny"], "up to date")
        self.assertTrue(self.mm.delete("tiny"))
        self.assertFalse(self.mm.installed(get_spec("tiny")))

    def test_checksum_mismatch_rejected(self):
        STATE["etag"] = "0" * 64
        with self.assertRaises(ModelError):
            self.mm.ensure("tiny", say=lambda *_: None)
        self.assertFalse(self.mm.path_of(get_spec("tiny")).exists())
        self.assertFalse(self.mm.installed(get_spec("tiny")))

    def test_resume_partial(self):
        part = self.mm.path_of(get_spec("tiny")).with_name("ggml-tiny.bin.part")
        part.parent.mkdir(parents=True)
        part.write_bytes(MODEL_BYTES[:100_000])
        self.assertEqual(self.mm.ensure("tiny", say=lambda *_: None).read_bytes(), MODEL_BYTES)

    def test_server_ignores_range(self):
        STATE["ignore_range"] = True
        part = self.mm.path_of(get_spec("tiny")).with_name("ggml-tiny.bin.part")
        part.parent.mkdir(parents=True)
        part.write_bytes(MODEL_BYTES[:100_000])
        self.assertEqual(self.mm.ensure("tiny", say=lambda *_: None).read_bytes(), MODEL_BYTES)

    def test_unknown_model(self):
        with self.assertRaises(ModelError):
            self.mm.ensure("nope")

    def test_declined(self):
        with self.assertRaises(ModelError):
            self.mm.ensure("tiny", say=lambda *_: None, confirm=lambda s, n: False)


@unittest.skipUnless(shutil.which("ffmpeg") and os.name != "nt", "needs ffmpeg and a POSIX shebang")
class TranscribeTests(Base):
    def setUp(self):
        super().setUp()
        d = self.paths.tools / "whisper"
        d.mkdir()
        self.exe = d / "whisper-cli"
        self.exe.write_text(FAKE_WHISPER)
        self.exe.chmod(self.exe.stat().st_mode | stat.S_IEXEC)
        clip = self.home / "talk.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=640x360:rate=10:duration=6",
                        "-f", "lavfi", "-i", "sine=frequency=300:duration=6", "-c:v", "libx264", "-c:a", "aac",
                        "-shortest", str(clip)], check=True)
        self.db = DB(self.paths.db_file)
        self.pl = Pipeline(self.paths, self.cfg, self.db)
        self.vid = self.pl.process(str(clip))
        self.calls = self.exe.parent / "calls"

    def tearDown(self):
        self.db.close(); super().tearDown()

    def test_transcript_content_and_files(self):
        t = self.pl.transcribe(self.vid, "tiny", say=lambda *_: None)
        self.assertEqual(t["language_detected"], "it")
        segs = t["segments"]
        self.assertEqual(len(segs), 2)                       # blank segment dropped
        self.assertEqual((segs[0]["start"], segs[0]["end"]), (0.0, 2.5))
        words = [w["word"] for w in segs[0]["words"]]
        self.assertEqual(words, ["Hello", "world,", "ciao", "è", "così!"])
        self.assertNotIn("[_", json.dumps(t))                  # no whisper special token anywhere in the transcript
        self.assertEqual(segs[0]["words"][0]["start"], 0.0)
        self.assertEqual(segs[0]["words"][0]["end"], 0.8)
        work = self.paths.video_work_dir(self.vid)
        self.assertIn("è così", (work / "transcript.txt").read_text("utf-8"))
        self.assertIn("00:00:00,000 --> 00:00:02,500", (work / "transcript.srt").read_text("utf-8"))
        self.assertIn("transcript", self.db.artifacts(self.vid))

    def test_live_segments_are_published_as_decoded(self):
        from localclipfactory import live
        q = live.subscribe(replay=False)
        try:
            self.pl.transcribe(self.vid, "tiny", say=lambda *_: None)
            evs = live.drain(q, 2000)
        finally:
            live.unsubscribe(q)
        segs = [e for e in evs if e["type"] == "segment"]
        self.assertEqual([(s["start"], s["end"], s["text"]) for s in segs],
                         [(0.0, 2.5, "Hello world, ciao è così!"), (4.0, 61.0, "Second one.")])
        self.assertTrue(any(e["type"] == "task" and "Transcribing" in e["label"] for e in evs))
        self.assertTrue(any(e["type"] == "log" and e["src"] == "whisper-cli" for e in evs))

    def test_skip_then_rerun_on_model_change(self):
        self.pl.transcribe(self.vid, "tiny", say=lambda *_: None)
        self.pl.transcribe(self.vid, "tiny", say=lambda *_: None)
        self.assertEqual(self.calls.read_text(), "1")        # second call skipped
        self.pl.transcribe(self.vid, "base", say=lambda *_: None)
        self.assertEqual(self.calls.read_text(), "2")        # model changed -> redone
        self.pl.transcribe(self.vid, "base", language="en", say=lambda *_: None)
        self.assertEqual(self.calls.read_text(), "3")        # language changed -> redone

    def test_retry_after_failure(self):
        (self.exe.parent / "calls.failfirst").write_text("1")
        t = self.pl.transcribe(self.vid, "tiny", say=lambda *_: None)
        self.assertEqual(self.calls.read_text(), "2")
        self.assertEqual(len(t["segments"]), 2)

    def test_failure_recorded(self):
        (self.exe.parent / "calls.failfirst").write_text("1")
        self.cfg["whisper"]["retries"] = 0
        with self.assertRaises(Exception):
            self.pl.transcribe(self.vid, "tiny", say=lambda *_: None)
        self.assertEqual(self.db.get_stage(self.vid, "transcribe")["status"], "failed")

    def test_milestone1_untouched(self):
        arts = self.db.artifacts(self.vid)
        self.assertTrue({"source", "audio", "proxy", "metadata"} <= set(arts))


if __name__ == "__main__":
    unittest.main()
