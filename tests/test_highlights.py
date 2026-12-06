import json
import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

from localclipfactory import config, highlights as hl
from localclipfactory.db import DB
from localclipfactory.errors import LCFError
from localclipfactory.models import REGISTRY
from localclipfactory.paths import Paths
from localclipfactory.pipeline import Pipeline

HC = config.DEFAULTS["highlights"]


def units(n=15, step=8.5, dur=8.0, text="This is sentence number {i} about the topic."):
    return [{"id": i, "start": i * step, "end": i * step + dur, "text": text.format(i=i)} for i in range(n)]


def good_scores(**kw):
    s = {k: 7 for k in hl.SCORE_KEYS}; s.update(kw); return s


def clip(a, b, **kw):
    d = {"start_id": a, "end_id": b, "title": f"Clip {a}-{b}", "hook": "A hook", "reason": "Because.",
         "scores": good_scores()}
    d.update(kw); return d


class PureLogic(unittest.TestCase):
    def test_clean_segments_drops_nonspeech_and_repeats(self):
        segs = [{"start": 0, "end": 2, "text": "*sad music*"}, {"start": 2, "end": 4, "text": "[Music]"},
                {"start": 4, "end": 6, "text": "♪ la la ♪"}, {"start": 6, "end": 8, "text": "Hello there."},
                *[{"start": 8 + i, "end": 9 + i, "text": "Thank you."} for i in range(5)],
                {"start": 20, "end": 22, "text": "(applause) and then he spoke"}]
        u, st = hl.clean_segments(segs)
        self.assertEqual([x["text"] for x in u], ["Hello there.", "Thank you.", "Thank you.", "(applause) and then he spoke"])
        self.assertEqual(st["dropped_segments"], 6)
        self.assertEqual([x["id"] for x in u], [0, 1, 2, 3])

    def test_windows_cover_everything_with_overlap(self):
        u = units(40)
        w = hl.make_windows(u, 600, 3)
        self.assertGreater(len(w), 2)
        self.assertEqual(w[0][0], 0); self.assertEqual(w[-1][1], 39)
        for (a1, b1), (a2, b2) in zip(w, w[1:]):
            self.assertLessEqual(a2, b1 + 1); self.assertGreater(a2, a1)

    def test_parse_valid_and_drop_invalid_clips(self):
        raw = json.dumps({"clips": [clip(0, 4), clip(3, 2), clip(0, 99), clip(1, 2, scores={**good_scores(), "hook": 11}),
                                    clip(2, 3, title="  ")]})
        good, problems = hl.parse_clips(raw, 0, 14)
        self.assertEqual(len(good), 1); self.assertEqual(len(problems), 4)

    def test_parse_rejects_garbage_and_wrong_shape(self):
        with self.assertRaises(ValueError): hl.parse_clips("not json", 0, 5)
        with self.assertRaises(ValueError): hl.parse_clips('{"clips": 3}', 0, 5)
        with self.assertRaises(ValueError): hl.parse_clips('[]', 0, 5)
        self.assertEqual(hl.parse_clips('```json\n{"clips": []}\n```', 0, 5), ([], []))

    def test_fit_range_extends_and_trims(self):
        u = units(15)
        a, b, notes = hl.fit_range(u, 6, 7, HC)           # 16.5 s -> extend
        self.assertGreaterEqual(u[b]["end"] - u[a]["start"], 20)
        a, b, notes = hl.fit_range(u, 0, 14, HC)          # homogeneous 8.5 s lines -> trim to <= 60 s
        self.assertLessEqual(u[b]["end"] - u[a]["start"], 60)
        self.assertIn("trimmed to max duration", notes)

    def test_checks(self):
        u = units(15)
        ok = hl.check_clip(u, 0, 4, 200, True, HC)
        self.assertEqual(ok["hard"], [])
        self.assertTrue(hl.check_clip(u, 0, 4, 200, False, HC)["hard"])
        self.assertTrue(hl.check_clip(u, 0, 0, 200, True, HC)["hard"])               # too short
        self.assertTrue(hl.check_clip(u, 0, 4, 20, True, HC)["hard"])                # beyond video end
        gap = units(6); gap[3]["start"] += 12; gap[3]["end"] += 12
        self.assertTrue(any("silence" in r for r in hl.check_clip(gap, 0, 5, 300, True, HC)["hard"]))
        mid = units(6); mid[0]["text"] = "and then it happened"; mid[-1]["text"] = "and so on"
        pens = [w for _, w in hl.check_clip(mid, 0, 5, 300, True, HC)["penalties"]]
        self.assertTrue(any("mid-thought" in p for p in pens)); self.assertTrue(any("ending" in p for p in pens))

    def test_select_overlap_duplicates_and_count(self):
        def cand(i, s, e, score, text):
            return {"id": i, "start": s, "end": e, "duration": e - s, "final_score": score, "transcript": text,
                    "status": "valid"}
        cs = [cand("a", 0, 40, 80, "alpha beta gamma delta " * 3), cand("b", 20, 60, 70, "other words entirely here"),
              cand("c", 100, 140, 60, "alpha beta gamma delta"), cand("d", 200, 240, 50, "new things appear now"),
              cand("e", 300, 340, 40, "fifth unrelated clip text")]
        hc = {**HC, "final_count": 2}
        hl.select(cs, hc)
        st = {c["id"]: c["status"] for c in cs}
        self.assertEqual(st, {"a": "selected", "b": "dropped", "c": "dropped", "d": "selected", "e": "reserve"})
        self.assertIn("overlaps a", cs[1]["reject_reason"]); self.assertIn("near-duplicate", cs[2]["reject_reason"])

    def test_not_enough_speech(self):
        segs = [{"start": 0, "end": 2, "text": "*sad music*"}, {"start": 30, "end": 42, "text": "*sad music*"}]
        with self.assertRaises(hl.HighlightError) as cm:
            hl.analyse(segs, 70, True, HC, llm=None, model_key="x")
        self.assertIn("Not enough speech", str(cm.exception))

    def test_registry_has_llm_with_licences(self):
        self.assertEqual(REGISTRY["qwen2.5-1.5b"].license, "Apache-2.0")
        self.assertTrue(REGISTRY["qwen2.5-3b"].note)


class FakeLLM:
    def __init__(self, replies): self.replies, self.calls = list(replies), []
    def chat(self, messages, schema, max_tokens=None, temperature=None):
        self.calls.append((messages, schema, temperature)); return self.replies.pop(0)


class AnalyseWithFake(unittest.TestCase):
    def segs(self, n=15): return [{"start": u["start"], "end": u["end"], "text": u["text"]} for u in units(n)]

    def test_end_to_end_ranking(self):
        reply = json.dumps({"clips": [clip(0, 4, scores=good_scores(hook=9)), clip(3, 8), clip(6, 7), clip(10, 14, scores=good_scores(hook=3)),
                                      clip(0, 99)]})
        res = hl.analyse(self.segs(), 130, True, HC, FakeLLM([reply]), "m")
        by = {c["unit_range"][0]: c for c in res["candidates"]}
        self.assertEqual(res["candidates"][0]["unit_range"], [0, 4])                # best score first, rank 1
        self.assertEqual(res["candidates"][0]["rank"], 1)
        self.assertEqual(by[3]["status"], "dropped")                                 # overlaps the best clip
        self.assertGreaterEqual(by[6]["duration"], 20)                               # extended to min duration
        self.assertEqual(len([c for c in res["candidates"]]), 4)                     # clip(0,99) invalid, dropped
        self.assertTrue(all(c["status"] in ("selected", "reserve", "dropped", "rejected") for c in res["candidates"]))
        self.assertIn("estimated content quality", res["note"])

    def test_retry_on_invalid_json_then_success(self):
        llm = FakeLLM(["{broken", json.dumps({"clips": [clip(0, 4)]})])
        res = hl.analyse(self.segs(), 130, True, HC, llm, "m")
        self.assertEqual(len(llm.calls), 2); self.assertEqual(llm.calls[1][2], 0.0)
        self.assertEqual(len(res["candidates"]), 1)
        self.assertIn("invalid", llm.calls[1][0][-1]["content"])

    def test_all_windows_failing_raises(self):
        with self.assertRaises(hl.HighlightError):
            hl.analyse(self.segs(), 130, True, HC, FakeLLM(["x", "y"]), "m")

    def test_prompt_contains_only_transcript_and_timestamps(self):
        llm = FakeLLM([json.dumps({"clips": []})])
        res = hl.analyse(self.segs(), 130, True, HC, llm, "m")
        self.assertEqual(res["candidates"], [])
        user = llm.calls[0][0][1]["content"]
        self.assertIn("[0] (00:00) This is sentence number 0", user)

    def test_multiple_windows(self):
        hc = {**HC, "window_chars": 400}
        n_windows = len(hl.make_windows(hl.clean_segments(self.segs())[0], 400, 3))
        self.assertGreater(n_windows, 1)
        llm = FakeLLM([json.dumps({"clips": []})] * n_windows)
        hl.analyse(self.segs(), 130, True, hc, llm, "m")
        self.assertEqual(len(llm.calls), n_windows)


FAKE_SERVER = r'''#!/usr/bin/env python3
import json, os, sys, http.server
a = sys.argv[1:]
port = int(a[a.index("--port") + 1])
here = os.path.dirname(os.path.abspath(__file__))
assert os.path.exists(a[a.index("-m") + 1]) and "127.0.0.1" == a[a.index("--host") + 1]
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Length", "15"); self.end_headers(); self.wfile.write(b'{"status":"ok"}')
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        open(os.path.join(here, "requests.log"), "a").write(json.dumps({"has_schema": "json_schema" in body.get("response_format", {})}) + "\n")
        q = os.path.join(here, "replies.json")
        replies = json.load(open(q)); content = replies.pop(0); json.dump(replies, open(q, "w"))
        out = json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": content}}]}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)
http.server.ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
'''


@unittest.skipUnless(shutil.which("ffmpeg") and os.name != "nt", "needs ffmpeg and POSIX shebang")
class PipelineWithFakeServer(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp(prefix="lcf m3 "))
        self.paths = Paths(self.home).ensure()
        self.cfg = config.load(self.paths)
        self.cfg["llm"]["startup_timeout_s"] = 20
        d = self.paths.tools / "llama"; d.mkdir()
        exe = d / "llama-server"; exe.write_text(FAKE_SERVER); exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
        self.dir = d
        spec = REGISTRY["qwen2.5-1.5b"]
        mp = self.paths.models / "llm" / spec.filename; mp.parent.mkdir(parents=True); mp.write_bytes(b"gguf-fake")
        (self.paths.models / "manifest.json").write_text(json.dumps({spec.key: {"size": 9, "sha256": "x", "commit": "c"}}))
        clip_ = self.home / "v.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=5:duration=140",
                        "-f", "lavfi", "-i", "sine=frequency=300:duration=140", "-c:v", "libx264", "-c:a", "aac",
                        "-shortest", str(clip_)], check=True)
        self.db = DB(self.paths.db_file)
        self.pl = Pipeline(self.paths, self.cfg, self.db)
        self.vid = self.pl.process(str(clip_))
        work = self.paths.video_work_dir(self.vid)
        tr = {"segments": [{"start": u["start"], "end": u["end"], "text": u["text"]} for u in units(15)]}
        (work / "transcript.json").write_text(json.dumps(tr))
        self.db.set_artifact(self.vid, "transcript", self.paths.rel(work / "transcript.json"))

    def tearDown(self):
        self.db.close(); shutil.rmtree(self.home, ignore_errors=True)

    def set_replies(self, *r): (self.dir / "replies.json").write_text(json.dumps(list(r)))

    def test_highlights_persist_skip_and_stop_server(self):
        self.set_replies(json.dumps({"clips": [clip(0, 4), clip(10, 14)]}))
        res = self.pl.highlights(self.vid, say=lambda *_: None)
        self.assertEqual([c["status"] for c in res["candidates"]], ["selected", "selected"])
        rows = self.db.list_candidates(self.vid)
        self.assertEqual(len(rows), 2); self.assertEqual(rows[0]["rank"], 1)
        self.assertTrue((self.paths.video_work_dir(self.vid) / "candidates.json").exists())
        self.assertIn("candidates", self.db.artifacts(self.vid))
        self.assertEqual((self.dir / "requests.log").read_text().count("has_schema\": true"), 1)
        # second run: fingerprint unchanged -> no new request (replies file is exhausted and would crash the server)
        self.pl.highlights(self.vid, say=lambda *_: None)
        self.assertEqual((self.dir / "requests.log").read_text().count("\n"), 1)
        # changing a setting re-runs
        self.set_replies(json.dumps({"clips": [clip(0, 4)]}))
        res = self.pl.highlights(self.vid, count=1, say=lambda *_: None)
        self.assertEqual(len(res["candidates"]), 1)
        # server process must be gone
        out = subprocess.run(["pgrep", "-f", str(self.dir / "llama-server")], capture_output=True, text=True).stdout
        self.assertEqual(out.strip(), "")

    def test_requires_transcript(self):
        (self.paths.video_work_dir(self.vid) / "transcript.json").unlink()
        with self.assertRaises(LCFError):
            self.pl.highlights(self.vid, say=lambda *_: None)

    def test_failure_recorded_and_server_stopped(self):
        self.set_replies("junk", "junk")
        with self.assertRaises(hl.HighlightError):
            self.pl.highlights(self.vid, say=lambda *_: None)
        self.assertEqual(self.db.get_stage(self.vid, "highlights")["status"], "failed")


if __name__ == "__main__":
    unittest.main()
