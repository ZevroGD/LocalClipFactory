import json
import os
import re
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


def segs(n=15): return [{"start": u["start"], "end": u["end"], "text": u["text"]} for u in units(n)]


def ev(n, payoff_line=None, payoff_text="Sentence about the topic concludes", verdict="KEEP", reason="none",
       standalone=True, hook_line=1, scores=None):
    sc = {"hook": 8, "payoff": 8, "standalone": 8, "interest": 8}; sc.update(scores or {})
    return json.dumps({"what_happens": "Sentence about the topic", "hook_line": hook_line,
                       "payoff_line": n if payoff_line is None else payoff_line, "payoff": payoff_text,
                       "standalone": standalone, "scores": sc, "verdict": verdict, "reject_reason": reason})


def scan(*ids): return json.dumps({"moments": [{"line_id": i, "kind": "joke_or_funny", "why": "w"} for i in ids]})


class FakeLLM:
    """List mode: replies in order. Used by other test modules too."""
    def __init__(self, replies): self.replies, self.calls = list(replies), []
    def chat(self, messages, schema, max_tokens=None, temperature=None):
        self.calls.append((messages, schema, temperature)); return self.replies.pop(0)


class FnLLM:
    """Function mode: fn(kind, user_text, schema) -> reply, kind is 'scan' or 'eval'."""
    def __init__(self, fn): self.fn, self.calls = fn, []
    def chat(self, messages, schema, max_tokens=None, temperature=None):
        kind = "eval" if "verdict" in schema["properties"] else "scan"
        self.calls.append((kind, messages, temperature))
        return self.fn(kind, messages[1]["content"], schema)


def lines_of(user):  # numbered excerpt lines from an eval prompt
    return re.findall(r"^\[(\d+)\] \(\d\d:\d\d\) (.*)$", user, re.M)


def last_sentence_no(user):
    return max(int(x) for _, t in lines_of(user) for x in re.findall(r"number (\d+)", t))


class Passes(unittest.TestCase):
    def test_clean_segments_drops_nonspeech_and_repeats(self):
        segs_ = [{"start": 0, "end": 2, "text": "*sad music*"}, {"start": 2, "end": 4, "text": "[Music]"},
                 {"start": 4, "end": 6, "text": "♪ la la ♪"}, {"start": 6, "end": 8, "text": "Hello there."},
                 *[{"start": 8 + i, "end": 9 + i, "text": "Thank you."} for i in range(5)],
                 {"start": 20, "end": 22, "text": "(applause) and then he spoke"}]
        u, st = hl.clean_segments(segs_)
        self.assertEqual([x["text"] for x in u], ["Hello there.", "Thank you.", "Thank you.", "(applause) and then he spoke"])
        self.assertEqual(st["dropped_segments"], 6)

    def test_windows_cover_everything_with_overlap(self):
        w = hl.make_windows(units(40), 600, 3)
        self.assertGreater(len(w), 2); self.assertEqual((w[0][0], w[-1][1]), (0, 39))

    # ---- pass 1
    def test_parse_moments_drops_invalid(self):
        raw = {"moments": [{"line_id": 3, "kind": "insight", "why": "ok"}, {"line_id": 99, "kind": "insight", "why": "x"},
                           {"line_id": 4, "kind": "nonsense", "why": "x"}, {"line_id": True, "kind": "other", "why": "x"}]}
        self.assertEqual([m["line_id"] for m in hl.parse_moments(raw, 0, 10)], [3])
        with self.assertRaises(ValueError): hl.parse_moments({"moments": 3}, 0, 5)

    def test_merge_moments(self):
        u = units(15)
        raw = [{"line_id": 2, "kind": "other", "why": "a"}, {"line_id": 3, "kind": "joke_or_funny", "why": "b"},
               {"line_id": 12, "kind": "other", "why": "c"}]
        m = hl.merge_moments(raw, u, 20)
        self.assertEqual(len(m), 2)
        self.assertEqual(m[0]["line_id"], 3); self.assertEqual(m[0]["sightings"], 2)
        self.assertGreater(m[0]["strength"], m[1]["strength"])
        self.assertEqual(m[1]["strength"], 0.6)

    # ---- pass 2
    def test_variants_respect_duration_and_boundaries(self):
        u = units(30)
        for a in (4, 12, 20, 29):
            vs = hl.build_variants(u, a, HC)
            self.assertTrue(vs, a)
            for s, e, label in vs:
                d = u[e]["end"] - u[s]["start"]
                self.assertTrue(HC["min_s"] <= d <= HC["max_s"], (a, s, e, d))
                self.assertTrue(hl.natural_start(u, s)); self.assertTrue(hl.natural_end(u, e))
                self.assertTrue(s <= a <= e or label == "hook_first")

    def test_natural_start_rules(self):
        u = units(3); u[1]["text"] = "and then it happened."; u[2]["text"] = "lowercase start."
        self.assertTrue(hl.natural_start(u, 0))
        self.assertFalse(hl.natural_start(u, 1)); self.assertFalse(hl.natural_start(u, 2))

    def test_variants_none_when_impossible(self):
        u = units(2)                                   # 17 s total < min 20 s
        self.assertEqual(hl.build_variants(u, 1, HC), [])

    def test_hard_checks(self):
        u = units(15)
        self.assertEqual(hl.check_clip(u, 0, 4, 200, True, HC)["hard"], [])
        self.assertTrue(hl.check_clip(u, 0, 4, 200, False, HC)["hard"])
        self.assertTrue(hl.check_clip(u, 0, 0, 200, True, HC)["hard"])
        self.assertTrue(hl.check_clip(u, 0, 4, 20, True, HC)["hard"])
        gap = units(6); gap[3]["start"] += 12; gap[3]["end"] += 12
        self.assertTrue(any("silence" in r for r in hl.check_clip(gap, 0, 5, 300, True, HC)["hard"]))

    # ---- pass 3 parsing and gate
    def test_parse_eval_validation(self):
        good = json.loads(ev(5))
        self.assertEqual(hl.parse_eval(good, 5)["payoff_line"], 5)
        for mutate in (lambda o: o.update(payoff_line=9), lambda o: o["scores"].update(payoff=11),
                       lambda o: o.update(standalone="yes"), lambda o: o.update(verdict="MAYBE")):
            bad = json.loads(ev(5)); mutate(bad)
            with self.assertRaises(ValueError): hl.parse_eval(bad, 5)

    def gate(self, n=5, text="Sentence about the topic concludes here.", **kw):
        return hl.gate(hl.parse_eval(json.loads(ev(n, **kw)), n), n, text, HC)

    def test_gate_cases(self):
        self.assertEqual(self.gate(), ([], []))
        self.assertIn("no payoff", self.gate(payoff_line=0, payoff_text="none")[0][0])
        self.assertTrue(any("second half" in h for h in self.gate(payoff_line=1)[0]))
        self.assertTrue(any("not supported" in h for h in self.gate(payoff_text="Dragons attack the castle of Mordor")[0]))
        self.assertTrue(any("does not stand alone" in h for h in self.gate(standalone=False)[0]))
        self.assertTrue(any("evaluator rejected" in h for h in self.gate(verdict="REJECT", reason="boring")[0]))
        hard, soft = self.gate(scores={"payoff": 5})
        self.assertEqual(hard, []); self.assertTrue(soft)

    def test_select_overlap_duplicates_and_count(self):
        def cand(i, s, e, score, text):
            return {"id": i, "start": s, "end": e, "duration": e - s, "final_score": score, "transcript": text, "status": "valid"}
        cs = [cand("a", 0, 40, 80, "alpha beta gamma delta " * 3), cand("b", 20, 60, 70, "other words entirely here"),
              cand("c", 100, 140, 60, "alpha beta gamma delta"), cand("d", 200, 240, 50, "new things appear now"),
              cand("e", 300, 340, 40, "fifth unrelated clip text")]
        hl.select(cs, {**HC, "final_count": 2})
        self.assertEqual({c["id"]: c["status"] for c in cs},
                         {"a": "selected", "b": "dropped", "c": "dropped", "d": "selected", "e": "reserve"})

    def test_not_enough_speech(self):
        s = [{"start": 0, "end": 2, "text": "*sad music*"}, {"start": 30, "end": 42, "text": "*sad music*"}]
        with self.assertRaises(hl.HighlightError) as cm:
            hl.analyse(s, 70, True, HC, llm=None, model_key="x")
        self.assertIn("Not enough speech", str(cm.exception))

    def test_registry(self):
        self.assertEqual(REGISTRY["qwen2.5-1.5b"].license, "Apache-2.0"); self.assertTrue(REGISTRY["qwen2.5-3b"].note)


class Analyse(unittest.TestCase):
    """Full three-pass flow with a scripted model."""
    def run_(self, fn, hc=None, n=15, vdur=130):
        llm = FnLLM(fn)
        return hl.analyse(segs(n), vdur, True, hc or HC, llm, "m"), llm

    def model(self, kind, user, schema):
        if kind == "scan":
            return scan(4, 10, 13)
        last, n = last_sentence_no(user), len(lines_of(user))
        if last in (4, 5):                      # strong, clear payoff
            return ev(n)
        if last in (10, 11):                    # setup without payoff
            return ev(n, payoff_line=0, payoff_text="none", verdict="REJECT", reason="no_payoff")
        return ev(n, scores={"hook": 6, "payoff": 5, "standalone": 7, "interest": 6})   # weak payoff

    def test_scan_generate_evaluate_rank(self):
        res, llm = self.run_(self.model)
        by_status = {}
        for c in res["candidates"]:
            by_status.setdefault(c["status"], []).append(c)
        self.assertEqual(len(res["moments"]), 3)
        self.assertEqual(res["selected"], 1)                         # only the anchor-4 cluster survives
        top = res["candidates"][0]
        self.assertEqual((top["status"], top["rank"]), ("selected", 1))
        self.assertEqual(top["moment"]["line_id"], 4)
        self.assertIn(top["evaluation"]["verdict"], ("KEEP",)); self.assertEqual(top["evaluation"]["hard_fails"], [])
        self.assertTrue(top["title"] and top["reason"])
        self.assertTrue(any("evaluator rejected" in c["reject_reason"] for c in by_status["rejected"]))   # anchor 10
        self.assertTrue(by_status.get("borderline"))                                                      # anchor 13: weak payoff
        self.assertTrue(by_status["borderline"][0]["reject_reason"])
        kinds = [k for k, *_ in llm.calls]
        self.assertEqual(kinds.count("scan"), 1); self.assertEqual(kinds.count("eval"), res["evaluated"])
        self.assertTrue(all(c["status"] != "pending" for c in res["candidates"]))

    def test_live_events_follow_the_passes(self):
        from localclipfactory import live
        q = live.subscribe(replay=False)
        try:
            res, _ = self.run_(self.model)
            evs = live.drain(q, 5000)
        finally:
            live.unsubscribe(q)
        tasks = [e["label"] for e in evs if e["type"] == "task"]
        self.assertTrue(tasks[0].startswith("Scanning the transcript"))
        self.assertTrue(any(t.startswith("Judging candidate 1/") for t in tasks))
        self.assertEqual(len([e for e in evs if e["type"] == "moments"]), 1)
        last = {}
        for e in evs:
            if e["type"] == "candidate": last[e["c"]["id"]] = e["c"]            # latest update per candidate wins
        self.assertEqual({k: v["status"] for k, v in last.items()}, {c["id"]: c["status"] for c in res["candidates"]})
        self.assertTrue(any(v["status"] == "selected" and v["rank"] == 1 for v in last.values()))

    def test_evaluation_prompt_is_isolated_and_numbered(self):
        _, llm = self.run_(self.model)
        kind, msgs, temp = next(c for c in llm.calls if c[0] == "eval")
        self.assertIn("[1] (00:00)", msgs[1]["content"]); self.assertIn("REJECTED", msgs[1]["content"])
        self.assertNotIn("Transcript:", msgs[1]["content"])

    def test_nothing_good_selects_nothing(self):
        def fn(kind, user, schema):
            if kind == "scan": return scan(4, 10)
            return ev(len(lines_of(user)), payoff_line=0, payoff_text="none", verdict="REJECT", reason="boring")
        res, _ = self.run_(fn)
        self.assertEqual(res["selected"], 0)
        self.assertTrue(all(c["status"] in ("rejected", "dropped") for c in res["candidates"]))
        self.assertIn("0 means nothing", res["note"])

    def test_scan_finding_nothing_is_fine(self):
        res, llm = self.run_(lambda k, u, s: scan())
        self.assertEqual((res["selected"], res["candidates"], res["evaluated"]), (0, [], 0))

    def test_hallucinated_payoff_rejected(self):
        def fn(kind, user, schema):
            return scan(4) if kind == "scan" else ev(len(lines_of(user)), payoff_text="Dragons attack the castle of Mordor")
        res, _ = self.run_(fn)
        self.assertEqual(res["selected"], 0)
        self.assertTrue(all("not supported" in (c["reject_reason"] or "") for c in res["candidates"]))

    def test_invalid_json_retries_once(self):
        state = {"n": 0}
        def fn(kind, user, schema):
            if kind == "scan": return scan(4)
            state["n"] += 1
            return "{broken" if state["n"] == 1 else ev(len(lines_of(user)))
        res, llm = self.run_(fn, hc={**HC, "variants_per_moment": 1})
        evals = [c for c in llm.calls if c[0] == "eval"]
        self.assertEqual(evals[1][2], 0.0); self.assertIn("invalid", evals[1][1][-1]["content"])
        self.assertEqual(res["selected"], 1)

    def test_evaluation_failure_rejects_only_that_candidate(self):
        def fn(kind, user, schema):
            return scan(4) if kind == "scan" else "garbage"
        res, _ = self.run_(fn, hc={**HC, "variants_per_moment": 1})
        self.assertEqual(res["selected"], 0)
        self.assertIn("evaluation failed", res["candidates"][0]["reject_reason"])

    def test_scan_failure_everywhere_raises(self):
        with self.assertRaises(hl.HighlightError):
            self.run_(lambda k, u, s: "nope")

    def test_evaluation_budget(self):
        res, llm = self.run_(self.model, hc={**HC, "max_evaluations": 1})
        self.assertEqual(res["evaluated"], 1)
        self.assertTrue(any("budget" in (c["reject_reason"] or "") for c in res["candidates"]))

    def test_strongest_moments_evaluated_first(self):
        def fn(kind, user, schema):
            if kind == "scan":
                return json.dumps({"moments": [{"line_id": 4, "kind": "other", "why": "w"},
                                               {"line_id": 12, "kind": "story_climax", "why": "w"}]})
            return ev(len(lines_of(user)))
        res, llm = self.run_(fn, hc={**HC, "max_evaluations": 1, "variants_per_moment": 1})
        self.assertEqual(res["candidates"][0]["moment"]["line_id"], 12)


FAKE_SERVER = r'''#!/usr/bin/env python3
import json, os, re, sys, http.server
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
        replies = json.load(open(q))
        if isinstance(replies, dict):          # dispatch by request type; "__N__" in the eval template = number of lines
            if "verdict" in json.dumps(body["response_format"]):
                n = re.search(r"(\d+) numbered lines", body["messages"][1]["content"]).group(1)
                content = replies["eval"].replace('"__N__"', n)
            else:
                content = replies["scan"]
        else:
            content = replies.pop(0); json.dump(replies, open(q, "w"))
        out = json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": content}}]}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)
http.server.ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
'''

EVAL_TEMPLATE = json.dumps({"what_happens": "Sentence about the topic", "hook_line": 1, "payoff_line": "__N__",
                            "payoff": "Sentence about the topic concludes", "standalone": True,
                            "scores": {"hook": 8, "payoff": 8, "standalone": 8, "interest": 8},
                            "verdict": "KEEP", "reject_reason": "none"})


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
        (work / "transcript.json").write_text(json.dumps({"segments": segs(15)}))
        self.db.set_artifact(self.vid, "transcript", self.paths.rel(work / "transcript.json"))
        (self.dir / "replies.json").write_text(json.dumps({"scan": scan(4, 11), "eval": EVAL_TEMPLATE}))

    def tearDown(self):
        self.db.close(); shutil.rmtree(self.home, ignore_errors=True)

    def nreq(self): return (self.dir / "requests.log").read_text().count("\n")

    def test_highlights_persist_skip_and_stop_server(self):
        res = self.pl.highlights(self.vid, say=lambda *_: None)
        self.assertGreaterEqual(res["selected"], 1)
        rows = self.db.list_candidates(self.vid)
        self.assertEqual(len(rows), len(res["candidates"])); self.assertEqual(rows[0]["rank"], 1)
        saved = json.loads((self.paths.video_work_dir(self.vid) / "candidates.json").read_text())
        self.assertEqual(saved["schema"], 2); self.assertTrue(saved["moments"])
        self.assertTrue(saved["candidates"][0]["evaluation"])         # raw verdict kept for inspection / training
        n1 = self.nreq(); self.assertEqual(n1, 1 + res["evaluated"])
        self.pl.highlights(self.vid, say=lambda *_: None)             # unchanged -> no new LLM requests
        self.assertEqual(self.nreq(), n1)
        res2 = self.pl.highlights(self.vid, count=1, say=lambda *_: None)   # setting changed -> re-run
        self.assertGreater(self.nreq(), n1); self.assertEqual(res2["selected"], 1)
        out = subprocess.run(["pgrep", "-f", str(self.dir / "llama-server")], capture_output=True, text=True).stdout
        self.assertEqual(out.strip(), "")

    def test_requires_transcript(self):
        (self.paths.video_work_dir(self.vid) / "transcript.json").unlink()
        with self.assertRaises(LCFError):
            self.pl.highlights(self.vid, say=lambda *_: None)

    def test_failure_recorded_and_server_stopped(self):
        (self.dir / "replies.json").write_text(json.dumps({"scan": "junk", "eval": "junk"}))
        with self.assertRaises(hl.HighlightError):
            self.pl.highlights(self.vid, say=lambda *_: None)
        self.assertEqual(self.db.get_stage(self.vid, "highlights")["status"], "failed")


if __name__ == "__main__":
    unittest.main()
