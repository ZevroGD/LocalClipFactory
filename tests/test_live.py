import http.server
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from localclipfactory import config, live, metrics, proc
from localclipfactory.errors import Cancelled
from localclipfactory.llm import LLMError, LlamaServer
from localclipfactory.paths import Paths


class Hub(unittest.TestCase):
    def test_subscribe_replay_drain_unsubscribe(self):
        live.emit("log", src="t", text="before")
        q = live.subscribe(replay=True)
        live.emit("log", src="t", text="after")
        evs = live.drain(q, 5000)               # the replay buffer can hold up to 1500 older events
        self.assertEqual([e["text"] for e in evs if e["type"] == "log" and e["src"] == "t"][-2:], ["before", "after"])
        live.unsubscribe(q); live.emit("log", src="t", text="later")
        self.assertEqual(live.drain(q), [])

    def test_two_subscribers_each_get_every_event(self):
        a, b = live.subscribe(False), live.subscribe(False)
        live.emit("x", n=1)
        self.assertEqual(len(live.drain(a)), 1); self.assertEqual(len(live.drain(b)), 1)
        live.unsubscribe(a); live.unsubscribe(b)

    def test_proc_run_publishes_console_lines_with_source(self):
        q = live.subscribe(False)
        proc.run([sys.executable, "-c", "print('hello'); print('world')"])
        evs = [e for e in live.drain(q) if e["type"] == "log"]
        live.unsubscribe(q)
        self.assertEqual([e["text"] for e in evs], ["hello", "world"]); self.assertTrue(evs[0]["src"].startswith("python"))

    def test_task_label(self):
        q = live.subscribe(False); live.set_task("Doing a thing")
        self.assertEqual(live.current_task(), "Doing a thing")
        self.assertEqual([e["label"] for e in live.drain(q) if e["type"] == "task"], ["Doing a thing"])
        live.unsubscribe(q)


class Metrics(unittest.TestCase):
    def test_ram_cpu_and_process_memory(self):
        total, avail = metrics.ram_mb()
        self.assertTrue(0 < avail <= total)
        s = metrics.CpuSampler()
        end = time.time() + 0.3
        while time.time() < end: pass
        p = s.percent()
        self.assertTrue(p is None or 0 <= p <= 100)
        self.assertGreater(metrics.rss_mb(os.getpid()), 5)
        total_app, parts = metrics.app_memory()
        self.assertIn("app", parts); self.assertGreater(total_app, 5)
        self.assertIsNone(metrics.rss_mb(2 ** 22 + 12345))

    def test_children_are_counted_while_running(self):
        seen = {}
        t = threading.Thread(target=lambda: proc.run([sys.executable, "-c", "import time; time.sleep(1.5)"]))
        t.start(); time.sleep(0.5)
        seen = metrics.app_memory()[1]
        t.join()
        self.assertTrue(any(k.startswith("python") for k in seen), seen)


def sse_server(chunks, timings=None, plain=False):
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_POST(self):
            n = int(self.headers["Content-Length"]); body = json.loads(self.rfile.read(n))
            H.body = body
            if plain:
                out = json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": "".join(chunks)}}]}).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(out))); self.end_headers()
                self.wfile.write(out); return
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            for c in chunks:
                self.wfile.write(f"data: {json.dumps({'choices': [{'delta': {'content': c}, 'finish_reason': None}]})}\n\n".encode()); self.wfile.flush()
            last = {"choices": [{"delta": {}, "finish_reason": "stop"}]}
            if timings: last["timings"] = timings
            self.wfile.write(f"data: {json.dumps(last)}\n\ndata: [DONE]\n\n".encode())
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, H


class Streaming(unittest.TestCase):
    def setUp(self):
        home = Path(tempfile.mkdtemp(prefix="lcf live "))
        self.paths = Paths(home).ensure(); self.cfg = config.load(self.paths)

    def llm(self, srv):
        s = LlamaServer(self.paths, self.cfg, Path("x")); s.port = srv.server_address[1]; return s

    def test_tokens_streamed_and_assembled(self):
        srv, H = sse_server(['{"a": ', '1}'], timings={"predicted_per_second": 12.5})
        q = live.subscribe(False); live.set_task("Judging candidate 1/1")
        out = self.llm(srv).chat([{"role": "user", "content": "hi"}], {"type": "object"})
        evs = live.drain(q); live.unsubscribe(q); srv.shutdown()
        self.assertEqual(out, '{"a": 1}'); self.assertTrue(H.body["stream"])
        self.assertEqual([e["text"] for e in evs if e["type"] == "token"], ['{"a": ', '1}'])
        start = next(e for e in evs if e["type"] == "llm_start"); end = next(e for e in evs if e["type"] == "llm_end")
        self.assertEqual(start["label"], "Judging candidate 1/1")
        self.assertEqual((end["tokens"], end["tps"], end["finish"]), (2, 12.5, "stop"))

    def test_plain_json_server_still_works(self):
        srv, _ = sse_server(['{"ok": true}'], plain=True)
        q = live.subscribe(False)
        out = self.llm(srv).chat([{"role": "user", "content": "hi"}], {"type": "object"})
        evs = live.drain(q); live.unsubscribe(q); srv.shutdown()
        self.assertEqual(out, '{"ok": true}'); self.assertTrue(any(e["type"] == "llm_end" for e in evs))

    def test_connection_error_and_cancel(self):
        s = LlamaServer(self.paths, self.cfg, Path("x")); s.port = 9           # nothing listens there
        with self.assertRaises(LLMError): s.chat([{"role": "user", "content": "hi"}], {"type": "object"})
        proc.request_cancel()
        try:
            with self.assertRaises(Cancelled): s.chat([{"role": "user", "content": "hi"}], {"type": "object"})
        finally:
            proc.clear_cancel()


if __name__ == "__main__":
    unittest.main()
