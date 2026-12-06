"""llama.cpp integration: a short-lived local llama-server (127.0.0.1 only) used as a context manager.

The server is started for one analysis run and always terminated afterwards, so the model's RAM is released.
Output is constrained with a JSON schema (grammar-based sampling) and still validated by the caller.
"""
import json
import logging
import os
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import proc as _proc, tools
from .errors import Cancelled, LCFError

log = logging.getLogger("lcf.llm")


class LLMError(LCFError): pass


def free_ram_mb() -> int | None:
    """Best-effort available physical RAM in MiB."""
    try:
        if os.name == "nt":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            ms = MS(); ms.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
            return int(ms.ullAvailPhys >> 20)
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except Exception:
        return None
    return None


class LlamaServer:
    _ACTIVE: set = set()

    @classmethod
    def kill_all(cls) -> None:
        for srv in list(cls._ACTIVE):
            try:
                if srv.proc and srv.proc.poll() is None: srv.proc.kill()
            except OSError: pass

    def __init__(self, paths, cfg, model_path: Path):
        self.paths, self.cfg, self.model = paths, cfg, Path(model_path)
        self.proc = None
        self.port = 0
        self._logf = None

    def __enter__(self) -> "LlamaServer":
        c = self.cfg["llm"]
        need = int(self.model.stat().st_size / 1048576 * 1.4) + 400
        have = free_ram_mb()
        if have is not None and have < need:
            log.warning("Only %d MiB RAM free; this model needs about %d MiB. Close other programs.", have, need)
            print(f"  warning: only {have} MiB RAM free (model needs ~{need} MiB); close other programs if it fails.")
        exe = tools.find_llama_server(self.paths, self.cfg)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0)); self.port = s.getsockname()[1]
        cmd = [exe, "-m", str(self.model), "-c", str(c["ctx"]), "-t", str(c["threads"]), "-np", "1",
               "--host", "127.0.0.1", "--port", str(self.port), "--no-webui"]
        log.debug("exec: %s", cmd)
        self._logf = open(self.paths.logs / "llama-server.log", "ab")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        self.proc = subprocess.Popen(cmd, stdout=self._logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                     creationflags=flags)
        LlamaServer._ACTIVE.add(self)
        try:
            self._wait_ready(float(c["startup_timeout_s"]))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def _wait_ready(self, timeout: float) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if _proc.cancelled():
                raise Cancelled("Cancelled.")
            if self.proc.poll() is not None:
                raise LLMError(f"llama-server exited during startup (code {self.proc.returncode}). "
                               f"See logs/llama-server.log (usually out of memory or an unsupported model file).")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=3) as r:
                    if r.status == 200:
                        return
            except urllib.error.HTTPError:
                pass                                  # 503 while the model is loading
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                pass
            time.sleep(0.5)
        raise LLMError("llama-server did not become ready in time (see logs/llama-server.log).")

    def chat(self, messages: list[dict], schema: dict, max_tokens: int | None = None,
             temperature: float | None = None) -> str:
        c = self.cfg["llm"]
        if _proc.cancelled():
            raise Cancelled("Cancelled.")
        body = {"messages": messages, "stream": False,
                "max_tokens": max_tokens or c["max_tokens"],
                "temperature": c["temperature"] if temperature is None else temperature,
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": "result", "strict": True, "schema": schema}}}
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=float(c["request_timeout_s"])) as r:
                data = json.loads(r.read())
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
            if _proc.cancelled():
                raise Cancelled("Cancelled.") from e
            raise LLMError(f"LLM request failed: {e}") from e
        try:
            choice = data["choices"][0]
            if choice.get("finish_reason") == "length":
                log.warning("LLM output hit max_tokens (likely truncated JSON)")
            return choice["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError("Unexpected response from llama-server.") from e

    def __exit__(self, *exc) -> None:
        LlamaServer._ACTIVE.discard(self)
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try: self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill(); self.proc.wait(10)
        if self._logf:
            self._logf.close()
        self.proc = None
