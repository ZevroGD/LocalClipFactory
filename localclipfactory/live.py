"""Live event hub: the pipeline publishes what is happening (console lines, transcript segments, model tokens,
candidates, ...) and any number of viewers (the desktop window) subscribe. Publishing is cheap and never blocks;
with no subscriber events only land in a small ring buffer."""
import collections
import queue
import threading
import time

_lock = threading.Lock()
_subs: list[queue.Queue] = []
_buf: collections.deque = collections.deque(maxlen=1500)
_task = ""


def emit(type_: str, **data) -> None:
    ev = {"t": time.time(), "type": type_, **data}
    with _lock:
        _buf.append(ev)
        for q in _subs:
            q.put_nowait(ev)


def set_task(label: str) -> None:
    """Describe what the next slow step is (shown as the heading of the live model output / console)."""
    global _task
    _task = label
    emit("task", label=label)


def current_task() -> str:
    return _task


def subscribe(replay: bool = True) -> queue.Queue:
    q: queue.Queue = queue.Queue()
    with _lock:
        if replay:
            for ev in _buf:
                q.put_nowait(ev)
        _subs.append(q)
    return q


def unsubscribe(q: queue.Queue) -> None:
    with _lock:
        if q in _subs:
            _subs.remove(q)


def drain(q: queue.Queue, limit: int = 500) -> list[dict]:
    out = []
    while len(out) < limit:
        try:
            out.append(q.get_nowait())
        except queue.Empty:
            break
    return out
