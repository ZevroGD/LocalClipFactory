"""Live resource numbers for the status bar: system CPU %, RAM, and the memory used by this app and its children.
Pure stdlib (ctypes on Windows, /proc on Linux). Every function returns None when it cannot measure."""
import os


def ram_mb() -> tuple[int, int] | None:
    """(total, available) physical RAM in MiB."""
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
            return int(ms.ullTotalPhys >> 20), int(ms.ullAvailPhys >> 20)
        info = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1); info[k] = int(v.split()[0]) // 1024
        return info["MemTotal"], info["MemAvailable"]
    except Exception:
        return None


class CpuSampler:
    """Call percent() periodically; it reports the busy share of all logical CPUs since the previous call."""
    def __init__(self): self._prev = self._read()

    @staticmethod
    def _read():
        try:
            if os.name == "nt":
                import ctypes
                from ctypes import wintypes
                idle, kern, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
                ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user))
                f = lambda t: (t.dwHighDateTime << 32) | t.dwLowDateTime
                total = f(kern) + f(user)                    # kernel time includes idle time
                return total, f(idle)
            with open("/proc/stat") as fh:
                parts = [int(x) for x in fh.readline().split()[1:]]
            return sum(parts), parts[3] + (parts[4] if len(parts) > 4 else 0)
        except Exception:
            return None

    def percent(self) -> float | None:
        cur = self._read()
        prev, self._prev = self._prev, cur
        if not cur or not prev or cur[0] == prev[0]:
            return None
        return max(0.0, min(100.0, 100.0 * (1 - (cur[1] - prev[1]) / (cur[0] - prev[0]))))


def rss_mb(pid: int) -> float | None:
    """Resident memory of one process in MiB."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + \
                           [(n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                            "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                            "PagefileUsage", "PeakPagefileUsage")]
            k32, ps = ctypes.windll.kernel32, ctypes.windll.psapi
            k32.OpenProcess.restype = ctypes.c_void_p
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            ps.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), wintypes.DWORD]
            k32.CloseHandle.argtypes = [ctypes.c_void_p]
            h = k32.OpenProcess(0x1000, False, pid)           # PROCESS_QUERY_LIMITED_INFORMATION
            if not h:
                return None
            try:
                pmc = PMC(); pmc.cb = ctypes.sizeof(PMC)
                ok = ps.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb)
                return pmc.WorkingSetSize / 1048576 if ok else None
            finally:
                k32.CloseHandle(h)
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
    except Exception:
        return None
    return None


def app_memory() -> tuple[float, dict]:
    """(total MiB, {name: MiB}) for this process and the child processes it is running right now."""
    from . import proc
    from .llm import LlamaServer
    parts: dict[str, float] = {}
    me = rss_mb(os.getpid())
    if me is not None:
        parts["app"] = me
    for name, pid in proc.active_children() + [("llama-server", s.proc.pid) for s in list(LlamaServer._ACTIVE) if s.proc]:
        v = rss_mb(pid)
        if v is not None:
            parts[name] = parts.get(name, 0) + v
    return sum(parts.values()), parts
