"""Native desktop window (Tkinter, standard library only). It shows what the pipeline is doing as it happens:
console output, the transcript as whisper decodes it, the language model's tokens as they are generated,
candidates as they are judged, and CPU/RAM of the machine and of LocalClip Factory itself."""
import collections
import json
import os
import re
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from .. import camera as cam_mod, live, metrics, settings as settings_mod
from ..core import ApiError, App
from ..transcribe import SEGMENT_LINE

FFMPEG_KV = re.compile(r"^(frame|fps|stream_\d+_\d+_q|bitrate|total_size|out_time_us|out_time_ms|out_time|dup_frames|drop_frames|speed|progress)=(.*)$")
SRC_COLORS = {"ffmpeg": "#2563eb", "ffprobe": "#2563eb", "whisper-cli": "#15803d", "yt-dlp": "#b45309",
              "pipeline": "#475569", "error": "#b91c1c"}
STATUS_COLORS = {"selected": "#15803d", "reserve": "#0f766e", "borderline": "#b45309", "rejected": "#9ca3af",
                 "dropped": "#9ca3af", "pending": "#6b7280", "valid": "#15803d", "ACCEPT": "#15803d",
                 "NEEDS_REVIEW": "#b45309", "REJECT": "#b91c1c"}


def fmt(t) -> str:
    t = max(0, int(round(t or 0)))
    return f"{t // 3600}:{t % 3600 // 60:02}:{t % 60:02}" if t >= 3600 else f"{t // 60}:{t % 60:02}"


def open_path(path) -> None:
    path = str(path)
    if os.name == "nt":
        os.startfile(path)                                 # noqa: S606 (opens with the user's default program)
    else:
        subprocess.Popen(["xdg-open", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


class Sparkline(tk.Canvas):
    def __init__(self, master, color="#2563eb", width=96, height=24):
        super().__init__(master, width=width, height=height, highlightthickness=1, highlightbackground="#cbd5e1", bg="white")
        self.w, self.h, self.color, self.vals = width, height, color, collections.deque(maxlen=60)

    def push(self, v) -> None:
        self.vals.append(0 if v is None else max(0, min(100, v)))
        self.delete("all")
        n = len(self.vals)
        pts = []
        for i, v in enumerate(self.vals):
            pts += [self.w - (n - 1 - i) * (self.w / 60), self.h - 2 - v / 100 * (self.h - 4)]
        if len(pts) >= 4:
            self.create_line(*pts, fill=self.color, width=1.5)


class UI:
    def __init__(self, paths, root=None):
        if os.name == "nt":
            try:
                import ctypes
                ctypes.windll.shcore.SetProcessDpiAwareness(1)      # sharp text on high-DPI screens
            except Exception:
                pass
        self.paths = paths
        self.core = App(paths, "")
        self.root = root or tk.Tk()
        self.root.title("LocalClip Factory")
        self.root.geometry("1280x820"); self.root.minsize(1000, 640)
        st = ttk.Style()
        st.theme_use("vista" if "vista" in st.theme_names() else "clam")
        st.configure("Head.TLabel", font=("Segoe UI", 10, "bold"))
        self.q = live.subscribe()
        self.cur_vid = None
        self.D = None
        self.stats: dict[str, str] = {}
        self.llm = None
        self.metrics: dict = {}
        self._metrics_seen = 0
        self.sel_cache: dict = {}
        self._build()
        self._stop = False
        self._stop_evt = threading.Event()
        self._after: dict[str, str] = {}
        self._sampler = threading.Thread(target=self._sample_metrics, daemon=True, name="lcf-metrics")
        self._sampler.start()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self._after["pump"] = self.root.after(60, self._pump)
        self._after["refresh"] = self.root.after(200, self.refresh_all)

    # ================================================================ layout
    def _build(self) -> None:
        r = self.root
        top = ttk.Frame(r, padding=(8, 6)); top.pack(fill="x")
        ttk.Label(top, text="Video URL or file:").pack(side="left")
        self.e_target = ttk.Entry(top); self.e_target.pack(side="left", fill="x", expand=True, padx=6)
        self.e_target.bind("<Return>", lambda e: self.add_video())
        ttk.Button(top, text="Browse…", command=self.browse).pack(side="left")
        self.v_analyse = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="analyse after adding", variable=self.v_analyse).pack(side="left", padx=8)
        ttk.Button(top, text="Add", command=self.add_video).pack(side="left")
        self.l_tools = ttk.Label(top, foreground="#b91c1c"); self.l_tools.pack(side="left", padx=10)

        body = ttk.PanedWindow(r, orient="horizontal"); body.pack(fill="both", expand=True, padx=8)
        left = ttk.Frame(body, width=330); left.pack_propagate(False); body.add(left, weight=0)
        self.tv_videos = ttk.Treeview(left, columns=("status", "clips"), height=12, selectmode="browse")
        self.tv_videos.heading("#0", text="Videos"); self.tv_videos.heading("status", text="Status"); self.tv_videos.heading("clips", text="Clips")
        self.tv_videos.column("#0", width=190); self.tv_videos.column("status", width=62, anchor="w"); self.tv_videos.column("clips", width=50, anchor="e")
        self.tv_videos.pack(fill="both", expand=True)
        self.tv_videos.bind("<<TreeviewSelect>>", self.on_select_video)
        self.l_vinfo = ttk.Label(left, wraplength=300, justify="left", foreground="#475569"); self.l_vinfo.pack(fill="x", pady=4)
        ttk.Button(left, text="Analyse selected", command=lambda: self.analyse(False)).pack(fill="x", pady=1)
        ttk.Button(left, text="Force full re-analysis", command=lambda: self.analyse(True)).pack(fill="x", pady=1)
        ttk.Button(left, text="Run a single step…", command=self.step_dialog).pack(fill="x", pady=1)
        ttk.Button(left, text="Remove video…", command=self.remove_video).pack(fill="x", pady=(1, 6))
        self.l_cam = ttk.Label(left, text="", wraplength=300, justify="left", foreground="#475569"); self.l_cam.pack(fill="x", pady=(8, 2))
        ttk.Button(left, text="Detect camera", command=self.detect_camera).pack(fill="x", pady=1)
        ttk.Button(left, text="Adjust camera…", command=self.adjust_camera).pack(fill="x", pady=1)

        self.nb = ttk.Notebook(body); body.add(self.nb, weight=5)
        (self.tab_live, self.tab_cand, self.tab_clips, self.tab_tx, self.tab_models, self.tab_set, self.tab_adv, self.tab_jobs,
         self.tab_log) = (ttk.Frame(self.nb, padding=6) for _ in range(9))
        for t, name in ((self.tab_live, "Live"), (self.tab_cand, "Candidates"), (self.tab_clips, "Clips"), (self.tab_tx, "Transcript"),
                        (self.tab_models, "Models & tools"), (self.tab_set, "Settings"), (self.tab_adv, "Advanced"),
                        (self.tab_jobs, "Jobs"), (self.tab_log, "Log")):
            self.nb.add(t, text=name)
        self._build_live(); self._build_cand(); self._build_clips(); self._build_tx(); self._build_models(); self._build_settings(); self._build_adv(); self._build_jobs(); self._build_log()
        self.nb.bind("<<NotebookTabChanged>>", self._on_tab)

        bar = ttk.Frame(r, padding=(8, 4)); bar.pack(fill="x", side="bottom")
        self.sp_ram = Sparkline(bar, "#7c3aed"); self.sp_ram.pack(side="right")
        self.sp_cpu = Sparkline(bar, "#2563eb"); self.sp_cpu.pack(side="right", padx=4)
        self.l_metrics = ttk.Label(bar, text="", anchor="e"); self.l_metrics.pack(side="right", padx=8)
        self.b_cancel = ttk.Button(bar, text="Cancel", command=self.cancel_job, state="disabled"); self.b_cancel.pack(side="left")
        self.pb = ttk.Progressbar(bar, length=180, maximum=100); self.pb.pack(side="left", padx=6)
        self.l_job = ttk.Label(bar, text="Idle.", anchor="w"); self.l_job.pack(side="left", fill="x", expand=True)

    def _text(self, parent, mono=True, height=8) -> ScrolledText:
        t = ScrolledText(parent, height=height, wrap="word", state="disabled", borderwidth=1, relief="solid")
        if mono:
            t.configure(font="TkFixedFont")
        for name, col in SRC_COLORS.items():
            t.tag_configure(name, foreground=col)
        t.tag_configure("head", foreground="#7c3aed", font=("Segoe UI", 9, "bold"))
        t.tag_configure("tok", foreground="#111827")
        t.tag_configure("dim", foreground="#6b7280")
        t.tag_configure("ok", foreground="#15803d"); t.tag_configure("bad", foreground="#b91c1c")
        return t

    def _build_live(self) -> None:
        f = self.tab_live
        self.l_task = ttk.Label(f, text="Nothing running. Add a video or press Analyse.", style="Head.TLabel", wraplength=900, justify="left")
        self.l_task.pack(fill="x")
        self.l_stats = ttk.Label(f, text="", foreground="#475569"); self.l_stats.pack(fill="x", pady=(0, 4))
        pv = ttk.PanedWindow(f, orient="vertical"); pv.pack(fill="both", expand=True)
        ph = ttk.PanedWindow(pv, orient="horizontal"); pv.add(ph, weight=3)
        a = ttk.LabelFrame(ph, text="Model output (live)"); ph.add(a, weight=1)
        self.t_model = self._text(a); self.t_model.pack(fill="both", expand=True)
        b = ttk.LabelFrame(ph, text="Live transcript"); ph.add(b, weight=1)
        self.t_trans = self._text(b, mono=False); self.t_trans.pack(fill="both", expand=True)
        c = ttk.LabelFrame(pv, text="Candidates (live)"); pv.add(c, weight=2)
        self.tv_live = self._cand_tree(c, height=6)
        d = ttk.LabelFrame(pv, text="Console"); pv.add(d, weight=3)
        row = ttk.Frame(d); row.pack(fill="x")
        self.v_follow = tk.BooleanVar(value=True)
        ttk.Checkbutton(row, text="follow", variable=self.v_follow).pack(side="left")
        ttk.Button(row, text="Clear", command=lambda: self._clear(self.t_console)).pack(side="left", padx=6)
        self.t_console = self._text(d); self.t_console.pack(fill="both", expand=True)

    def _cand_tree(self, parent, height=10, extra=False):
        cols = ("time", "dur", "score", "kind", "what") + (("rating",) if extra else ())
        tv = ttk.Treeview(parent, columns=cols, height=height, selectmode="extended")
        tv.heading("#0", text="Status"); tv.column("#0", width=110)
        for col, w, txt in (("time", 90, "Time"), ("dur", 45, "Sec"), ("score", 55, "Score"), ("kind", 120, "Kind"), ("what", 420, "What happens"), ("rating", 60, "Rating")):
            if col in cols:
                tv.heading(col, text=txt); tv.column(col, width=w, anchor="w" if col in ("kind", "what") else "center")
        for tag, col in STATUS_COLORS.items():
            tv.tag_configure(tag, foreground=col)
        sb = ttk.Scrollbar(parent, command=tv.yview); tv.configure(yscrollcommand=sb.set)
        tv.pack(side="left", fill="both", expand=True); sb.pack(side="right", fill="y")
        return tv

    def _build_cand(self) -> None:
        f = self.tab_cand
        row = ttk.Frame(f); row.pack(fill="x", pady=(0, 4))
        for txt, cmd in (("Select recommended", self.select_recommended), ("Produce selected…", self.produce_dialog), ("Preview", self.preview),
                         ("Good", lambda: self.rate("candidate", "good")), ("Bad", lambda: self.rate("candidate", "bad")),
                         ("Clear rating", lambda: self.rate("candidate", "clear"))):
            ttk.Button(row, text=txt, command=cmd).pack(side="left", padx=2)
        ttk.Label(row, text="  Your Good/Bad ratings are saved to teach the clip picker later.", foreground="#475569").pack(side="left")
        pv = ttk.PanedWindow(f, orient="vertical"); pv.pack(fill="both", expand=True)
        fr = ttk.Frame(pv); pv.add(fr, weight=3)
        self.tv_cand = self._cand_tree(fr, extra=True)
        self.tv_cand.bind("<<TreeviewSelect>>", self.on_select_cand)
        self.t_cand = self._text(pv, mono=False); pv.add(self.t_cand, weight=2)

    def _build_clips(self) -> None:
        f = self.tab_clips
        row = ttk.Frame(f); row.pack(fill="x", pady=(0, 4))
        for txt, cmd in (("▶ Play", self.play_clip), ("Open folder", self.open_clip_folder), ("Copy description", self.copy_desc),
                         ("Approve", lambda: self.rate("clip", "good")), ("Reject", lambda: self.rate("clip", "bad")),
                         ("Clear", lambda: self.rate("clip", "clear"))):
            ttk.Button(row, text=txt, command=cmd).pack(side="left", padx=2)
        pv = ttk.PanedWindow(f, orient="vertical"); pv.pack(fill="both", expand=True)
        fr = ttk.Frame(pv); pv.add(fr, weight=1)
        self.tv_clips = ttk.Treeview(fr, columns=("decision", "title", "rating"), height=8, selectmode="browse")
        self.tv_clips.heading("#0", text="Clip"); self.tv_clips.column("#0", width=110)
        for col, w, txt in (("decision", 120, "QC"), ("title", 520, "Title"), ("rating", 70, "Your rating")):
            self.tv_clips.heading(col, text=txt); self.tv_clips.column(col, width=w)
        for tag, col in STATUS_COLORS.items():
            self.tv_clips.tag_configure(tag, foreground=col)
        self.tv_clips.pack(fill="both", expand=True)
        self.tv_clips.bind("<<TreeviewSelect>>", self.on_select_clip)
        self.t_clip = self._text(pv, mono=False); pv.add(self.t_clip, weight=2)

    def _build_tx(self) -> None:
        self.t_tx = self._text(self.tab_tx, mono=False); self.t_tx.pack(fill="both", expand=True)

    def _build_models(self) -> None:
        f = self.tab_models
        ttk.Label(f, text="Tools", style="Head.TLabel").pack(anchor="w")
        self.tv_tools = ttk.Treeview(f, columns=("state", "path"), height=5, selectmode="none")
        self.tv_tools.heading("#0", text="Tool"); self.tv_tools.heading("state", text="State"); self.tv_tools.heading("path", text="Location")
        self.tv_tools.column("#0", width=120); self.tv_tools.column("state", width=80); self.tv_tools.column("path", width=600)
        self.tv_tools.pack(fill="x")
        row0 = ttk.Frame(f); row0.pack(anchor="w", pady=4)
        ttk.Button(row0, text="Install / update tools", command=self.install_tools).pack(side="left", padx=2)
        ttk.Button(row0, text="Install camera detection (OpenCV, optional, ~100 MB)", command=self.install_opencv).pack(side="left", padx=2)
        ttk.Label(f, text="Models", style="Head.TLabel").pack(anchor="w", pady=(8, 0))
        self.tv_models = ttk.Treeview(f, columns=("kind", "state", "size", "licence", "update", "note"), height=7, selectmode="browse")
        for col, w, txt in (("#0", 120, "Model"), ("kind", 70, "Type"), ("state", 90, "State"), ("size", 80, "Size"), ("licence", 100, "Licence"), ("update", 110, "Updates"), ("note", 380, "Note")):
            self.tv_models.heading(col, text=txt); self.tv_models.column(col, width=w)
        self.tv_models.pack(fill="x")
        row = ttk.Frame(f); row.pack(anchor="w", pady=4)
        ttk.Button(row, text="Download selected", command=self.download_model).pack(side="left", padx=2)
        ttk.Button(row, text="Delete selected", command=self.delete_model).pack(side="left", padx=2)
        ttk.Button(row, text="Check for updates", command=lambda: self.core.check_model_updates()).pack(side="left", padx=2)
        ttk.Label(f, text="This computer", style="Head.TLabel").pack(anchor="w", pady=(10, 0))
        self.l_status = ttk.Label(f, text="", justify="left", foreground="#475569"); self.l_status.pack(anchor="w")
        rowf = ttk.Frame(f); rowf.pack(anchor="w", pady=4)
        for txt, key in (("Open app folder", "root"), ("Open config.json", "config"), ("Open logs", "logs"), ("Open produced clips", "exports"), ("Open models", "models")):
            ttk.Button(rowf, text=txt, command=lambda k=key: self.open_known(k)).pack(side="left", padx=2)

    def _build_settings(self) -> None:
        self.set_frame = self.tab_set
        self.set_vars: dict = {}

    def _build_log(self) -> None:
        row = ttk.Frame(self.tab_log); row.pack(fill="x")
        ttk.Button(row, text="Refresh", command=self.load_log).pack(side="left")
        ttk.Label(row, text="  logs/lcf.log (last 300 lines)", foreground="#475569").pack(side="left")
        self.v_debug = tk.BooleanVar(value=False)
        ttk.Checkbutton(row, text="Debug logging (records every command and line of output)", variable=self.v_debug,
                        command=lambda: self.core.set_debug(self.v_debug.get())).pack(side="right")
        self.t_log = self._text(self.tab_log); self.t_log.pack(fill="both", expand=True)

    # ================================================================ text helpers
    def _append(self, w, text, tag=None, cap=4000, follow=True) -> None:
        w.configure(state="normal")
        w.insert("end", text, tag)
        lines = int(w.index("end-1c").split(".")[0])
        if lines > cap:
            w.delete("1.0", f"{lines - cap + 300}.0")
        w.configure(state="disabled")
        if follow:
            w.see("end")

    def _clear(self, w) -> None:
        w.configure(state="normal"); w.delete("1.0", "end"); w.configure(state="disabled")

    def _set(self, w, text) -> None:
        self._clear(w); self._append(w, text, follow=False)

    # ================================================================ live events
    def _pump(self) -> None:
        try:
            tokens: list[str] = []
            for ev in live.drain(self.q, 800):
                if ev["type"] == "token":
                    tokens.append(ev["text"])
                    if self.llm: self.llm["n"] += 1
                    continue
                if tokens:
                    self._append(self.t_model, "".join(tokens), "tok"); tokens = []
                self._handle(ev)
            if tokens:
                self._append(self.t_model, "".join(tokens), "tok")
            self._tick()
        except Exception as e:                                   # a display glitch must never stop the UI loop
            import logging
            logging.getLogger("lcf.ui").error("UI pump error: %r", e, exc_info=True)
        if not self._stop:
            self._after["pump"] = self.root.after(60, self._pump)

    def _handle(self, ev: dict) -> None:
        t = ev["type"]
        if t == "log":
            self._on_log(ev["src"], ev["text"])
        elif t == "segment":
            self._append(self.t_trans, f"[{fmt(ev['start'])}] {ev['text']}\n")
        elif t == "task":
            self.l_task.configure(text=ev["label"])
            self._append(self.t_console, f"── {ev['label']}\n", "head", follow=self.v_follow.get())
        elif t == "llm_start":
            self._append(self.t_model, f"\n▶ {ev.get('label') or 'model request'}\n", "head")
            self.llm = {"t0": time.time(), "n": 0}
        elif t == "llm_end":
            self._append(self.t_model, f"\n■ {ev['tokens']} tokens in {ev['seconds']}s ({ev['tps']} tokens/s)\n", "dim")
            self.stats["llm"] = f"model {ev['tps']} tokens/s"; self.llm = None
        elif t == "moments":
            kinds = collections.Counter(m["kind"].replace("_", " ") for m in ev["items"])
            self._append(self.t_console, f"Found {len(ev['items'])} moments: " + (", ".join(f"{n}× {k}" for k, n in kinds.items()) or "none") + "\n", "ok", follow=self.v_follow.get())
        elif t == "candidate":
            self._upsert_cand(self.tv_live, ev["c"])
        elif t == "clip":
            self._append(self.t_console, f"Clip {ev['id']}: {ev['decision']} — {ev['title']}\n", "ok", follow=self.v_follow.get())
        elif t == "job_start":
            self.stats.clear(); self.llm = None
            for w in (self.t_model, self.t_trans):
                self._clear(w)
            self.tv_live.delete(*self.tv_live.get_children())
            self._append(self.t_console, f"\n===== {ev['title']} =====\n", "head", follow=self.v_follow.get())
            if ev["kind"] != "preview":
                self.nb.select(self.tab_live)
        elif t == "job_end":
            ok = ev["status"] == "done"
            msg = {"done": "✓ finished", "cancelled": "✗ cancelled"}.get(ev["status"], f"✗ failed: {ev.get('error')}")
            self._append(self.t_console, msg + "\n", "ok" if ok else "bad", follow=self.v_follow.get())
            self.l_task.configure(text="Done. Open the Candidates / Clips tab for the results." if ok else msg)
            self.refresh_all()
            if ok and ev["kind"] == "preview" and ev.get("result"):
                open_path(ev["result"])

    def _on_log(self, src: str, text: str) -> None:
        m = FFMPEG_KV.match(text)
        if m:                                                     # ffmpeg -progress key=value lines -> one status entry
            k, v = m.groups()
            d = self.__dict__.setdefault("_ffkv", {})
            d[k] = v
            if k == "progress" or k == "speed":
                self.stats["ffmpeg"] = f"ffmpeg frame {d.get('frame', '?')}, {d.get('fps', '?')} fps, speed {d.get('speed', '?')}"
            return
        if SEGMENT_LINE.match(text):
            return                                                # shown in the transcript pane instead
        m = re.search(r"progress\s*=\s*(\d+)%", text)
        if m:
            self.stats["whisper"] = f"whisper {m.group(1)}%"; return
        m = re.match(r"^download:\s*([\d.]+)%", text)
        if m:
            self.stats["yt-dlp"] = f"download {m.group(1)}%"; return
        tag = "error" if re.search(r"\b(error|failed|exception)\b", text, re.I) else (src if src in SRC_COLORS else None)
        self._append(self.t_console, f"[{src}] {text}\n", tag, follow=self.v_follow.get())

    def _upsert_cand(self, tv, c: dict) -> None:
        vals = (f"{fmt(c['start'])}-{fmt(c['end'])}", round(c["duration"]), "" if c.get("score") in (None, 0) and c["status"] in ("pending", "rejected") else c["score"],
                (c.get("kind") or "").replace("_", " "), (c.get("title") or c.get("reason") or "")[:140])
        label = (f"#{c['rank']} " if c.get("rank") else "") + c["status"]
        if tv.exists(c["id"]):
            tv.item(c["id"], text=label, values=vals, tags=(c["status"],))
        else:
            tv.insert("", "end", iid=c["id"], text=label, values=vals, tags=(c["status"],))

    def _tick(self) -> None:
        job = self.core.runner.current
        jobs = self.core.runner.jobs
        if job:
            self.l_job.configure(text=f"{job.title} — {job.label}", foreground="black")
            self.pb["value"] = job.progress * 100; self.b_cancel.configure(state="normal")
        else:
            last = max(jobs.values(), key=lambda j: j.id) if jobs else None
            self.pb["value"] = 0; self.b_cancel.configure(state="disabled")
            if last and last.status == "failed":
                self.l_job.configure(text=f"Last job failed: {last.error}", foreground="#b91c1c")
            else:
                self.l_job.configure(text="Idle." if not last else f"Last job: {last.title} ({last.status})", foreground="black")
        parts = list(v for k, v in self.stats.items() if not k.startswith("_"))
        if self.llm and self.llm["n"]:
            dt = max(time.time() - self.llm["t0"], 1e-6)
            parts = [p for p in parts if not p.startswith("model ")] + [f"model: {self.llm['n']} tokens, {self.llm['n'] / dt:.1f}/s"]
        self.l_stats.configure(text="   |   ".join(parts))
        if self.nb.select() == str(self.tab_jobs) and time.time() - getattr(self, "_jobs_t", 0) > 1.0:
            self._jobs_t = time.time(); self.fill_jobs()
        m = self.metrics
        if m and m.get("n", 0) != self._metrics_seen:
            self._metrics_seen = m["n"]
            if m.get("cpu") is not None: self.sp_cpu.push(m["cpu"])
            if m.get("ram"): self.sp_ram.push(100 * (m["ram"][0] - m["ram"][1]) / max(m["ram"][0], 1))
            ram = m.get("ram")
            txt = (f"CPU {m['cpu']:.0f}%   " if m.get("cpu") is not None else "") + \
                  (f"RAM {(ram[0] - ram[1]) / 1024:.1f}/{ram[0] / 1024:.1f} GB   " if ram else "") + \
                  f"LocalClip {m['app'][0] / 1024:.2f} GB"
            big = ", ".join(f"{k} {v / 1024:.2f}" for k, v in sorted(m["app"][1].items(), key=lambda kv: -kv[1])[:3])
            self.l_metrics.configure(text=txt + (f" ({big})" if big else ""))

    def _sample_metrics(self) -> None:
        cpu = metrics.CpuSampler(); n = 0
        while not self._stop_evt.wait(1.0):
            try:
                n += 1
                self.metrics = {"n": n, "cpu": cpu.percent(), "ram": metrics.ram_mb(), "app": metrics.app_memory()}
            except Exception:
                pass

    # ================================================================ data refresh
    def refresh_all(self) -> None:
        try:
            S = self.core.state()
        except Exception as e:
            self.l_job.configure(text=f"Cannot read state: {e}"); return
        self.S = S
        keep = self.cur_vid
        self.tv_videos.delete(*self.tv_videos.get_children())
        for v in S["videos"]:
            self.tv_videos.insert("", "end", iid=v["id"], text=v["title"] or v["id"], values=(v["status"], f"{v['selected']}/{v['clips']}"),
                                  tags=("ACCEPT" if v["status"] == "ready" else "REJECT" if v["status"] == "failed" else "pending",))
        if keep and self.tv_videos.exists(keep):
            self.tv_videos.selection_set(keep)
        missing = [k for k, v in S["tools"].items() if not v and k != "opencv"]
        self.l_tools.configure(text=("Missing: " + ", ".join(missing) + "  → Models & tools tab") if missing else "")
        self._fill_models(S)
        if not self.set_vars:
            self._fill_settings(S)
        if self.cur_vid:
            self.load_video(self.cur_vid)

    def on_select_video(self, _e=None) -> None:
        sel = self.tv_videos.selection()
        if sel:
            self.cur_vid = sel[0]; self.load_video(sel[0])
            v = next((x for x in self.S["videos"] if x["id"] == sel[0]), None)
            if v:
                self.l_vinfo.configure(text=f"{v['id']}\n{fmt(v['duration'])}  {v['channel'] or ''}" + (f"\n{v['error']}" if v["error"] else ""))

    def load_video(self, vid: str) -> None:
        try:
            self.D = D = self.core.video(vid)
        except ApiError:
            return
        fb = D["feedback"]
        self.l_cam.configure(text=cam_mod.describe(D.get("camera")))
        keep = set(self.tv_cand.selection())
        self.tv_cand.delete(*self.tv_cand.get_children())
        order = {"selected": 0, "reserve": 1, "borderline": 2, "dropped": 3, "rejected": 4}
        for c in sorted(D["candidates"], key=lambda c: (order.get(c["status"], 5), c.get("rank") or 999)):
            summ = {"id": c["id"], "start": c["start"], "end": c["end"], "duration": c["duration"], "status": c["status"], "rank": c.get("rank"),
                    "score": c["final_score"], "title": c["title"], "reason": c.get("reject_reason"), "kind": (c.get("moment") or {}).get("kind", "")}
            self._upsert_cand(self.tv_cand, summ)
            r = fb.get(f"candidate:{c['id']}", {}).get("verdict")
            self.tv_cand.set(c["id"], "rating", {"good": "good", "bad": "bad"}.get(r, ""))
        for i in keep:
            if self.tv_cand.exists(i):
                self.tv_cand.selection_add(i)
        self.tv_clips.delete(*self.tv_clips.get_children())
        for c in D["clips"]:
            r = fb.get(f"clip:{c['id']}", {}).get("verdict")
            self.tv_clips.insert("", "end", iid=c["id"], text=c["id"], values=(c["decision"] or "QC skipped", c["title"], {"good": "approved", "bad": "rejected"}.get(r, "")),
                                 tags=(c["decision"] or "pending",))
        self.nb.tab(self.tab_cand, text=f"Candidates ({len(D['candidates'])})"); self.nb.tab(self.tab_clips, text=f"Clips ({len(D['clips'])})")
        self._tx_loaded = None
        if self.nb.select() == str(self.tab_tx):
            self.load_transcript()

    def _on_tab(self, _e=None) -> None:
        cur = self.nb.select()
        if cur == str(self.tab_tx): self.load_transcript()
        elif cur == str(self.tab_log): self.load_log()
        elif cur == str(self.tab_adv): self.fill_adv()
        elif cur == str(self.tab_jobs): self.fill_jobs()

    def load_transcript(self) -> None:
        if not self.cur_vid or getattr(self, "_tx_loaded", None) == self.cur_vid:
            return
        try:
            t = self.core.transcript(self.cur_vid)
        except ApiError as e:
            self._set(self.t_tx, str(e)); return
        self._tx_loaded = self.cur_vid
        self._set(self.t_tx, f"model {t['model']}, language {t['language']}  (whisper may hallucinate text on music or silence)\n\n" +
                  "\n".join(f"[{fmt(s['start'])}] {s['text']}" for s in t["segments"]))

    def load_log(self) -> None:
        self._set(self.t_log, self.core.log_tail(300)); self.t_log.see("end")

    def on_select_cand(self, _e=None) -> None:
        sel = self.tv_cand.selection()
        c = next((x for x in (self.D or {}).get("candidates", []) if sel and x["id"] == sel[-1]), None)
        if not c:
            return
        e = c.get("evaluation") or {}
        lines = [f"{c['status'].upper()}  {fmt(c['start'])}-{fmt(c['end'])} ({c['duration']:.0f}s)   score {c['final_score']}   moment: {(c.get('moment') or {}).get('kind', '')} — {(c.get('moment') or {}).get('why', '')}",
                 "", f"What happens: {c.get('title', '')}", f"Payoff: {c.get('reason', '')}"]
        if c.get("reject_reason"): lines.append(f"Why not: {c['reject_reason']}")
        lines += [f"Penalty -{p['points']}: {p['why']}" for p in c.get("penalties", [])]
        lines += ["", "Transcript:", c.get("transcript", "")]
        if e: lines += ["", "Evaluation:", json.dumps(e, ensure_ascii=False, indent=1)]
        self._set(self.t_cand, "\n".join(lines))

    def on_select_clip(self, _e=None) -> None:
        sel = self.tv_clips.selection()
        c = next((x for x in (self.D or {}).get("clips", []) if sel and x["id"] == sel[0]), None)
        if not c:
            return
        m, q = c.get("metadata") or {}, c.get("qc") or {}
        lines = [f"{c['decision'] or 'QC skipped'}   {c['path']}", ""] + [f"• {r}" for r in q.get("reasons", [])] + [f"! {f}" for f in m.get("flags", [])]
        rv = q.get("model_review")
        if rv: lines += ["", f"Model review: {rv['decision']} {rv.get('scores')} — {rv['reasoning']}"]
        lines += ["", "Title: " + (m.get("title") or c["title"] or ""), "", "Description:", m.get("description", ""), "",
                  "Pinned comment idea: " + (m.get("pinned_comment") or "-"), "", "QC results are suggestions; AI scores are not objective."]
        self._set(self.t_clip, "\n".join(lines))

    # ================================================================ actions
    def _submit(self, fn, body: dict):
        try:
            return fn(body)
        except ApiError as e:
            mm = e.extra.get("missing_models")
            if e.status == 409 and mm:
                txt = "These models are needed and not installed yet:\n\n" + "\n".join(
                    f"• {m['key']}  (~{m['approx_mb']} MiB, {m['license']})" + (f"\n   {m['note']}" if m.get("note") else "") for m in mm) + \
                    "\n\nThey are downloaded once, verified, and stored in the models folder. Download now?"
                if messagebox.askyesno("Download models?", txt):
                    for m in mm:
                        self.core.download_model(m["key"])
                    return fn({**body, "models_ok": True})
                return None
            messagebox.showerror("LocalClip Factory", str(e))
        return None

    def browse(self) -> None:
        p = filedialog.askopenfilename(title="Choose a video", filetypes=[("Video files", "*.mp4 *.mkv *.mov *.webm *.avi *.m4v"), ("All files", "*.*")])
        if p:
            self.e_target.delete(0, "end"); self.e_target.insert(0, p)

    def add_video(self) -> None:
        t = self.e_target.get().strip().strip('"')
        if not t:
            return messagebox.showinfo("LocalClip Factory", "Enter a video URL (only videos you may repurpose) or choose a file.")
        if self._submit(self.core.add_video, {"target": t, "analyse": self.v_analyse.get()}):
            self.e_target.delete(0, "end")

    def analyse(self, force: bool) -> None:
        if not self.cur_vid:
            return messagebox.showinfo("LocalClip Factory", "Select a video first.")
        self._submit(lambda b: self.core.analyse(self.cur_vid, b), {"force": force})

    def cancel_job(self) -> None:
        j = self.core.runner.current
        if j:
            self.core.runner.cancel(j.id)

    def _sel_ids(self, tv):
        return list(tv.selection())

    def select_recommended(self) -> None:
        ids = [c["id"] for c in (self.D or {}).get("candidates", []) if c["status"] == "selected"]
        self.tv_cand.selection_set(ids)

    def produce_dialog(self) -> None:
        ids = self._sel_ids(self.tv_cand)
        if not ids:
            return messagebox.showinfo("LocalClip Factory", "Select one or more candidates first (Select recommended picks the AI's choices).")
        d = tk.Toplevel(self.root); d.title("Produce clips"); d.transient(self.root); d.resizable(False, False)
        f = ttk.Frame(d, padding=12); f.pack()
        S = self.S["settings"]
        vals = {"layout": tk.StringVar(value=""), "preset": tk.StringVar(value=""), "res": tk.StringVar(value=""), "noqc": tk.BooleanVar(value=False)}
        ttk.Label(f, text=f"Produce {len(ids)} clip(s)", style="Head.TLabel").grid(columnspan=2, sticky="w", pady=(0, 6))
        for i, (lab, key, opts, cur) in enumerate((("Layout", "layout", ["", "blur_fit", "center_crop", "cam_top"], S["render.layout"]),
                                                  ("Captions", "preset", ["", "classic", "bold", "boxed", "karaoke"], S["captions.preset"]),
                                                  ("Size", "res", ["", "720", "1080"], S["render.resolution"])), 1):
            ttk.Label(f, text=lab).grid(row=i, column=0, sticky="w", pady=2)
            ttk.Combobox(f, textvariable=vals[key], values=opts, state="readonly", width=16).grid(row=i, column=1, padx=6)
        ttk.Label(f, text=f"(blank = current setting)", foreground="#6b7280").grid(row=4, columnspan=2, sticky="w")
        ttk.Checkbutton(f, text="skip quality review", variable=vals["noqc"]).grid(row=5, columnspan=2, sticky="w", pady=(4, 0))
        vals["force"] = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, text="redo everything (re-render, new title, new review)", variable=vals["force"]).grid(row=6, columnspan=2, sticky="w", pady=(0, 4))

        def go():
            d.destroy()
            self._submit(lambda b: self.core.produce(self.cur_vid, b), {"clips": ids, "layout": vals["layout"].get(), "preset": vals["preset"].get(),
                                                                         "res": int(vals["res"].get() or 0) or None, "no_qc": vals["noqc"].get(), "force": vals["force"].get()})
        ttk.Button(f, text="Produce", command=go).grid(row=7, column=1, sticky="e", pady=(8, 0))
        d.grab_set()

    def preview(self) -> None:
        ids = self._sel_ids(self.tv_cand)
        if len(ids) != 1:
            return messagebox.showinfo("LocalClip Factory", "Select one candidate to preview.")
        try:
            self.core.preview(self.cur_vid, ids[0])
        except ApiError as e:
            messagebox.showerror("LocalClip Factory", str(e))

    def rate(self, kind: str, verdict: str) -> None:
        tv = self.tv_cand if kind == "candidate" else self.tv_clips
        for cid in self._sel_ids(tv):
            try:
                self.core.feedback({"video_id": self.cur_vid, "cand_id": cid, "kind": kind, "verdict": verdict})
            except ApiError as e:
                return messagebox.showerror("LocalClip Factory", str(e))
        self.load_video(self.cur_vid)

    def _clip(self):
        sel = self.tv_clips.selection()
        return next((c for c in (self.D or {}).get("clips", []) if sel and c["id"] == sel[0]), None)

    def play_clip(self) -> None:
        c = self._clip()
        if c: open_path(self.paths.root / c["path"])

    def open_clip_folder(self) -> None:
        c = self._clip()
        if c: open_path((self.paths.root / c["path"]).parent)

    def copy_desc(self) -> None:
        c = self._clip()
        if c:
            self.root.clipboard_clear(); self.root.clipboard_append((c.get("metadata") or {}).get("description", ""))

    def install_tools(self) -> None:
        self.core.install_tools()

    def install_opencv(self) -> None:
        self.core.install_opencv()

    def detect_camera(self) -> None:
        if not self.cur_vid:
            return messagebox.showinfo("LocalClip Factory", "Select a video first.")
        try:
            self.core.camera_detect(self.cur_vid)
        except ApiError as e:
            if e.extra.get("need_opencv"):
                if messagebox.askyesno("Camera detection", "Detecting the camera needs OpenCV (optional, about 100 MB, stored inside the app folder).\n\n"
                                       "Install it now? (You can also use Adjust camera… to draw the region by hand.)"):
                    self.core.install_opencv()
            else:
                messagebox.showerror("LocalClip Factory", str(e))

    def adjust_camera(self) -> None:
        if not self.cur_vid:
            return messagebox.showinfo("LocalClip Factory", "Select a video first.")
        try:
            png = self.core.camera_frame(self.cur_vid)
        except ApiError as e:
            return messagebox.showerror("LocalClip Factory", str(e))
        vid = self.cur_vid
        d = tk.Toplevel(self.root); d.title("Camera region"); d.transient(self.root)
        img = tk.PhotoImage(file=png)
        W, H = img.width(), img.height()
        ttk.Label(d, text="Drag a rectangle around the streamer's webcam. It will be shown on top of the short.", padding=6).pack(anchor="w")
        cv = tk.Canvas(d, width=W, height=H, highlightthickness=0, cursor="crosshair"); cv.pack(padx=8)
        cv.image = img                                           # keep a reference or Tk drops the picture
        cv.create_image(0, 0, anchor="nw", image=img)
        st = {"rect": None, "start": None, "item": None}
        cam = (self.D or {}).get("camera") or {}
        if cam.get("found") and cam.get("mode") == "overlay":
            x, y, w, h = cam["rect"]; st["rect"] = [x * W, y * H, (x + w) * W, (y + h) * H]

        def draw():
            if st["item"]: cv.delete(st["item"])
            if st["rect"]:
                st["item"] = cv.create_rectangle(*st["rect"], outline="#ef4444", width=3)

        def clamp(e): return min(max(e.x, 0), W), min(max(e.y, 0), H)

        def press(e): st["start"] = clamp(e); st["rect"] = [*st["start"], *st["start"]]; draw()

        def drag(e):
            (sx, sy), (x, y) = st["start"], clamp(e)
            st["rect"] = [min(sx, x), min(sy, y), max(sx, x), max(sy, y)]; draw()
        cv.bind("<ButtonPress-1>", press); cv.bind("<B1-Motion>", drag); draw()
        row = ttk.Frame(d, padding=8); row.pack(fill="x")

        def save():
            r = st["rect"]
            if not r or r[2] - r[0] < 0.04 * W or r[3] - r[1] < 0.04 * H:
                return messagebox.showinfo("Camera region", "Drag a rectangle around the camera first.", parent=d)
            try:
                self.core.camera_set(vid, {"rect": [r[0] / W, r[1] / H, (r[2] - r[0]) / W, (r[3] - r[1]) / H]})
            except ApiError as e:
                return messagebox.showerror("Camera region", str(e), parent=d)
            d.destroy(); self.load_video(vid)

        def none():
            self.core.camera_set(vid, {"off": True}); d.destroy(); self.load_video(vid)
        ttk.Button(row, text="Save", command=save).pack(side="left")
        ttk.Button(row, text="No camera in this video", command=none).pack(side="left", padx=6)
        ttk.Button(row, text="Cancel", command=d.destroy).pack(side="left")
        d.grab_set()

    def _fill_models(self, S) -> None:
        self.tv_tools.delete(*self.tv_tools.get_children())
        for k, v in S["tools"].items():
            self.tv_tools.insert("", "end", text=k, values=("found" if v else "MISSING", v or ""), tags=("ACCEPT" if v else "REJECT",))
        self.tv_tools.tag_configure("ACCEPT", foreground="#15803d"); self.tv_tools.tag_configure("REJECT", foreground="#b91c1c")
        sel = self.tv_models.selection()
        self.tv_models.delete(*self.tv_models.get_children())
        for m in S["models"]:
            size = f"{m['size'] / 1048576:.0f} MiB" if m["installed"] else f"~{m['approx_mb']} MiB"
            self.tv_models.insert("", "end", iid=m["key"], text=m["key"], values=(m["kind"], "installed" if m["installed"] else "-", size, m["license"],
                                                                                   S.get("model_updates", {}).get(m["key"], ""), m["note"] or m["description"]))
        p = S["paths"]
        counts = collections.Counter(v["status"] for v in S["videos"])
        self.l_status.configure(text=f"Folder: {p['root']}\nDatabase: {p['database']}\nVideos: " + (", ".join(f"{n} {k}" for k, n in counts.items()) or "none") +
                                f"\nMemory in use by LocalClip Factory is shown in the status bar below.")
        if sel and self.tv_models.exists(sel[0]): self.tv_models.selection_set(sel[0])

    def download_model(self) -> None:
        sel = self.tv_models.selection()
        if sel:
            try: self.core.download_model(sel[0])
            except ApiError as e: messagebox.showerror("LocalClip Factory", str(e))

    def delete_model(self) -> None:
        sel = self.tv_models.selection()
        if sel and messagebox.askyesno("Delete model", f"Delete {sel[0]}?"):
            try: self.core.delete_model(sel[0]); self.refresh_all()
            except ApiError as e: messagebox.showerror("LocalClip Factory", str(e))

    # ================================================================ steps, removal, folders
    def step_dialog(self) -> None:
        if not self.cur_vid:
            return messagebox.showinfo("LocalClip Factory", "Select a video first.")
        reg = self.S["registry"]; cur = self.S["settings"]
        d = tk.Toplevel(self.root); d.title("Run a single step"); d.transient(self.root); d.resizable(False, False)
        f = ttk.Frame(d, padding=12); f.pack()
        step = tk.StringVar(value="transcribe")
        ttk.Label(f, text=f"Video: {self.cur_vid}", style="Head.TLabel").grid(columnspan=2, sticky="w")
        for i, (val, txt) in enumerate((("prepare", "Prepare: download / copy, probe, extract audio, analysis copy"), ("transcribe", "Transcribe with whisper.cpp"),
                                        ("highlights", "Find clips (language model, needs the transcript)"), ("analyse", "Transcribe, then find clips"))):
            ttk.Radiobutton(f, text=txt, value=val, variable=step).grid(row=1 + i, columnspan=2, sticky="w")
        v = {"w": tk.StringVar(), "l": tk.StringVar(), "lang": tk.StringVar(), "count": tk.StringVar(), "force": tk.BooleanVar(value=False)}
        rows = (("Transcription model", ttk.Combobox(f, textvariable=v["w"], values=[""] + [k for k in reg if reg[k]["kind"] == "whisper"], state="readonly", width=16), f"(blank = {cur['whisper.model']})"),
                ("Language", ttk.Entry(f, textvariable=v["lang"], width=18), f"(blank = {cur['whisper.language']})"),
                ("Clip-finding model", ttk.Combobox(f, textvariable=v["l"], values=[""] + [k for k in reg if reg[k]["kind"] == "llm"], state="readonly", width=16), f"(blank = {cur['llm.model']})"),
                ("Clips to select", ttk.Entry(f, textvariable=v["count"], width=18), f"(blank = {cur['highlights.final_count']})"))
        for i, (lab, w, hint) in enumerate(rows):
            ttk.Label(f, text=lab).grid(row=5 + i, column=0, sticky="w", pady=2); w.grid(row=5 + i, column=1, sticky="w", padx=6)
            ttk.Label(f, text=hint, foreground="#6b7280").grid(row=5 + i, column=2, sticky="w")
        ttk.Checkbutton(f, text="redo even if this step is already done", variable=v["force"]).grid(row=9, columnspan=3, sticky="w", pady=4)

        def go():
            try:
                count = int(v["count"].get()) if v["count"].get().strip() else None
            except ValueError:
                return messagebox.showerror("Run a single step", "Clips to select must be a number.", parent=d)
            d.destroy()
            self._submit(lambda b: self.core.run_step(self.cur_vid, b), {"step": step.get(), "whisper_model": v["w"].get(), "llm_model": v["l"].get(),
                                                                         "language": v["lang"].get().strip(), "count": count, "force": v["force"].get()})
        ttk.Button(f, text="Run", command=go).grid(row=10, column=2, sticky="e", pady=(8, 0))
        d.grab_set()

    def remove_video(self) -> None:
        if not self.cur_vid:
            return messagebox.showinfo("LocalClip Factory", "Select a video first.")
        d = tk.Toplevel(self.root); d.title("Remove video"); d.transient(self.root); d.resizable(False, False)
        f = ttk.Frame(d, padding=12); f.pack()
        ttk.Label(f, text=f"Remove {self.cur_vid} from the list?", style="Head.TLabel").pack(anchor="w")
        ttk.Label(f, text="Your Good/Bad ratings are kept (they are used to improve clip selection).", foreground="#475569").pack(anchor="w")
        dele = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, text="Also delete its downloaded video, working files and produced clips from disk", variable=dele).pack(anchor="w", pady=8)

        def go():
            d.destroy()
            try:
                self.core.remove_video(self.cur_vid, dele.get())
            except ApiError as e:
                return messagebox.showerror("LocalClip Factory", str(e))
            self.cur_vid = None; self.D = None; self.refresh_all()
            for tv in (self.tv_cand, self.tv_clips):
                tv.delete(*tv.get_children())
        row = ttk.Frame(f); row.pack(fill="x")
        ttk.Button(row, text="Cancel", command=d.destroy).pack(side="right"); ttk.Button(row, text="Remove", command=go).pack(side="right", padx=6)
        d.grab_set()

    def open_known(self, key: str) -> None:
        p = self.S["paths"][key]
        if not os.path.exists(p):
            return messagebox.showinfo("LocalClip Factory", f"Not there yet: {p}")
        open_path(p)

    # ================================================================ advanced settings (every config.json key)
    def _build_adv(self) -> None:
        f = self.tab_adv
        top = ttk.Frame(f); top.pack(fill="x", pady=(0, 4))
        ttk.Label(top, text="Filter:").pack(side="left")
        self.v_filter = tk.StringVar(); e = ttk.Entry(top, textvariable=self.v_filter, width=28); e.pack(side="left", padx=4)
        self.v_filter.trace_add("write", lambda *_: self.fill_adv())
        self.v_only_changed = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="only changed from default", variable=self.v_only_changed, command=self.fill_adv).pack(side="left", padx=6)
        ttk.Button(top, text="Save changes", command=self.adv_save).pack(side="right", padx=2)
        ttk.Button(top, text="Discard changes", command=self.adv_discard).pack(side="right", padx=2)
        ttk.Button(top, text="Reset to default", command=self.adv_reset).pack(side="right", padx=2)
        fr = ttk.Frame(f); fr.pack(fill="both", expand=True)
        self.tv_adv = ttk.Treeview(fr, columns=("value", "default"), height=14, selectmode="browse")
        self.tv_adv.heading("#0", text="Setting"); self.tv_adv.heading("value", text="Value"); self.tv_adv.heading("default", text="Default")
        self.tv_adv.column("#0", width=260); self.tv_adv.column("value", width=220); self.tv_adv.column("default", width=160)
        self.tv_adv.tag_configure("changed", foreground="#1d4ed8"); self.tv_adv.tag_configure("pending", foreground="#b45309")
        self.tv_adv.tag_configure("section", foreground="#6b7280")
        sb = ttk.Scrollbar(fr, command=self.tv_adv.yview); self.tv_adv.configure(yscrollcommand=sb.set)
        self.tv_adv.pack(side="left", fill="both", expand=True); sb.pack(side="right", fill="y")
        self.tv_adv.bind("<<TreeviewSelect>>", self.adv_select)
        ed = ttk.LabelFrame(f, text="Selected setting", padding=8); ed.pack(fill="x", pady=(6, 0))
        self.l_adv_key = ttk.Label(ed, text="", style="Head.TLabel"); self.l_adv_key.pack(anchor="w")
        self.l_adv_help = ttk.Label(ed, text="Select a setting above.", wraplength=800, justify="left", foreground="#475569"); self.l_adv_help.pack(anchor="w")
        self.adv_edit_row = ttk.Frame(ed); self.adv_edit_row.pack(anchor="w", pady=4)
        self.l_adv_msg = ttk.Label(ed, text="", foreground="#b91c1c"); self.l_adv_msg.pack(anchor="w")
        self.adv_items: dict = {}; self.adv_pending: dict = {}; self.adv_var = None; self.adv_sel = None

    def fill_adv(self) -> None:
        try:
            items = self.core.settings_all()
        except ApiError:
            return
        self.adv_items = {i["key"]: i for i in items}
        q = self.v_filter.get().strip().lower()
        keep = self.adv_sel
        self.tv_adv.delete(*self.tv_adv.get_children())
        sections: dict = {}
        for it in items:
            val = self.adv_pending.get(it["key"], it["value"]) if it["key"] in self.adv_pending else it["value"]
            changed = (val != it["default"]) if it["key"] not in self.adv_pending else True
            if self.v_only_changed.get() and not (it["changed"] or it["key"] in self.adv_pending):
                continue
            if q and q not in it["key"].lower() and q not in it["help"].lower():
                continue
            if it["section"] not in sections:
                sections[it["section"]] = self.tv_adv.insert("", "end", iid="sec:" + it["section"], text=it["section"], open=True, tags=("section",))
            show = lambda v: "" if v is None else ("on" if v is True else "off" if v is False else str(v))
            tag = ("pending",) if it["key"] in self.adv_pending else ("changed",) if it["changed"] else ()
            self.tv_adv.insert(sections[it["section"]], "end", iid=it["key"], text=it["key"].split(".", 1)[1], values=(show(val), show(it["default"])), tags=tag)
        if keep and self.tv_adv.exists(keep):
            self.tv_adv.selection_set(keep)

    def adv_select(self, _e=None) -> None:
        sel = self.tv_adv.selection()
        if not sel or sel[0].startswith("sec:"):
            return
        key = sel[0]; it = self.adv_items[key]; self.adv_sel = key
        self.l_adv_key.configure(text=key); self.l_adv_msg.configure(text="")
        rng = f"   Allowed: {it['range'][0]} to {it['range'][1]}." if it["range"] else ""
        dflt = f"   Default: {'(empty)' if it['default'] is None else it['default']}."
        self.l_adv_help.configure(text=(it["help"] or "No description.") + rng + dflt)
        for w in self.adv_edit_row.winfo_children():
            w.destroy()
        cur = self.adv_pending.get(key, it["value"])
        if it["kind"] == "bool":
            self.adv_var = tk.BooleanVar(value=bool(cur) if cur is not None else False)
            ttk.Checkbutton(self.adv_edit_row, variable=self.adv_var, text="on").pack(side="left")
        elif it["kind"] == "choice":
            self.adv_var = tk.StringVar(value=str(cur))
            ttk.Combobox(self.adv_edit_row, textvariable=self.adv_var, values=[str(c) for c in it["choices"]], state="readonly", width=24).pack(side="left")
        else:
            self.adv_var = tk.StringVar(value="" if cur is None else str(cur))
            ttk.Entry(self.adv_edit_row, textvariable=self.adv_var, width=44).pack(side="left")
        ttk.Button(self.adv_edit_row, text="Apply", command=self.adv_apply).pack(side="left", padx=8)

    def adv_apply(self) -> None:
        key = self.adv_sel
        if not key:
            return
        it = self.adv_items[key]; raw = self.adv_var.get()
        if it["kind"] == "int":
            try: raw = int(raw) if str(raw).strip() != "" else None
            except ValueError: return self.l_adv_msg.configure(text="must be a whole number")
        elif it["kind"] == "float":
            try: raw = float(raw)
            except ValueError: return self.l_adv_msg.configure(text="must be a number")
        try:
            val = settings_mod.validate_value(key, raw)
        except ValueError as e:
            return self.l_adv_msg.configure(text=str(e))
        if val == it["value"]:
            self.adv_pending.pop(key, None)
        else:
            self.adv_pending[key] = val
        self.l_adv_msg.configure(text="", foreground="#b91c1c"); self.fill_adv()

    def adv_save(self) -> None:
        if not self.adv_pending:
            return self.l_adv_msg.configure(text="No changes to save.", foreground="#475569")
        try:
            self.core.set_config(dict(self.adv_pending))
        except ApiError as e:
            return self.l_adv_msg.configure(text=str(e), foreground="#b91c1c")
        n = len(self.adv_pending); self.adv_pending.clear()
        self.l_adv_msg.configure(text=f"Saved {n} setting(s).", foreground="#15803d")
        self.refresh_all(); self.fill_adv(); self._sync_basic()

    def adv_discard(self) -> None:
        self.adv_pending.clear(); self.fill_adv(); self.l_adv_msg.configure(text="")

    def adv_reset(self) -> None:
        key = self.adv_sel
        if not key:
            return
        try:
            self.core.reset_settings([key])
        except ApiError as e:
            return self.l_adv_msg.configure(text=str(e))
        self.adv_pending.pop(key, None); self.refresh_all(); self.fill_adv(); self.adv_select(); self._sync_basic()

    def _sync_basic(self) -> None:
        if not self.set_vars:
            return
        s = self.core.state()["settings"]
        for k, (var, kind) in self.set_vars.items():
            var.set(bool(s[k]) if kind == "bool" else str(s[k]))

    # ================================================================ jobs
    def _build_jobs(self) -> None:
        f = self.tab_jobs
        row = ttk.Frame(f); row.pack(fill="x", pady=(0, 4))
        ttk.Button(row, text="Cancel selected", command=self.jobs_cancel).pack(side="left", padx=2)
        ttk.Button(row, text="Clear finished", command=lambda: (self.core.runner.clear_finished(), self.fill_jobs())).pack(side="left", padx=2)
        ttk.Label(row, text="  Jobs run one at a time, in this order.", foreground="#475569").pack(side="left")
        self.tv_jobs = ttk.Treeview(f, columns=("status", "title", "progress", "took", "error"), height=12, selectmode="browse")
        for col, w, txt in (("#0", 50, "#"), ("status", 90, "Status"), ("title", 380, "Job"), ("progress", 80, "Progress"), ("took", 80, "Time"), ("error", 380, "Result")):
            self.tv_jobs.heading(col, text=txt); self.tv_jobs.column(col, width=w)
        for tag, col in (("done", "#15803d"), ("failed", "#b91c1c"), ("cancelled", "#6b7280"), ("running", "#1d4ed8"), ("queued", "#b45309")):
            self.tv_jobs.tag_configure(tag, foreground=col)
        self.tv_jobs.pack(fill="both", expand=True)

    def fill_jobs(self) -> None:
        sel = self.tv_jobs.selection()
        self.tv_jobs.delete(*self.tv_jobs.get_children())
        for j in sorted(self.core.runner.jobs.values(), key=lambda j: -j.id):
            took = ""
            if j.started:
                took = f"{int((j.finished or time.time()) - j.started)}s"
            self.tv_jobs.insert("", "end", iid=str(j.id), text=str(j.id), values=(j.status, j.title, f"{int(j.progress * 100)}%" if j.status in ("running", "done") else "",
                                                                                  took, j.error or j.label if j.status != "done" else (j.log[-1] if j.log else "")), tags=(j.status,))
        if sel and self.tv_jobs.exists(sel[0]):
            self.tv_jobs.selection_set(sel[0])

    def jobs_cancel(self) -> None:
        sel = self.tv_jobs.selection()
        if sel:
            self.core.runner.cancel(int(sel[0])); self.fill_jobs()

    def _fill_settings(self, S) -> None:
        f, s, R = self.set_frame, S["settings"], S["registry"]
        spec = [("Transcription model", "whisper.model", "choice", [k for k in R if R[k]["kind"] == "whisper"]),
                ("Language (auto or code)", "whisper.language", "text", None),
                ("Clip-finding / metadata model", "llm.model", "choice", [k for k in R if R[k]["kind"] == "llm"]),
                ("Maximum clips to select", "highlights.final_count", "int", (1, 20)), ("Quality bar (0-100)", "highlights.min_score", "int", (0, 100)),
                ("Minimum payoff score", "highlights.min_payoff", "int", (0, 10)), ("Minimum hook score", "highlights.min_hook", "int", (0, 10)),
                ("Minimum standalone score", "highlights.min_standalone", "int", (0, 10)), ("Clip length min (s)", "highlights.min_s", "int", (5, 120)),
                ("Clip length max (s)", "highlights.max_s", "int", (10, 180)), ("Evaluations per video", "highlights.max_evaluations", "int", (1, 100)),
                ("Layout", "render.layout", "choice", ["auto", "blur_fit", "center_crop", "cam_top"]),
                ("Use the camera region when known", "render.camera", "choice", ["auto", "off"]),
                ("Game below the camera", "render.cam_game", "choice", ["fit", "fill"]), ("Resolution", "render.resolution", "choice", [1080, 720]),
                ("Caption style", "captions.preset", "choice", ["classic", "bold", "boxed", "karaoke"]),
                ("Quality-control review", "qc.enabled", "bool", None), ("Add #Shorts to descriptions", "metadata.add_shorts_tag", "bool", None)]
        for i, (label, key, kind, opt) in enumerate(spec):
            ttk.Label(f, text=label).grid(row=i, column=0, sticky="w", pady=2, padx=(0, 12))
            if kind == "bool": var = tk.BooleanVar(value=s[key]); w = ttk.Checkbutton(f, variable=var)
            elif kind == "int": var = tk.StringVar(value=str(s[key])); w = ttk.Spinbox(f, from_=opt[0], to=opt[1], textvariable=var, width=8)
            elif kind == "choice": var = tk.StringVar(value=str(s[key])); w = ttk.Combobox(f, textvariable=var, values=[str(o) for o in opt], state="readonly", width=18)
            else: var = tk.StringVar(value=str(s[key])); w = ttk.Entry(f, textvariable=var, width=10)
            w.grid(row=i, column=1, sticky="w"); self.set_vars[key] = (var, kind)
        ttk.Button(f, text="Save", command=self.save_settings).grid(row=len(spec), column=1, sticky="w", pady=10)
        self.l_setmsg = ttk.Label(f, text=""); self.l_setmsg.grid(row=len(spec) + 1, column=0, columnspan=2, sticky="w")
        ttk.Label(f, text=f"Folder: {self.paths.root}\nMore options are in config.json.", foreground="#6b7280").grid(row=len(spec) + 2, column=0, columnspan=2, sticky="w")

    def save_settings(self) -> None:
        body = {}
        for k, (var, kind) in self.set_vars.items():
            v = var.get()
            if kind == "int" or k == "render.resolution":
                try: v = int(v)
                except ValueError: return self.l_setmsg.configure(text=f"{k}: enter a number", foreground="#b91c1c")
            body[k] = v
        try:
            self.core.set_config(body)
            self.l_setmsg.configure(text="Saved.", foreground="#15803d")
        except ApiError as e:
            self.l_setmsg.configure(text=str(e), foreground="#b91c1c")

    def on_close(self) -> None:
        if self.core.runner.busy() and not messagebox.askyesno("Quit", "A job is still running. Cancel it and quit?"):
            return
        self.shutdown()

    def shutdown(self) -> None:
        self._stop = True; self._stop_evt.set()
        for aid in self._after.values():
            try: self.root.after_cancel(aid)
            except tk.TclError: pass
        self.core.runner.shutdown()
        live.unsubscribe(self.q)
        self._sampler.join(2)
        self.root.destroy()


def run(paths) -> int:
    ui = UI(paths)
    ui.root.mainloop()
    return 0
