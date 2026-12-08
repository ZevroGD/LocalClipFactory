import argparse
import json
import sys
import time

from . import __version__, config, log as logsetup, tools
from .db import DB
from .errors import LCFError
from .paths import Paths
from .pipeline import Pipeline


def _bar(label: str, frac: float) -> None:
    w = 28
    n = int(w * frac)
    print(f"\r  {label:<9}[{'#' * n}{'.' * (w - n)}] {frac * 100:5.1f}%", end="", flush=True)
    if frac >= 1:
        print()


def cmd_process(a, ctx) -> int:
    paths, cfg, db = ctx
    t0 = time.time()
    vid = Pipeline(paths, cfg, db, _bar).process(a.target, force=a.force)
    arts = db.artifacts(vid)
    print(f"\nDone in {time.time() - t0:.0f}s  id={vid}")
    for k, v in arts.items():
        print(f"  {k:<9}{v}")
    return 0


def cmd_videos(a, ctx) -> int:
    _, _, db = ctx
    rows = db.list_videos()
    if not rows:
        print("No videos yet.")
    for r in rows:
        dur = f"{(r['duration'] or 0) / 60:5.1f}m"
        print(f"{r['id']:<18}{r['status']:<11}{dur}  {r['title'] or ''}" + (f"   [{r['error']}]" if r["error"] else ""))
    return 0


def cmd_status(a, ctx) -> int:
    paths, cfg, db = ctx
    print(f"LocalClipFactory {__version__}\n  root: {paths.root}\n  db:   {paths.db_file}")
    for k, v in tools.status(paths, cfg).items():
        print(f"  {k:<8}{v or 'MISSING'}")
    counts = {}
    for r in db.list_videos():
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print("  videos:", counts or "none")
    return 0


def cmd_config(a, ctx) -> int:
    print(json.dumps(ctx[1], indent=2))
    return 0


def cmd_tools(a, ctx) -> int:
    paths, cfg, _ = ctx
    if a.action == "install-opencv":
        from . import camera
        camera.install_opencv(paths)
    if a.action == "install":
        tools.install(paths)
        tools.install_whisper(paths, cfg)
        tools.install_llama(paths, cfg)
    return cmd_status(a, ctx)


def _resolve_video(a_target, paths, cfg, db, progress):
    """Accept an existing video id, otherwise process the URL/file first."""
    if db.get_video(a_target):
        return a_target
    return Pipeline(paths, cfg, db, progress).process(a_target)


def cmd_transcribe(a, ctx) -> int:
    paths, cfg, db = ctx
    vid = _resolve_video(a.target, paths, cfg, db, _bar)
    t0 = time.time()
    res = Pipeline(paths, cfg, db, _bar).transcribe(vid, a.model, a.language, a.force)
    segs = res["segments"]
    words = sum(len(s.get("words", [])) for s in segs)
    print(f"\nTranscribed in {time.time() - t0:.0f}s: {len(segs)} segments, {words} timed words, "
          f"language={res.get('language_detected')}, model={res['model']}")
    for s in segs[:5]:
        print(f"  [{s['start']:7.2f}-{s['end']:7.2f}] {s['text']}")
    if len(segs) > 5:
        print(f"  ... see processing/{vid}/transcript.txt|srt|json")
    return 0


def cmd_highlights(a, ctx) -> int:
    paths, cfg, db = ctx
    vid = _resolve_video(a.target, paths, cfg, db, _bar)
    pl = Pipeline(paths, cfg, db, _bar)
    if "transcript" not in db.artifacts(vid):
        pl.transcribe(vid)
    t0 = time.time()
    res = pl.highlights(vid, a.model, a.count, a.force, confirm=_confirm)
    cands = res["candidates"]
    sp = res["speech"]
    print(f"\nAnalysed in {time.time() - t0:.0f}s with {res['model']}: {sp['speech_units']} speech lines "
          f"({sp['speech_seconds']:.0f}s), {len(res['moments'])} moments found, {len(cands)} candidate clips, "
          f"{res['evaluated']} evaluated.")
    sel = [c for c in cands if c["status"] in ("selected", "reserve")]
    if not res["selected"]:
        print("\n  No clip cleared the quality bar. That is a valid result: better none than weak clips.")
        print("  Closest misses are listed below; produce one anyway with `produce <id> --clip <clip id>`.")
    shown = [c for c in cands if c["status"] in ("selected", "reserve", "borderline")]
    for c in shown:
        tag = f"#{c['rank']} {c['status']}" if c.get("rank") else c["status"]
        print(f"\n  {tag:<14} {c['id']}  {c['start']:8.1f}-{c['end']:<8.1f} {c['duration']:4.0f}s  "
              f"score {c['final_score']:5.1f}  [{c['moment']['kind']}]")
        print(f"      what: {c['title']}")
        print(f"      payoff: {c['reason']}")
        for p_ in c["penalties"]:
            print(f"      -{p_['points']}: {p_['why']}")
        if c["status"] == "borderline":
            print(f"      below the bar: {c['reject_reason']}")
    rej = [c for c in cands if c["status"] in ("rejected", "dropped")]
    if rej:
        from collections import Counter
        why = Counter((c["reject_reason"] or "?").split(";")[0][:60] for c in rej)
        print(f"\n  {len(rej)} candidates rejected, most common reasons:")
        for k_, n_ in why.most_common(5):
            print(f"      {n_:3d} x {k_}")
    bad = [w for w in res["windows"] if "error" in w]
    if bad:
        print(f"\n  note: {len(bad)} of {len(res['windows'])} transcript windows produced no usable output (see logs).")
    print(f"\nSaved: processing/{vid}/candidates.json")
    return 0


def cmd_camera(a, ctx) -> int:
    from . import camera
    paths, cfg, db = ctx
    if not db.get_video(a.video):
        raise LCFError(f"Unknown video id '{a.video}'. See `videos`.")
    pl = Pipeline(paths, cfg, db, _bar)
    if a.off:
        cam = camera.set_none(paths, a.video)
    elif a.rect:
        try:
            cam = camera.set_manual(paths, a.video, [float(v) for v in a.rect.split(",")])
        except ValueError:
            raise LCFError("--rect needs four numbers: x,y,width,height as fractions of the frame, e.g. 0.73,0.02,0.25,0.34")
    elif a.detect or camera.load(paths, a.video) is None:
        cam = pl.camera(a.video, force=a.detect)
    else:
        cam = camera.load(paths, a.video)
    print("\n" + camera.describe(cam))
    if cam.get("found") and cam.get("mode") == "overlay":
        print(f"  rectangle (x, y, w, h): {cam['rect']}  -> `produce` will put it on top (layout auto / cam_top)")
    return 0


def cmd_produce(a, ctx) -> int:
    paths, cfg, db = ctx
    vid = _resolve_video(a.target, paths, cfg, db, _bar)
    t0 = time.time()
    res = Pipeline(paths, cfg, db, _bar).produce(vid, a.clip, a.count, a.layout, a.preset, a.res, a.no_qc, a.force,
                                                 confirm=_confirm)
    print(f"\nProduced {len(res)} clip(s) in {time.time() - t0:.0f}s")
    _print_clips(res)
    return 0


def _print_clips(res) -> None:
    for r in res:
        print(f"\n  {r['id']}  {r['decision'] or 'QC skipped':<13} {r['title']}")
        print(f"      {r['path']}")
        qc = r.get("qc") or {}
        for why in qc.get("reasons", []):
            print(f"      - {why}")
        for f in r["meta"].get("flags", []):
            print(f"      ! {f}")
    print("\nDecisions are suggestions: review every clip before publishing.")


def cmd_clips(a, ctx) -> int:
    import json as _json
    paths, cfg, db = ctx
    if not db.get_video(a.target):
        raise LCFError(f"Unknown video id '{a.target}'. See `videos`.")
    rows = db.list_clips(a.target)
    if not rows:
        print("No produced clips yet. Run `produce`.")
    res = []
    for r in rows:
        d = _json.loads(r["data"])
        res.append({"id": r["cand_id"], "decision": r["decision"], "title": r["title"], "path": r["path"],
                    "qc": d.get("qc"), "meta": d.get("metadata") or {"flags": []}})
    _print_clips(res) if res else None
    return 0


def cmd_gui(a, ctx) -> int:
    import os, subprocess, threading, webbrowser
    paths, cfg, db = ctx
    db.close()                                    # crash recovery already ran when `db` was opened
    if not a.web:
        try:
            import tkinter  # noqa: F401
        except ImportError:
            print("The desktop window needs Tkinter, which this Python does not include. Starting the browser version instead.")
        else:
            from .ui.app import run
            return run(paths)
    from .gui.server import make_server
    srv, app = make_server(paths, a.port)
    url = f"http://127.0.0.1:{srv.server_address[1]}/?t={app.token}"
    print(f"LocalClip Factory GUI: {url}\n(keep this window open; press Ctrl+C or use Quit in the app to stop)")
    if not a.no_open:
        def opener():
            edge = [os.path.join(os.environ.get(v, ""), r"Microsoft\Edge\Application\msedge.exe")
                    for v in ("ProgramFiles(x86)", "ProgramFiles")]
            for exe in edge:
                if os.name == "nt" and os.path.exists(exe):
                    subprocess.Popen([exe, f"--app={url}"]); return
            webbrowser.open(url)
        threading.Timer(0.5, opener).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.runner.shutdown(); srv.server_close()
    return 0


def _confirm(spec, size) -> bool:
    if not sys.stdin.isatty():
        return True
    return input("  Download now? [Y/n] ").strip().lower() in ("", "y", "yes")


def cmd_models(a, ctx) -> int:
    from .models import ModelManager, get_spec
    paths, cfg, _ = ctx
    mm = ModelManager(paths, cfg)
    if a.action == "download":
        mm.ensure(a.key or cfg["whisper"]["model"], progress=lambda f: _bar("download", f), confirm=_confirm)
        print("Installed.")
    elif a.action == "delete":
        get_spec(a.key or "")
        print("Deleted." if mm.delete(a.key) else "Not installed.")
    upd = mm.check_updates() if a.action == "check" else {}
    print(f"{'model':<14}{'kind':<9}{'state':<12}{'size':>10}  licence  {'updates' if upd else ''}")
    for r in mm.table():
        size = f"{r['size'] / 1048576:.0f} MiB" if r["size"] else f"~{r['approx_mb']} MiB"
        state = "installed" if r["installed"] else "-"
        default = cfg["whisper"]["model"] if r["kind"] == "whisper" else cfg["llm"]["model"]
        mark = (" (default)" if r["key"] == default else "") + (f"  ! {r['note']}" if r["note"] else "")
        print(f"{r['key']:<14}{r['kind']:<9}{state:<12}{size:>10}  {r['license']:<8} {upd.get(r['key'], '')}{mark}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="LocalClipFactory", description="Local AI Shorts generator")
    p.add_argument("--debug", action="store_true", help="verbose console output and detailed log file")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("process", help="download (or ingest) a video and prepare audio + analysis proxy")
    s.add_argument("target", help="video URL or local file path")
    s.add_argument("--force", action="store_true", help="redo all stages")
    s.set_defaults(fn=cmd_process)
    tr = sub.add_parser("transcribe", help="transcribe a video (id, URL or file) with whisper.cpp")
    tr.add_argument("target", help="video id from `videos`, a URL, or a local file")
    tr.add_argument("--model", help="model key (see `models`); default from config.json")
    tr.add_argument("--language", help="'auto' or ISO code, e.g. en, it")
    tr.add_argument("--force", action="store_true")
    tr.set_defaults(fn=cmd_transcribe)
    h = sub.add_parser("highlights", help="find ranked standalone clip candidates from the transcript (local LLM)")
    h.add_argument("target", help="video id, URL or local file (transcribes first if needed)")
    h.add_argument("--model", help="LLM key (see `models`); default from config.json")
    h.add_argument("--count", type=int, help="how many clips to mark as selected")
    h.add_argument("--force", action="store_true")
    h.set_defaults(fn=cmd_highlights)
    pr = sub.add_parser("produce", help="render selected candidates as vertical captioned MP4s + metadata + QC")
    pr.add_argument("target", help="video id (after `highlights`)")
    pr.add_argument("--clip", action="append", help="candidate id to produce (repeatable); default: selected clips")
    pr.add_argument("--count", type=int, help="only the first N selected clips")
    pr.add_argument("--layout", choices=["auto", "blur_fit", "center_crop", "cam_top"])
    pr.add_argument("--preset", choices=["classic", "bold", "boxed", "karaoke"], help="caption style")
    pr.add_argument("--res", type=int, choices=[720, 1080], help="720 = 720x1280 (faster), 1080 = 1080x1920")
    pr.add_argument("--no-qc", action="store_true")
    pr.add_argument("--force", action="store_true")
    pr.set_defaults(fn=cmd_produce)
    cm = sub.add_parser("camera", help="find (or set by hand) the streamer's webcam region, shown on top of the short")
    cm.add_argument("video", help="video id")
    cm.add_argument("--detect", action="store_true", help="run detection again (OpenCV needed)")
    cm.add_argument("--rect", help="set the camera region by hand: x,y,width,height as fractions of the frame")
    cm.add_argument("--off", action="store_true", help="this video has no camera / do not use one")
    cm.set_defaults(fn=cmd_camera)
    g = sub.add_parser("gui", help="open the graphical interface (desktop window; --web for the browser version)")
    g.add_argument("--web", action="store_true", help="use the local browser version instead of the desktop window")
    g.add_argument("--port", type=int, default=8765)
    g.add_argument("--no-open", action="store_true", help="do not open a window automatically")
    g.set_defaults(fn=cmd_gui)
    cl = sub.add_parser("clips", help="list produced clips with QC decisions")
    cl.add_argument("target", help="video id")
    cl.set_defaults(fn=cmd_clips)
    m = sub.add_parser("models", help="list / download / delete / check models")
    m.add_argument("action", nargs="?", choices=["list", "download", "delete", "check"], default="list")
    m.add_argument("key", nargs="?", help="model key for download/delete")
    m.set_defaults(fn=cmd_models)
    sub.add_parser("videos", help="list known videos").set_defaults(fn=cmd_videos)
    sub.add_parser("status", help="show paths, tools and counts").set_defaults(fn=cmd_status)
    sub.add_parser("config", help="show effective configuration").set_defaults(fn=cmd_config)
    t = sub.add_parser("tools", help="check or install ffmpeg / yt-dlp into tools/")
    t.add_argument("action", nargs="?", choices=["check", "install", "install-opencv"], default="check")
    t.set_defaults(fn=cmd_tools)
    return p


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        argv = ["gui"]            # double-clicking launch.bat opens the graphical interface
    a = build_parser().parse_args(argv)
    paths = Paths().ensure()
    try:
        cfg = config.load(paths)
        logsetup.setup(paths, cfg["logging"]["level"], a.debug)
        db = DB(paths.db_file)
        try:
            return a.fn(a, (paths, cfg, db))
        finally:
            db.close()
    except KeyboardInterrupt:
        print("\nInterrupted. Progress is saved; re-run the same command to resume.")
        return 130
    except LCFError as e:
        print(f"\nError: {e}", file=sys.stderr)
        return 1
