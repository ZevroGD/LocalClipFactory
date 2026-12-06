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
    if a.action == "install":
        tools.install(paths)
    return cmd_status(a, ctx)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="LocalClipFactory", description="Local AI Shorts generator")
    p.add_argument("--debug", action="store_true", help="verbose console output and detailed log file")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("process", help="download (or ingest) a video and prepare audio + analysis proxy")
    s.add_argument("target", help="video URL or local file path")
    s.add_argument("--force", action="store_true", help="redo all stages")
    s.set_defaults(fn=cmd_process)
    sub.add_parser("videos", help="list known videos").set_defaults(fn=cmd_videos)
    sub.add_parser("status", help="show paths, tools and counts").set_defaults(fn=cmd_status)
    sub.add_parser("config", help="show effective configuration").set_defaults(fn=cmd_config)
    t = sub.add_parser("tools", help="check or install ffmpeg / yt-dlp into tools/")
    t.add_argument("action", nargs="?", choices=["check", "install"], default="check")
    t.set_defaults(fn=cmd_tools)
    return p


def main(argv=None) -> int:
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
