"""All application data lives under one root directory so the folder is relocatable."""
import os
import sys
from pathlib import Path

SUBDIRS = ("models", "tools", "downloads", "processing", "exports", "logs", "database", "cache")


def app_root() -> Path:
    env = os.environ.get("LCF_HOME")
    if env:
        return Path(env).resolve()
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


class Paths:
    def __init__(self, root: Path | None = None):
        self.root = Path(root).resolve() if root else app_root()
        for name in SUBDIRS:
            setattr(self, name, self.root / name)

    def ensure(self) -> "Paths":
        for name in SUBDIRS:
            getattr(self, name).mkdir(parents=True, exist_ok=True)
        return self

    @property
    def config_file(self) -> Path: return self.root / "config.json"
    @property
    def db_file(self) -> Path: return self.database / "lcf.sqlite3"

    def video_download_dir(self, vid: str) -> Path: return self.downloads / vid
    def video_work_dir(self, vid: str) -> Path: return self.processing / vid

    def rel(self, p: Path) -> str:
        """Path relative to root with forward slashes - what the DB stores."""
        return Path(p).resolve().relative_to(self.root).as_posix()

    def abs(self, rel: str) -> Path:
        return self.root / rel
