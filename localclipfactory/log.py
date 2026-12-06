import logging
import logging.handlers


def setup(paths, level: str = "INFO", debug: bool = False) -> logging.Logger:
    log = logging.getLogger("lcf")
    log.handlers.clear()
    log.setLevel(logging.DEBUG)
    fh = logging.handlers.RotatingFileHandler(
        paths.logs / "lcf.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    fh.setLevel(logging.DEBUG if debug else getattr(logging, level.upper(), logging.INFO))
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    ch = logging.StreamHandler()
    ch.setLevel(logging.DEBUG if debug else logging.WARNING)
    ch.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    log.addHandler(fh)
    log.addHandler(ch)
    return log
