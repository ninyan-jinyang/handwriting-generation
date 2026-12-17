import logging
import sys
import time

from .paths import resolve


def setup(name, log_dir="logs"):
    log = logging.getLogger("hw")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    d = resolve(log_dir)
    d.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (logging.StreamHandler(sys.stdout),
              logging.FileHandler(d / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}.log", encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)
    return log
