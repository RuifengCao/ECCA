"""progress.py — dependency-free progress display with ETA.

TTY: one carriage-return-rewritten line per update. Non-TTY (nohup / piped
logs): a full line every ``line_every`` cases and on finish, so log files
stay readable without control characters.
"""
from __future__ import annotations

import sys
import time


def _fmt_secs(s: float) -> str:
    s = int(max(0, s))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{sec:02d}" if h else f"{m:d}:{sec:02d}"


class Progress:
    def __init__(self, total: int, label: str = "", line_every: int = 10,
                 stream=None) -> None:
        self.total = max(1, int(total))
        self.label = label
        self.line_every = max(1, int(line_every))
        self.stream = stream if stream is not None else sys.stdout
        self.t0 = time.time()
        self._tty = bool(getattr(self.stream, "isatty", lambda: False)())

    def update(self, done: int, extra: str = "") -> None:
        done = min(done, self.total)
        elapsed = time.time() - self.t0
        rate = done / elapsed if elapsed > 0 and done > 0 else 0.0
        eta = (self.total - done) / rate if rate > 0 else float("inf")
        pct = 100.0 * done / self.total
        line = (f"{self.label} {done}/{self.total} ({pct:5.1f}%) "
                f"elapsed {_fmt_secs(elapsed)} eta "
                f"{_fmt_secs(eta) if eta != float('inf') else '--:--'}")
        if extra:
            line += f" | {extra}"
        if self._tty:
            self.stream.write("\r" + line.ljust(96))
            self.stream.flush()
        elif done % self.line_every == 0 or done == self.total:
            self.stream.write(line + "\n")
            self.stream.flush()

    def finish(self, extra: str = "") -> None:
        self.update(self.total, extra)
        if self._tty:
            self.stream.write("\n")
            self.stream.flush()
