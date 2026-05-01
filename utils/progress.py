"""
utils/progress.py — Simple, reliable progress display.

Works on Windows PowerShell, cmd, Linux, macOS — no ANSI cursor movement.

Design:
  - Completed images print a permanent line (with \\n)
  - Current image status overwrites a single line (with \\r)
  - Spinner animates on the current-image line
  - No cursor-up/down, no multi-line ANSI tricks

Output example:
  ✓  group_photo.jpg          done  2.1s  group 1x
  ✓  portrait.jpeg            done  1.3s  portrait 1x
  ⠙  video_frame.png          restoring  group 2x...

Since GPU processes one image at a time anyway, one active status line
is exactly right — there's only ever one image actually running.
"""
from __future__ import annotations

import logging
import sys
import threading
import time
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)

_SPIN   = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
_TICK   = "✓"
_CROSS  = "✗"
_WIDTH  = 88   # pad status line to this width to erase previous longer line

# Capture real stdout NOW at import time.
# contextlib.redirect_stdout() patches sys.stdout globally — if we wrote to
# sys.stdout in the spinner thread, all spinner output would be silently
# swallowed while inference runs inside suppress_stdout(). Writing to
# _STDOUT bypasses that patch and always reaches the real terminal.
_STDOUT = sys.stdout


def _write_status(msg: str) -> None:
    """Overwrite current line without advancing to next line."""
    _STDOUT.write("\r" + msg.ljust(_WIDTH))
    _STDOUT.flush()


def _write_done(msg: str) -> None:
    """Print a permanent line."""
    _STDOUT.write("\r" + msg.ljust(_WIDTH) + "\n")
    _STDOUT.flush()


class ProgressDisplay:
    """
    Thread-safe progress display using single-line \\r overwrite.
    One active status line; completed images become permanent lines above it.
    """

    def __init__(self, image_paths: list[str]):
        self._total      = len(image_paths)
        self._done_count = 0
        self._lock       = threading.Lock()
        self._stop       = threading.Event()
        self._thread: Optional[threading.Thread] = None

        # Current active image state
        self._current_name   = ""
        self._current_status = ""
        self._current_detail = ""
        self._frame          = 0

    def start(self) -> None:
        print()   # blank line before progress block
        self._thread = threading.Thread(
            target=self._spin_loop, daemon=True, name="Spinner"
        )
        self._thread.start()

    def update(self, image_path: str, status: str, detail: str = "") -> None:
        """Update the current-image status line."""
        name = Path(image_path).name
        with self._lock:
            self._current_name   = name
            self._current_status = status
            self._current_detail = detail

    def finish(self, image_path: str, elapsed: float, detail: str = "") -> None:
        """Print a permanent ✓ line and clear the status line."""
        name = Path(image_path).name
        with self._lock:
            self._done_count += 1
            n = self._done_count
            t = self._total
            _write_done(
                f"  {_TICK}  [{n}/{t}]  {name:<46}  "
                f"done  {elapsed:.1f}s  {detail}"
            )
            # Clear the rotating status line after printing the done line
            self._current_name   = ""
            self._current_status = ""
            self._current_detail = ""

    def error(self, image_path: str, reason: str) -> None:
        """Print a permanent ✗ line."""
        name = Path(image_path).name
        with self._lock:
            self._done_count += 1
            n = self._done_count
            t = self._total
            _write_done(f"  {_CROSS}  [{n}/{t}]  {name:<46}  FAILED: {reason}")
            self._current_name   = ""
            self._current_status = ""
            self._current_detail = ""

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        # Clear the status line
        sys.stdout.write("\r" + " " * _WIDTH + "\r")
        sys.stdout.flush()

    def _spin_loop(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                name   = self._current_name
                status = self._current_status
                detail = self._current_detail
                frame  = _SPIN[self._frame % len(_SPIN)]
                self._frame += 1

            if name:
                detail_str = f"  {detail}" if detail else ""
                _write_status(f"  {frame}  {name:<46}  {status}{detail_str}")

            time.sleep(0.1)


# ── Header / summary ──────────────────────────────────────────────────────────

def print_header(n_images: int, device: str, fp16: bool, upscale: str) -> None:
    print(f"\n  Image Restorer  |  {n_images} image(s)  |  "
          f"{device}  |  fp16={fp16}  |  upscale={upscale}")
    print(f"  {'─' * 68}")


def print_summary(results: list, elapsed: float) -> None:
    ok  = sum(1 for r in results if r.success)
    err = len(results) - ok
    avg = elapsed / max(len(results), 1)
    print(f"\n  {'─' * 68}")
    err_str = f"  {err} failed" if err else ""
    print(f"  {ok} done{err_str}  |  "
          f"total {elapsed:.1f}s  |  avg {avg:.1f}s/image\n")
