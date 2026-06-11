"""Runs train.py in a subprocess and relaunches it on crash.

train.py saves model.pt every iteration and resumes from it, so a relaunch
continues seamlessly. Good for leaving a long run unattended.

    python train_loop.py
"""
from __future__ import annotations

import datetime
import os
import signal
import subprocess
import sys
import time

MAX_CONSECUTIVE_CRASHES = 20
CRASH_WINDOW_SECONDS    = 600
COOLDOWN_SECONDS        = 15
LOG_PATH                = "training.log"


def now() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def run_once() -> int:
    print(f"\n[{now()}] launching training subprocess...", flush=True)
    cmd = [sys.executable, "-u", "train.py"]
    env = os.environ.copy()
    # Force the child to emit UTF-8 (its stdout is a pipe, so on Windows it
    # would otherwise use cp1252 and the em-dash in train.py's output becomes
    # byte 0x97, which is invalid UTF-8 on our side).
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    with open(LOG_PATH, "a", encoding="utf-8") as logf:
        logf.write(f"\n\n========== [{now()}] launching ==========\n")
        logf.flush()
        # errors="replace": never crash the whole run on a stray byte.
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, env=env,
                                bufsize=1, text=True, encoding="utf-8",
                                errors="replace")
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line); sys.stdout.flush()
                logf.write(line); logf.flush()
        except KeyboardInterrupt:
            print(f"\n[{now()}] KeyboardInterrupt — stopping subprocess", flush=True)
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise
        return proc.wait()


def main():
    # Never let a console-encoding hiccup crash an unattended run.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    crash_times: list[float] = []
    while True:
        try:
            rc = run_once()
        except KeyboardInterrupt:
            print(f"\n[{now()}] aborted by user", flush=True)
            return
        if rc == 0:
            print(f"\n[{now()}] training finished cleanly.", flush=True)
            return
        crash_times.append(time.time())
        cutoff = time.time() - CRASH_WINDOW_SECONDS
        crash_times = [t for t in crash_times if t >= cutoff]
        print(f"\n[{now()}] subprocess exited with code {rc} "
              f"({len(crash_times)} crashes in last {CRASH_WINDOW_SECONDS}s)",
              flush=True)
        if len(crash_times) >= MAX_CONSECUTIVE_CRASHES:
            print(f"[{now()}] too many crashes — giving up.", flush=True)
            sys.exit(1)
        print(f"[{now()}] relaunching in {COOLDOWN_SECONDS}s...", flush=True)
        time.sleep(COOLDOWN_SECONDS)


if __name__ == "__main__":
    main()
