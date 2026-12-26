"""Run a module and print its memory as it goes; past a limit, dump the Python stacks and stop it, so a runner that
would have died of memory leaves a log instead (the NFL build, 2026-12-21 to 26).

    python -m pipeline.memwatch 13.5 board.build --dry-run
"""
import os
import signal
import subprocess
import sys
import time


def rss(pid: int) -> float:
    with open(f"/proc/{pid}/status") as f:
        return next((int(x.split()[1]) / 1e6 for x in f if x.startswith("VmRSS")), 0.0)


def main() -> None:
    limit, args = float(sys.argv[1]), sys.argv[2:]
    p = subprocess.Popen([sys.executable, "-u", "-X", "faulthandler", "-m", *args], env={**os.environ, "PYTHONUNBUFFERED": "1"})
    t0, peak, said = time.time(), 0.0, 0.0
    while p.poll() is None:
        try:
            m = rss(p.pid)
        except (OSError, StopIteration):
            break
        peak = max(peak, m)
        if abs(m - said) >= 1.0:
            said = m
            print(f"[memory {m:.1f} GB at {time.time() - t0:.0f}s]", flush=True)
        if m > limit:
            print(f"[memory {m:.1f} GB: over {limit} GB, stopping]", flush=True)
            p.send_signal(signal.SIGABRT)       # faulthandler prints every thread's stack
            break
        time.sleep(0.2)
    code = p.wait()
    print(f"[memory peak {peak:.1f} GB, {time.time() - t0:.0f}s]", flush=True)
    sys.exit(code if code >= 0 else 1)


if __name__ == "__main__":
    main()
