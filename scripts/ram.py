"""Run a script under a hard memory limit: ram.py <GB> <script> [arguments].

Refuses to start if the script would leave less than RESERVE (16) GB of the machine free, or needs more than 8 GB without BIG=1.
While it runs, a thread checks four times per second and kills the process if MLX holds more than the limit, if less than
FLOOR (30%) of the memory is free, or if swap grew by 256 MB."""

import os
import runpy
import subprocess
import sys
import threading
import time

import mlx.core as mx

sysctl = lambda name: subprocess.run(["sysctl", "-n", name], capture_output=True, text=True).stdout
free = lambda: int(sysctl("kern.memorystatus_level")) / 100
swap = lambda: float(sysctl("vm.swapusage").split("used = ")[1].split("M")[0])
limit, script = float(sys.argv[1]), sys.argv[2]
reserve, floor = float(os.environ.get("RESERVE", 16)), float(os.environ.get("FLOOR", 0.3))  # lower only for a run the user asked for
total, swap0 = int(sysctl("hw.memsize")) / 1e9, swap()
if limit > 8 and os.environ.get("BIG") != "1":
    sys.exit(f"ram.py: {limit:.0f} GB is a big job; it needs BIG=1 and the user's yes")
if free() * total - limit < reserve:
    sys.exit(f"ram.py: only {free() * total:.0f} GB free, the job may take {limit:.0f} GB; not started")
mx.set_cache_limit(int(0.5e9))


def watch():
    while True:
        held = (mx.get_active_memory() + mx.get_cache_memory()) / 1e9
        why = (held > limit and f"MLX holds {held:.1f} GB, limit {limit:.1f}") or (free() < floor and f"{free():.0%} of memory free") or (swap() > swap0 + 256 and "swap grew")
        if why:
            print(f"ram.py: killed, {why}", file=sys.stderr, flush=True)
            os._exit(9)
        time.sleep(0.25)


threading.Thread(target=watch, daemon=True).start()
sys.argv = sys.argv[2:]
sys.path[0] = os.path.dirname(os.path.abspath(script))
runpy.run_path(script, run_name="__main__")
