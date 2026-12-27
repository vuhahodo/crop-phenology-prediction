"""src/ext_w3_launcher.py — Detached 2-worker launcher for Job W3.

Spawns 2 worker processes:
  Worker 1: seeds [42, 123, 2024, 7, 314] (4 threads) -> ops/W3_worker1.log
  Worker 2: seeds [0, 1, 999, 555, 77] (4 threads)   -> ops/W3_worker2.log
Waits for both to complete and logs progress to ops/W3_launcher.log.
"""

import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
OPS_DIR = ROOT_DIR / "ops"
OPS_DIR.mkdir(parents=True, exist_ok=True)

PYTHON_EXE = sys.executable

def main():
    log_path = OPS_DIR / "W3_launcher.log"
    with open(log_path, "w", encoding="utf-8") as f_log:
        f_log.write(f"Launcher started at {time.ctime()}\n")
        f_log.flush()

        w1_seeds = ["42", "123", "2024", "7", "314"]
        w2_seeds = ["0", "1", "999", "555", "77"]

        w1_out = open(OPS_DIR / "W3_worker1.log", "w", encoding="utf-8")
        w2_out = open(OPS_DIR / "W3_worker2.log", "w", encoding="utf-8")

        f_log.write(f"Starting Worker 1 with seeds {w1_seeds}\n")
        f_log.write(f"Starting Worker 2 with seeds {w2_seeds}\n")
        f_log.flush()

        cmd1 = [PYTHON_EXE, "-u", "src/ext_w3_causal_cnn.py", "--seeds"] + w1_seeds + ["--threads", "4"]
        cmd2 = [PYTHON_EXE, "-u", "src/ext_w3_causal_cnn.py", "--seeds"] + w2_seeds + ["--threads", "4"]

        p1 = subprocess.Popen(cmd1, stdout=w1_out, stderr=subprocess.STDOUT, cwd=str(ROOT_DIR))
        p2 = subprocess.Popen(cmd2, stdout=w2_out, stderr=subprocess.STDOUT, cwd=str(ROOT_DIR))

        f_log.write(f"Worker 1 PID: {p1.pid}, Worker 2 PID: {p2.pid}\n")
        f_log.flush()

        p1.wait()
        p2.wait()

        w1_out.close()
        w2_out.close()

        f_log.write(f"Worker 1 exit code: {p1.returncode}\n")
        f_log.write(f"Worker 2 exit code: {p2.returncode}\n")
        f_log.write(f"Launcher completed at {time.ctime()}\n")
        f_log.flush()

if __name__ == "__main__":
    main()
