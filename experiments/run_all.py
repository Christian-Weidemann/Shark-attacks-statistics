"""Run every experiment in order. Add --quick to shorten the bootstrap."""

import subprocess
import sys
import time
from pathlib import Path

for script in sorted(Path(__file__).parent.glob("0*.py")):
    print(f"\n===== {script.name} =====", flush=True)
    start = time.time()
    extra = ["--quick"] if "--quick" in sys.argv and "bootstrap" in script.name else []
    subprocess.run([sys.executable, str(script), *extra], check=True)
    print(f"({time.time() - start:.0f} s)")
