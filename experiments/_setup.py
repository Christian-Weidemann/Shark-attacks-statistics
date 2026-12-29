"""Lets each script run from any folder: python experiments/01_describe_data.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
for stream in (sys.stdout, sys.stderr):
    stream.reconfigure(encoding="utf-8")      # Windows consoles default to another encoding

from src.plotting import set_style  # noqa: E402

set_style()
