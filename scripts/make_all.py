import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import runpy

HERE = Path(__file__).resolve().parent
for pattern in ("fig*.py", "extra*.py", "tab*.py"):
    for script in sorted(HERE.glob(pattern)):
        runpy.run_path(str(script), run_name="__main__")
