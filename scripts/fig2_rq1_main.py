import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from plotting import rq1_panels, save

save(rq1_panels(False, 4.4, [1.15, 1, 1, 0.9], 1.32), "fig2_rq1_main")
