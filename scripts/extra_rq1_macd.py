import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from plotting import rq1_panels, save

RATIOS = [1.15, 1, 1, 1, 0.75]
HEIGHT = 5.60546875
LEGEND_Y = 1 + 0.32 * (5.6 * 1.15 / 4.05) / (HEIGHT * 1.15 / sum(RATIOS))

save(rq1_panels(True, HEIGHT, RATIOS, LEGEND_Y), "extra_rq1_macd")
