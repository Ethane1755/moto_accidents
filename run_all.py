"""Run the whole pipeline:
download → clean → weather → panel → qie → roads → describe → models → typhoon →
police_wet → validate → forecast → severity → lighting → hotspots → figures → slides → report.

    python run_all.py              # everything (downloads are cached)
    python run_all.py --from models  # resume from a step
"""
import argparse
import runpy
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
STEPS = [
    ("download", "download_data.py"),
    ("clean", "clean_accidents.py"),
    ("weather", "build_weather.py"),
    ("panel", "build_panel.py"),
    ("qie", "exposure_qie.py"),
    ("roads", "build_roads.py"),
    ("describe", "describe.py"),
    ("models", "fit_models.py"),
    ("typhoon", "typhoon.py"),
    ("police_wet", "police_wet.py"),
    ("validate", "validate.py"),
    ("forecast", "forecast_2026.py"),
    ("severity", "severity.py"),
    ("lighting", "lighting.py"),
    ("hotspots", "hotspots.py"),
    ("figures", "make_figures.py"),
    ("slides", "make_slide_figures.py"),
    ("report", "build_report.py"),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="download", choices=[s for s, _ in STEPS])
    args = ap.parse_args()
    sys.path.insert(0, str(SRC))
    names = [s for s, _ in STEPS]
    for name, script in STEPS[names.index(args.start):]:
        t0 = time.time()
        print(f"\n==== {name} ({script}) ====")
        runpy.run_path(str(SRC / script), run_name="__main__")
        print(f"---- {name} done in {time.time() - t0:.0f}s")
