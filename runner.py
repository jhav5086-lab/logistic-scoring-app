"""Runs the notebook engine outside Colab: python runner.py job.json

The engine files share one namespace (like notebook cells), so they are executed
into this module's globals. That also lets model_A.pkl be pickled.
"""
import json
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from engine.presets import PRESETS


def _run_cell(name):
    path = os.path.join(_HERE, "engine", name + ".py")
    with open(path, encoding="utf-8") as f:
        exec(compile(f.read(), path, "exec"), globals())


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        _job = json.load(f)
    PRESET = _job["preset"]
    globals().update(PRESETS[PRESET])
    globals().update(_job.get("overrides", {}))
    DATA_PATH = _job["data_path"]
    SCORE_PATH = _job.get("score_path")
    OUT_DIR = _job["out_dir"]
    RANDOM_STATE = 42
    LEVER_META = {}
    if not TARGET:
        sys.exit("No target column set.")
    if COST_FP <= 0 or COST_FN <= 0:
        sys.exit("Costs must be greater than zero.")

    _run_cell("pipeline")
    if SCORE_PATH:
        _run_cell("score")
    _run_cell("report")
    print("DONE", flush=True)
