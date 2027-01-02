"""Run one experiment from its manifest, without mutating shared snapshots."""
import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from datetime import datetime

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT / "experiments"


def run(folder):
    spec = json.loads((folder / "experiment.json").read_text())
    print(folder.name, spec["question"], flush=True)
    # Scripts resolve paths relative to __file__. Stage just their declared data
    # in a private workspace so a stale report cannot masquerade as fresh output.
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "reports").mkdir()
        for script in spec["modules"]:
            (work / script).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / script, work / script)
        for name in spec["inputs"]:
            path = work / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, path)
            if path.name == "player_games.csv.gz":
                with gzip.open(path, "rb") as src, path.with_suffix("").open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        env = dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=str(work / ".mpl"),
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        for script in spec["steps"]:
            entry = work / folder.relative_to(ROOT) / script
            subprocess.run([sys.executable, str(entry)], cwd=work, env=env, check=True)
        for name in spec["outputs"]:
            path = work / name
            if name in spec["inputs"] or not path.is_file() or not path.stat().st_size:
                raise RuntimeError(f"Missing fresh output: {name}")
        # Keep previous runs for comparison. Copy inputs in their original format.
        dest = folder / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        for key in ("inputs", "outputs"):
            for name in spec[key]:
                src = (ROOT if key == "inputs" else work) / name
                target = dest / key / src.name
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    raise ValueError(f"Duplicate filename: {target.name}")
                shutil.copyfile(src, target)
        print(f"Saved inputs and results in {dest}", flush=True)


if __name__ == "__main__":
    choices = {p.parent.name.split("_")[0]: p.parent
               for p in sorted(EXPERIMENTS.glob("*/experiment.json"))}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", choices=choices, nargs="?", help="Experiment ID, e.g. 03")
    args = parser.parse_args()
    if args.number:
        run(choices[args.number])
    else:
        for number, folder in choices.items():
            print(number, json.loads((folder / "experiment.json").read_text())["question"])
