"""Run this experiment from any working directory."""
from pathlib import Path
import sys

if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    sys.path.insert(0, str(folder.parents[1]))
    from run_experiment import run
    run(folder)
