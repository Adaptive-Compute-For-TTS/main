"""Reference study. Copy this file to start a new one, then:

    uv run python -m studies.<file_name>

Results land next to the study in studies/runs/.
"""

from pathlib import Path

from ablations import ablate, grid, run
from data import synthetic
from models import LGBMBaseline, PassRate

EXPERIMENTS = [
    *grid(PassRate),                                                  # the floor
    *grid(LGBMBaseline, num_leaves=[7, 31], learning_rate=[0.05]),    # hyperparameters
    *ablate(LGBMBaseline, base=["text5", "patch", "hidden", "noise"]),  # features
]

if __name__ == "__main__":
    run(EXPERIMENTS, data=synthetic(), name="example", seeds=[0, 1, 2],
        out_dir=Path(__file__).parent / "runs")
