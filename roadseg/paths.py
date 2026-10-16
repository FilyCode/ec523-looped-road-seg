"""Team-wide paths and seeds; 523 is the staff stress seed, never train with it."""
from pathlib import Path

DATA_ROOT = Path("/projectnb/ec523kb/projects/RoadSeg/dataset")
TEAM = Path("/projectnb/ec523kb/students/phitro/team_shared")
STAFF_STRESS_SEED = 523
SPLIT_SEED = 20261014
TRAIN_STRESS_SEED = 1001
DEV_STRESS_SEED = 1002


def assert_not_staff_seed(seed):
    if int(seed) == STAFF_STRESS_SEED:
        raise ValueError("Seed 523 is the staff stress seed; never use it for our data or training")
