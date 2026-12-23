"""All paths and numbers in one place. Change them here only (or with the two environment variables)."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = Path(os.environ.get("IXI_RAW", HERE / "data/raw"))          # folder with the unpacked IXI T1 files
WORK = Path(os.environ.get("GAP_WORK", HERE / "data/work"))       # prepared brains and trained models
RESULTS = Path(os.environ.get("GAP_RESULTS", HERE / "results"))   # numbers and pictures

SHAPE = (80, 96, 80)      # voxels of one prepared brain (left-right, back-front, bottom-top), 2 mm each
PATCH = 8                 # edge of one patch: 8 x 8 x 8 voxels = 512 numbers = one token
WIDTH, DEPTH, HEADS = 384, 8, 6    # size of the transformer
SEED = 7
