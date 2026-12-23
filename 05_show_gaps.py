"""Step 5. The picture: what was given, what was made up, how unsure, and what is really there.     python 05_show_gaps.py [test brain number]"""
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from gaplib import *

same_every_time(); i = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 0
brain = load("test")[i]; seen = fixed_slices(3); m = brain_mask(); out, unsure = fill(restore(GapTransformer(), "transformer"), brain, seen)
cut = lambda v, a, at: np.rot90(v.select(a, at).cpu().numpy()); fig, ax = plt.subplots(3, 4, figsize=(12, 10), facecolor="black")
for r, (a, at) in enumerate([(2, 52), (1, 62), (0, 28)]):            # three places BETWEEN the given slices
    for c, (v, cm, hi, title) in enumerate([(brain * seen, "gray", 1, "given: 3 slices"), (out, "gray", 1, "filled in by the transformer"), (unsure, "magma", .2, "expected error (bright = unsure)"), (brain, "gray", 1, "the real brain")]):
        ax[r, c].imshow(cut(v, a, at), cmap=cm, vmin=0, vmax=hi, interpolation="nearest"); ax[r, c].axis("off")
        if r == 0: ax[r, c].set_title(title, color="white", fontsize=12)
fig.tight_layout(); fig.savefig(RESULTS / f"05_gaps_brain_{i}.png", dpi=110, facecolor="black", metadata={"Software": None})
print(f"Answer: see results/05_gaps_brain_{i}.png. Only {((seen > 0) & m).sum() / m.sum():.1%} of this brain was given; everything else is the network's guess.")
