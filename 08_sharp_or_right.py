"""Step 8. Is a sharp brain a correct brain? 50 unseen brains, 3 slices.     python 08_sharp_or_right.py"""
import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from gaplib import *

same_every_time(); test = load("test"); mask = brain_mask(); seen = fixed_slices(3); gap = mask & (seen == 0)
mean_net = restore(GapTransformer(), "transformer"); generator = restore(GapGenerator(), "generator"); rows = []; E, S = [], []
for i, b in enumerate(test):
    m = fill(mean_net, b, seen)[0]; d = dream(generator, b, seen); avg = d.mean(0); spread = d.std(0)
    rows.append([(m - b).abs()[gap].mean().item(), (d[0] - b).abs()[gap].mean().item(), (avg - b).abs()[gap].mean().item(), sharpness(b, gap), sharpness(m, gap), sharpness(d[0], gap)]); E.append((avg - b).abs()[gap]); S.append(spread[gap])
    if i == 0: first = (b, m, d, spread)
r = np.array(rows).mean(0).round(4); E, S = torch.cat(E), torch.cat(S); groups = [(round(S[k].mean().item(), 4), round(E[k].mean().item(), 4)) for k in S.argsort(stable=True).chunk(10)]
out = {"error": {"mean network": r[0], "one generated brain": r[1], "mean of 8 generated brains": r[2]}, "sharpness": {"real brain": r[3], "mean network": r[4], "generated brain": r[5]}, "spread_vs_real_error": groups}
json.dump(out, open(RESULTS / "08_sharp_or_right.json", "w"), indent=1); print(json.dumps(out))
b, m, d, spread = first; cut = lambda v: np.rot90(v[:, :, 52].cpu().numpy()); fig, ax = plt.subplots(2, 4, figsize=(13, 8), facecolor="black")
for a, (v, cm, hi, t) in zip(ax.flat, [(b, "gray", 1, "the real brain"), (b * seen, "gray", 1, "given: 3 slices"), (m, "gray", 1, "mean network: blurred"), (spread, "magma", .25, "where 8 guesses differ"), *[(d[k], "gray", 1, f"generated brain {k + 1}") for k in range(4)]]): a.imshow(cut(v), cmap=cm, vmin=0, vmax=hi, interpolation="nearest"); a.set_title(t, color="white"); a.axis("off")
fig.tight_layout(); fig.savefig(RESULTS / "08_eight_guesses.png", dpi=110, facecolor="black", metadata={"Software": None})
print(f"Answer: the generated brain is {r[5] / r[3]:.0%} as sharp as a real one (mean network {r[4] / r[3]:.0%}), but its error is {r[1]} against {r[0]}. Sharp is not the same as right.")
