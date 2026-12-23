"""Step 12. Did the hybrid help? The measurements of steps 4, 8 and 9 again, on the same 50 test brains.     python 12_measure_hybrid.py"""
import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from gaplib import *

same_every_time(); test = load("test"); mask = brain_mask(); out = {"error in the gaps": {}, "3 slices": {}}
nets = {"U-Net": restore(UNet(), "unet"), "transformer": restore(GapTransformer(), "transformer"), "hybrid": restore(Hybrid(), "hybrid")}
for n in (3, 6, 12, 24):
    e = {name: gap_error(net, test, fixed_slices(n)) for name, net in nets.items()}
    out["error in the gaps"][n] = {name: round(v.mean().item(), 4) for name, v in e.items()} | {"brains where the hybrid beats the U-Net": int((e["hybrid"] < e["U-Net"]).sum()), "brains where the hybrid beats the transformer": int((e["hybrid"] < e["transformer"]).sum())}
    print(n, "slices", out["error in the gaps"][n], flush=True)

# detail: steps inside the cubes only, so that cube edges cannot look like sharpness
seen = fixed_slices(3); gap = mask & (seen == 0); makers = {"generator": restore(GapGenerator(), "generator"), "hybrid generator": restore(Hybrid(True), "hybrid_generator")}; rows = {}; first = {}
for i, b in enumerate(test):
    brains = {"real brain": b, "hybrid": fill(nets["hybrid"], b, seen)[0]}
    for name, g in makers.items():
        d = dream(g, b, seen); brains[name] = d[0]; brains[f"mean of 8, {name}"] = d.mean(0)
        if i == 0: first[name] = d
    for name, v in brains.items(): rows.setdefault(name, []).append([(v - b).abs()[gap].mean().item(), *seam_steps(v, gap)])
real = np.array(rows["real brain"]).mean(0)
for name, r in rows.items(): err, border, inside = np.array(r).mean(0); out["3 slices"][name] = {"error": round(err, 4), "detail inside cubes, share of the real brain": round(inside / real[2], 3), "cube edge ratio (1 = none)": round(border / inside, 2)}; print(name, out["3 slices"][name])
json.dump(out, open(RESULTS / "12_measure_hybrid.json", "w"), indent=1)

b = test[0]; cut = lambda v: np.rot90(v[:, :, 52].cpu().numpy()); fig, ax = plt.subplots(2, 4, figsize=(13, 8), facecolor="black"); new = first["hybrid generator"]
for a, (v, cm, hi, t) in zip(ax.flat, [(b, "gray", 1, "the real brain"), (b * seen, "gray", 1, "given: 3 slices"), (first["generator"][0], "gray", 1, "first generator: cube edges"), (new.std(0), "magma", .25, "where 8 new guesses differ"), *[(new[k], "gray", 1, f"hybrid generator {k + 1}") for k in range(4)]]): a.imshow(cut(v), cmap=cm, vmin=0, vmax=hi, interpolation="nearest"); a.set_title(t, color="white"); a.axis("off")
fig.tight_layout(); fig.savefig(RESULTS / "12_hybrid_guesses.png", dpi=110, facecolor="black", metadata={"Software": None})
h = out["3 slices"]["hybrid generator"]; print(f"Answer: cube edge ratio {out['3 slices']['generator']['cube edge ratio (1 = none)']} before, {h['cube edge ratio (1 = none)']} with the hybrid; detail {h['detail inside cubes, share of the real brain']:.0%} of a real brain; error of one guess {h['error']}.")
