"""Step 4. How good is it, on 50 brains no network has seen? With 3, 6, 12 and 24 slices, against two simple answers:
"always the average brain" and the U-Net. And: does the network know where it is wrong?     python 04_measure.py"""
import json
from gaplib import *

same_every_time(); test = load("test"); mask = brain_mask(); average = load("train").mean(0) * mask
nets = {"U-Net": restore(UNet(), "unet"), "transformer": restore(GapTransformer(), "transformer")}; table = {}
for n in (3, 6, 12, 24):
    seen = fixed_slices(n); gap = mask & (seen == 0)
    row = {"share of the brain that was given": round(1 - (gap.sum() / mask.sum()).item(), 4), "average brain": torch.stack([(average - b).abs()[gap].mean() for b in test])}
    for name, net in nets.items(): row[name] = gap_error(net, test, seen)
    best = row["transformer"]; row["brains where the transformer beats the average brain"] = int((best < row["average brain"]).sum()); row["brains where the transformer beats the U-Net"] = int((best < row["U-Net"]).sum())
    table[n] = {k: ({"mean": round(v.mean().item(), 4), "sd": round(v.std().item(), 4)} if torch.is_tensor(v) else v) for k, v in row.items()}; print(n, "slices", table[n], flush=True)

# does "unsure" mean "wrong"? sort the gap voxels by the expected error, ten equal groups, compare with the real error
seen = fixed_slices(3); gap = mask & (seen == 0); E, U = [], []
for b in test: out, unsure = fill(nets["transformer"], b, seen); E.append((out - b).abs()[gap]); U.append(unsure[gap])
E, U = torch.cat(E), torch.cat(U); order = U.argsort(stable=True); groups = [(round(U[i].mean().item(), 4), round(E[i].mean().item(), 4)) for i in order.chunk(10)]
json.dump({"brains": len(test), "slices": table, "expected_vs_real_error_3_slices": groups}, open(RESULTS / "04_measure.json", "w"), indent=1)
print("expected error -> real error, from sure to unsure:", groups)
print(f"Answer: with 3 slices the average brain is off by {table[3]['average brain']['mean']}, the U-Net by {table[3]['U-Net']['mean']}, the transformer by {table[3]['transformer']['mean']}.")
