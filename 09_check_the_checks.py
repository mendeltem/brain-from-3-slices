"""Step 9. Two doubts about our own results.
a) Fine-tuning: is the network better than simply the average of the 20 new brains?
b) Sharpness: do the generated brains look sharp only because of the edges between the 8 x 8 x 8 cubes?
    python 09_check_the_checks.py"""
import json
from gaplib import *

same_every_time(); mask = brain_mask(); seen = fixed_slices(3); gap = mask & (seen == 0); out = {}

# a) two simple answers for the other scanner
brains = load("other_scanner"); few, rest = brains[:20], brains[20:]
for name, average in (("average of the 396 training brains", load("train").mean(0)), ("average of the 20 new brains", few.mean(0))):
    out[name] = round(torch.stack([(average - b).abs()[gap].mean() for b in rest]).mean().item(), 4)

# b) grey-value steps ACROSS a cube border against steps INSIDE a cube (a real brain knows no cubes: ratio near 1)
test = load("test"); mean_net = restore(GapTransformer(), "transformer"); unet = restore(UNet(), "unet"); generator = restore(GapGenerator(), "generator"); rows = {"real brain": [], "U-Net": [], "transformer": [], "generator": []}
for b in test:
    for name, v in (("real brain", b), ("U-Net", fill(unet, b, seen)[0]), ("transformer", fill(mean_net, b, seen)[0]), ("generator", dream(generator, b, seen, many=1)[0])): rows[name].append(seam_steps(v, gap))
for name, r in rows.items(): border, inside = np.array(r).mean(0); out[name] = {"step at cube borders": round(border, 4), "step inside cubes": round(inside, 4), "ratio": round(border / inside, 2)}
json.dump(out, open(RESULTS / "09_check_the_checks.json", "w"), indent=1); print(json.dumps(out, indent=1))
