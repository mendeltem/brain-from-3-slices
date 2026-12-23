"""Step 13 (only for the film). Writes the brains of one test person as plain byte files for the 3D renderer.
    python 13_export_for_film.py <folder>"""
from gaplib import *

folder = Path(sys.argv[1]); same_every_time(); test = load("test"); mask = brain_mask(); seen = fixed_slices(3); b = test[0]
def put(name, v, top=1.): (v.clamp(0, top) / top * 255).round().byte().cpu().numpy().tofile(folder / f"{name}.raw")
put("mask", mask.float()); put("real", b * mask); put("average", load("train").mean(0) * mask)
put("unet", fill(restore(UNet(), "unet"), b, seen)[0]); out, unsure = fill(restore(GapTransformer(), "transformer"), b, seen); put("transformer", out); put("unsure", unsure, .2)
put("other", load("other_scanner")[20] * mask)
put("cubes", dream(restore(GapGenerator(), "generator"), b, seen)[0]); d = dream(restore(Hybrid(True), "hybrid_generator"), b, seen)
for k in range(8): put(f"guess{k + 1}", d[k])
put("mean8", d.mean(0)); put("differ", d.std(0), .2)
g = torch.Generator(DEVICE).manual_seed(SEED); put("noise", (.5 + .25 * torch.randn(SHAPE, device=DEVICE, generator=g)) * mask)
print("Answer: written to", folder)
