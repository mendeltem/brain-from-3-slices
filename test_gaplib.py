"""Tests with invented numbers, no data needed.     python test_gaplib.py [repeats, default 2]"""
from gaplib import *
import gaplib

fake = torch.zeros(SHAPE, device=DEVICE, dtype=torch.bool); fake[10:70, 10:85, 5:70] = True; gaplib.brain_mask = lambda: fake
x = torch.rand((6, *SHAPE), device=DEVICE)
assert torch.equal(to_volume(to_patches(x)), x); print("ok  cutting into patches and back loses nothing")
s = fixed_slices(3); assert s[40].min() == 1 and s[:, 48].min() == 1 and s[:, :, 40].min() == 1 and s.mean() < .04; print("ok  3 slices, one per direction")
assert abs(gap_loss(x[:1], torch.zeros_like(x[:1]), x[:1], s[None], fake).item()) < 1e-6; print("ok  a perfect guess has loss 0")
wrong = x[:1].clone(); wrong[0][s > 0] = 9; assert abs(gap_loss(wrong, torch.zeros_like(wrong), x[:1], s[None], fake).item()) < 1e-6; print("ok  the given slices do not count in the loss")
net = GapTransformer().to(DEVICE); before = net(x[:1], s[None])[0]; add_lora(net); assert torch.equal(net(x[:1], s[None])[0], before); print("ok  a fresh LoRA changes nothing")
frozen = net.blocks[0].mlp[0].layer.weight.clone(); train(net, x, 3, 1e-3, batch=2, every=9); assert torch.equal(net.blocks[0].mlp[0].layer.weight, frozen) and net.blocks[0].mlp[0].B.abs().sum() > 0; print("ok  LoRA training leaves the big network untouched")
filled, unsure = fill(GapTransformer().to(DEVICE), x[0] * fake, s); assert torch.equal(filled[s > 0], (x[0] * fake)[s > 0]) and unsure[s > 0].max() == 0; print("ok  given voxels stay as they are, uncertainty 0")
class HybridGenerator(Hybrid):
    def __init__(self): super().__init__(generator=True)
for kind in (UNet, GapTransformer, GapGenerator, Hybrid, HybridGenerator):
    w = []
    for _ in range(int(sys.argv[1]) if len(sys.argv) > 1 else 2):
        same_every_time(); n = kind().to(DEVICE); (train_generator(n, x, 40, 3e-4, batch=2, every=99) if kind in (GapGenerator, HybridGenerator) else train(n, x, 20, 3e-4, batch=2, every=99)); w.append(torch.cat([p.detach().flatten() for p in n.parameters()]))
    assert all(torch.equal(w[0], k) for k in w); print(f"ok  {kind.__name__}: {len(w)} trainings, bit for bit the same weights")
