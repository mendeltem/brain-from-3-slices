"""The complex part, hidden here: data, slices, the two networks, training. The numbered scripts tell the story.

Words used everywhere:  brain = (X,Y,Z) grey values 0..1,  seen = same shape, 1 where a slice was given, 0 in the gaps."""
import math, os, sys
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from settings import *

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def force():
    """True when the script was called with --force true (otherwise finished outputs are kept)."""
    return "--force" in sys.argv and sys.argv[sys.argv.index("--force") + 1].lower() == "true"


def same_every_time(seed=SEED):
    """Fixed seeds and only repeatable GPU operations: two runs give the same numbers."""
    np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True; torch.use_deterministic_algorithms(True)


# ---------------------------------------------------------------- data
def load(group):
    """Brains of one group ("train", "check", "test", "other_scanner") as a tensor (N,X,Y,Z), values 0..1, on the GPU."""
    return torch.from_numpy(np.load(WORK / f"{group}.npy")).to(DEVICE).float() / 255


def brain_mask():
    return torch.from_numpy(np.load(WORK / "mask.npy")).to(DEVICE).bool()


def fixed_slices(n):
    """n slices, spread evenly and shared between the three directions. n = 3: one through the middle of each direction."""
    seen = torch.zeros(SHAPE, device=DEVICE)
    for axis in range(3):
        k = n // 3 + (axis < n % 3)
        for i in range(k):
            at = int(round(SHAPE[axis] * (.5 if k == 1 else .2 + .6 * i / (k - 1))))
            seen.index_fill_(axis, torch.tensor([at], device=DEVICE), 1.)
    return seen


def random_slices(batch, rng, most=12):
    """For training: every brain gets one slice per direction at a random place, half of them up to `most` slices."""
    seen = torch.zeros((batch, *SHAPE), device=DEVICE)
    for b in range(batch):
        axes = [0, 1, 2] + ([int(a) for a in rng.integers(0, 3, rng.integers(0, most - 2))] if rng.random() < .5 else [])
        for a in axes:
            at = torch.tensor([int(rng.integers(int(.2 * SHAPE[a]), int(.8 * SHAPE[a])))], device=DEVICE)
            seen[b].index_fill_(a, at, 1.)
    return seen


# ---------------------------------------------------------------- transformer, written out
def to_patches(x):
    """(B,X,Y,Z) -> (B, tokens, 512): cut the volume into 8 x 8 x 8 cubes."""
    B, X, Y, Z = x.shape; p = PATCH
    return x.reshape(B, X // p, p, Y // p, p, Z // p, p).permute(0, 1, 3, 5, 2, 4, 6).reshape(B, -1, p ** 3)


def to_volume(t):
    """(B, tokens, 512) -> (B,X,Y,Z): put the cubes back."""
    B = t.shape[0]; p = PATCH; X, Y, Z = (s // p for s in SHAPE)
    return t.reshape(B, X, Y, Z, p, p, p).permute(0, 1, 4, 2, 5, 3, 6).reshape(B, X * p, Y * p, Z * p)


class Attention(nn.Module):
    """Every token asks (query), every token offers (key) and gives (value). softmax decides who listens to whom."""
    def __init__(self, width, heads):
        super().__init__(); self.heads = heads; self.qkv = nn.Linear(width, 3 * width); self.out = nn.Linear(width, width)

    def forward(self, x, keep=False):
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        who = (q @ k.transpose(-2, -1) / math.sqrt(C // self.heads)).softmax(-1)      # (B, heads, N, N)
        if keep: self.last = who.detach()
        return self.out((who @ v).transpose(1, 2).reshape(B, N, C))


class Block(nn.Module):
    """Attention (tokens talk to each other), then a small network for each token alone. Both are ADDED to the input."""
    def __init__(self, width, heads):
        super().__init__(); self.n1 = nn.LayerNorm(width); self.attention = Attention(width, heads); self.n2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x, keep=False):
        x = x + self.attention(self.n1(x), keep)
        return x + self.mlp(self.n2(x))


class GapTransformer(nn.Module):
    """Slices in, whole brain out. For every voxel it gives a grey value AND how far off it expects to be."""
    def __init__(self, width=WIDTH, depth=DEPTH, heads=HEADS):
        super().__init__(); tokens = int(np.prod([s // PATCH for s in SHAPE]))
        self.embed = nn.Linear(2 * PATCH ** 3, width)                     # grey values + "was this voxel seen?"
        self.place = nn.Parameter(torch.randn(1, tokens, width) * .02)    # where in the brain is this token
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth)); self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 2 * PATCH ** 3)

    def forward(self, brain, seen, keep=False):
        x = self.embed(torch.cat([to_patches(brain * seen), to_patches(seen)], -1)) + self.place
        for b in self.blocks: x = b(x, keep)
        value, spread = self.head(self.norm(x)).chunk(2, -1)
        return to_volume(value), to_volume(spread).clamp(-6, 1)          # grey value, log of the expected error


# ---------------------------------------------------------------- U-Net, for comparison
class UNet(nn.Module):
    """The network you know: down, down, down, up, up, up, with shortcuts. Same input, same two outputs."""
    def __init__(self, c=(24, 48, 96, 192)):
        super().__init__(); two = lambda a, b: nn.Sequential(nn.Conv3d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.GELU(), nn.Conv3d(b, b, 3, padding=1), nn.GroupNorm(8, b), nn.GELU())
        self.down = nn.ModuleList(two(a, b) for a, b in zip((2,) + c[:-1], c)); self.shrink = nn.ModuleList(nn.Conv3d(a, a, 2, 2) for a in c[:-1])
        self.grow = nn.ModuleList(nn.ConvTranspose3d(b, a, 2, 2) for a, b in zip(c[:-1], c[1:])); self.up = nn.ModuleList(two(2 * a, a) for a in c[:-1]); self.head = nn.Conv3d(c[0], 2, 1)

    def forward(self, brain, seen):
        x = torch.stack([brain * seen, seen], 1); short = []
        for i, d in enumerate(self.down):
            x = d(x)
            if i < len(self.shrink): short.append(x); x = self.shrink[i](x)
        for i in reversed(range(len(self.up))): x = self.up[i](torch.cat([self.grow[i](x), short[i]], 1))
        value, spread = self.head(x).unbind(1)
        return value, spread.clamp(-6, 1)


# ---------------------------------------------------------------- LoRA, by hand
class LoRA(nn.Module):
    """A frozen linear layer plus a thin detour: down to `rank` numbers and up again. Only the detour learns."""
    def __init__(self, layer, rank=8):
        super().__init__(); self.layer = layer.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(rank, layer.in_features, device=layer.weight.device) / rank); self.B = nn.Parameter(torch.zeros(layer.out_features, rank, device=layer.weight.device))

    def forward(self, x):
        return self.layer(x) + x @ self.A.T @ self.B.T


def add_lora(net, rank=8):
    """Freeze the whole network, then give every attention and MLP layer in the blocks a LoRA detour."""
    net.requires_grad_(False)
    for b in net.blocks:
        b.attention.qkv = LoRA(b.attention.qkv, rank); b.attention.out = LoRA(b.attention.out, rank); b.mlp[0] = LoRA(b.mlp[0], rank); b.mlp[2] = LoRA(b.mlp[2], rank)
    return net


# ---------------------------------------------------------------- training and measuring
def gap_loss(value, spread, brain, seen, mask):
    """How wrong in the gaps? |error| / expected error + log(expected error): being unsure is allowed, but it costs."""
    gap = mask & (seen == 0); err = (value - brain).abs()
    return ((err / spread.exp() + spread) * gap).sum() / gap.sum()


def train(net, brains, steps, rate, batch=8, seed=SEED, name="", every=500, check=None):
    """The training loop: take brains, hide everything but some slices, guess, measure, correct. Returns the learning curve."""
    mask = brain_mask(); rng = np.random.default_rng(seed); todo = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(todo, lr=rate, weight_decay=.05, betas=(.9, .95)); warm = max(1, steps // 20); curve = []
    for step in range(steps):
        for g in opt.param_groups: g["lr"] = rate * min((step + 1) / warm, .5 + .5 * math.cos(math.pi * step / steps))
        brain = brains[torch.from_numpy(rng.integers(0, len(brains), batch)).to(brains.device)]
        if rng.random() < .5: brain = brain.flip(1)                      # mirror left and right
        seen = random_slices(batch, rng)
        with torch.autocast(DEVICE, dtype=torch.bfloat16): value, spread = net(brain, seen)
        loss = gap_loss(value.float(), spread.float(), brain, seen, mask)
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(todo, 1.); opt.step()
        if (step + 1) % every == 0 or step == steps - 1:
            e = gap_error(net, check, fixed_slices(3)).mean().item() if check is not None else float("nan")
            curve.append((step + 1, round(loss.item(), 5), round(e, 5))); print(f"{name} step {step + 1}/{steps}  loss {loss.item():.4f}  error in the gaps, 3 slices: {e:.4f}", flush=True)
    return curve


@torch.no_grad()
def fill(net, brain, seen):
    """One brain and its slices -> finished brain (given slices stay untouched) and the expected error per voxel."""
    net.eval()
    with torch.autocast(DEVICE, dtype=torch.bfloat16): value, spread = net(brain[None], seen[None])
    m = brain_mask(); value = value[0].float().clamp(0, 1)
    out = torch.where(seen > 0, brain, value) * m; unsure = torch.where(seen > 0, torch.zeros_like(brain), spread[0].float().exp()) * m
    net.train(); return out, unsure


def gap_error(net, brains, seen):
    """Mean absolute error in the gaps, one number per brain (0 = perfect, grey values run from 0 to 1)."""
    gap = brain_mask() & (seen == 0)
    return torch.stack([(fill(net, b, seen)[0] - b).abs()[gap].mean() for b in brains])


def save(net, name): torch.save(net.state_dict(), WORK / f"{name}.pt")


def restore(net, name): net.load_state_dict(torch.load(WORK / f"{name}.pt", map_location=DEVICE, weights_only=True)); return net.to(DEVICE)


# ---------------------------------------------------------------- generator (flow matching): sharp guesses instead of a mean
class GapGenerator(GapTransformer):
    """The same transformer with one more input: a noisy brain and the time t (0 = pure noise, 1 = finished brain)."""
    def __init__(self):
        super().__init__(); self.embed = nn.Linear(3 * PATCH ** 3, WIDTH); self.head = nn.Linear(WIDTH, PATCH ** 3); self.time = nn.Sequential(nn.Linear(64, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))

    def forward(self, noisy, t, brain, seen):
        f = t[:, None] * 2 ** torch.linspace(0, 8, 32, device=t.device)[None]; clock = self.time(torch.cat([f.sin(), f.cos()], -1))[:, None]
        x = self.embed(torch.cat([to_patches(noisy), to_patches(brain * seen), to_patches(seen)], -1)) + self.place + clock
        for b in self.blocks: x = b(x + clock)
        return to_volume(self.head(self.norm(x)))                        # its guess of the finished brain


def train_generator(net, brains, steps, rate, batch=8, seed=SEED, every=500):
    """Mix a real brain with noise, let the network guess the real brain. Also keeps a slow average of the weights (EMA)."""
    mask = brain_mask(); rng = np.random.default_rng(seed); opt = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=.01, betas=(.9, .95)); warm = max(1, steps // 20); curve = []; slow = {k: v.detach().clone() for k, v in net.state_dict().items()}
    for step in range(steps):
        for g in opt.param_groups: g["lr"] = rate * min((step + 1) / warm, .5 + .5 * math.cos(math.pi * step / steps))
        brain = brains[torch.from_numpy(rng.integers(0, len(brains), batch)).to(brains.device)]
        if rng.random() < .5: brain = brain.flip(1)
        seen = random_slices(batch, rng); t = torch.sigmoid(torch.randn(batch, device=DEVICE) - .4); T = t[:, None, None, None]; target = (2 * brain - 1) * mask
        noisy = (T * target + (1 - T) * torch.randn_like(brain)) * mask
        with torch.autocast(DEVICE, dtype=torch.bfloat16): guess = net(noisy, t, brain, seen)
        gap = mask & (seen == 0); loss = (((guess.float() - target) / (1 - T).clamp(min=.05)) ** 2 * gap).sum() / gap.sum()
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        with torch.no_grad():
            keep = min(.999, (step + 1) / (step + 10))
            for k, v in net.state_dict().items(): slow[k].lerp_(v, 1 - keep)
        if (step + 1) % every == 0 or step == steps - 1: curve.append((step + 1, round(loss.item(), 5))); print(f"generator step {step + 1}/{steps}  loss {loss.item():.4f}", flush=True)
    net.load_state_dict(slow); return curve


@torch.no_grad()
def dream(net, brain, seen, many=8, steps=40, seed=SEED):
    """`many` different, sharp brains that all fit the same slices: start from noise and walk to a brain in small steps."""
    mask = brain_mask(); g = torch.Generator(DEVICE).manual_seed(seed); x = torch.randn((many, *SHAPE), device=DEVICE, generator=g) * mask; net.eval()
    b, s = brain.expand(many, *SHAPE), seen.expand(many, *SHAPE)
    for i in range(steps):
        t = i / steps
        with torch.autocast(DEVICE, dtype=torch.bfloat16): guess = net(x, torch.full((many,), t, device=DEVICE), b, s).float()
        x = (x + (guess - x) / (1 - t) / steps) * mask
    net.train(); return torch.where(s > 0, b, ((x + 1) / 2).clamp(0, 1)) * mask


def sharpness(brain, where):
    """Mean step in grey value from one voxel to the next: low = blurred."""
    return sum((brain - brain.roll(1, a)).abs()[where].mean() for a in range(3)).item() / 3


def seam_steps(brain, where):
    """(mean grey-value step across the borders of the 8 x 8 x 8 cubes, mean step inside the cubes). Both voxels must lie in `where`."""
    border, inside = [], []
    for a in range(3):
        step = (brain - brain.roll(1, a)).abs(); ok = where & where.roll(1, a); at = torch.arange(SHAPE[a], device=brain.device) % PATCH == 0
        at = at.view([-1 if i == a else 1 for i in range(3)]).expand(SHAPE); border.append(step[ok & at]); inside.append(step[ok & ~at])
    return torch.cat(border).mean().item(), torch.cat(inside).mean().item()


# ---------------------------------------------------------------- both ideas in one network
class Hybrid(nn.Module):
    """A U-Net with the transformer in the middle: convolutions keep the fine detail and leave no cube edges, attention sees the whole brain.
    generator=False: slices in, grey value + expected error out.   generator=True: also takes a noisy brain and the time, gives one brain."""
    def __init__(self, generator=False, c=(24, 48, 96), width=WIDTH, depth=DEPTH, heads=HEADS):
        super().__init__(); self.generator = generator; tokens = int(np.prod([s // PATCH for s in SHAPE]))
        two = lambda a, b: nn.Sequential(nn.Conv3d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.GELU(), nn.Conv3d(b, b, 3, padding=1), nn.GroupNorm(8, b), nn.GELU())
        self.down = nn.ModuleList(two(a, b) for a, b in zip((3 if generator else 2,) + c[:-1], c)); self.shrink = nn.ModuleList(nn.Conv3d(a, b, 2, 2) for a, b in zip(c, (c[0], c[1], width)))
        self.place = nn.Parameter(torch.randn(1, tokens, width) * .02); self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth)); self.norm = nn.LayerNorm(width)
        self.grow = nn.ModuleList(nn.ConvTranspose3d(b, a, 2, 2) for a, b in zip(c, c[1:] + (width,))); self.up = nn.ModuleList(two(2 * a, a) for a in c); self.head = nn.Conv3d(c[0], 1 if generator else 2, 1)
        if generator: self.time = nn.Sequential(nn.Linear(64, width), nn.GELU(), nn.Linear(width, width)); self.tell = nn.ModuleList(nn.Linear(width, a) for a in c)

    def forward(self, *given):
        if self.generator:
            noisy, t, brain, seen = given; x = torch.stack([noisy, brain * seen, seen], 1)
            f = t[:, None] * 2 ** torch.linspace(0, 8, 32, device=t.device)[None]; clock = self.time(torch.cat([f.sin(), f.cos()], -1)); late = lambda i: self.tell[i](clock)[:, :, None, None, None]
        else:
            brain, seen = given; x = torch.stack([brain * seen, seen], 1); late = lambda i: 0
        short = []
        for i, d in enumerate(self.down): x = d(x) + late(i); short.append(x); x = self.shrink[i](x)
        size = x.shape; x = x.flatten(2).transpose(1, 2) + self.place + (clock[:, None] if self.generator else 0)     # every 8 x 8 x 8 cube is one token again
        for b in self.blocks: x = b(x)
        x = self.norm(x).transpose(1, 2).reshape(size)
        for i in reversed(range(len(self.up))): x = self.up[i](torch.cat([self.grow[i](x) + late(i), short[i]], 1))
        x = self.head(x)
        return x[:, 0] if self.generator else (x[:, 0], x[:, 1].clamp(-6, 1))
