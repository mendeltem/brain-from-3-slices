"""compose.py <film folder> [--sheet] [--only key]: runs ai3d per chapter, draws labels and titles on the frames, writes the film.
--sheet: every 45th frame at 640x360 into check/sheet_<key>.png (quick look), no video."""
import sys, json, subprocess, os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
F = Path(sys.argv[1]).resolve(); SHEET = "--sheet" in sys.argv; ONLY = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
FPS = 30; W, H = (640, 360) if SHEET else (1920, 1080); K = W / 1280
FF = os.environ.get("FFMPEG", "ffmpeg"); R = F / "render3d"
TITLES = {"gaps": "1. Three slices, one brain", "attention": "2. From the U-Net to attention", "train": "3. Training: hide, guess, compare", "exam": "4. The exam: fifty unseen brains", "lora": "5. Fine-tuning with LoRA", "sharp": "6. Sharp is not the same as right", "honest": "7. Eight guesses and an honest map"}
font = lambda s: ImageFont.truetype(os.environ.get("FONT", "cmunrm.otf"), int(s * K))
FL, FT, FS, FC = font(28), font(30), font(18), font(33); CLASH = {}
state = json.loads((F / "audio_beats/state.json").read_text())
chapters = [l.split()[2] for l in (F / "chapters.txt").read_text().splitlines() if l.strip()]


def draw(im, labels, key):
    d = ImageDraw.Draw(im, "RGBA")
    d.text((int(28 * K), int(20 * K)), TITLES[key], font=FT, fill=(235, 238, 245, 255))
    t = "brains: public IXI data (CC BY-SA) and network output; the rest: schematic"; w = d.textlength(t, font=FS); d.text((W - w - int(24 * K), H - int(34 * K)), t, font=FS, fill=(170, 178, 195, 255))
    used = []
    for s, x, y, dx, dy, a in labels:
        A = int(255 * a); capn = s.startswith("^"); s = s.lstrip("^"); f = FC if capn else FL
        tw = d.textlength(s, font=f); th = int((40 if capn else 34) * K); tagd = dx == 0 and dy == 0
        cx, cy = (W / 2, H - 62 * K) if capn else (x * K + dx * K, y * K + dy * K)
        if not capn: cx = min(max(cx, tw / 2 + 16 * K), W - tw / 2 - 16 * K); cy = min(max(cy, 88 * K), H - 118 * K)
        r = (cx - tw / 2 - 12 * K, cy - th / 2 - 4 * K, cx + tw / 2 + 12 * K, cy + th / 2 + 4 * K)
        if a > .5:
            for s2, q in used:
                if min(r[2], q[2]) - max(r[0], q[0]) > 2 and min(r[3], q[3]) - max(r[1], q[1]) > 2: CLASH.setdefault((key, s2, s), []).append(NOW[0])
            used.append((s, r))
        if not tagd and not capn:
            d.line([(x * K, y * K), (cx, cy)], fill=(255, 255, 255, int(A * .55)), width=max(1, int(2 * K))); d.ellipse([x * K - 4 * K, y * K - 4 * K, x * K + 4 * K, y * K + 4 * K], fill=(255, 255, 255, A))
        d.rounded_rectangle(r, radius=int(8 * K), fill=(12, 16, 28, int(A * .82)), outline=(255, 225, 90, int(A * .7)) if capn else (255, 255, 255, int(A * .35)), width=max(1, int((2 if capn else 1) * K)))
        d.text((cx, cy), s, font=f, fill=(255, 236, 160, A) if capn else (245, 247, 250, A), anchor="mm")


NOW = [0.0]
(F / "check").mkdir(exist_ok=True); (F / "video").mkdir(exist_ok=True); parts = []
for n, key in enumerate(chapters, 1):
    if ONLY and key != ONLY: continue
    i, t, B = 0, 0.0, [0.0]
    while f"{key}_{i}.wav" in state: t += state[f"{key}_{i}.wav"]["seconds"]; B.append(round(t, 3)); i += 1
    step = int(os.environ.get("STEP", 60)) if SHEET else 1; lf = R / f"marks_{key}.txt"; lf.write_text("".join(f"{m} {B[q] + v}\n" for q in range(i) for m, v in state[f"{key}_{q}.wav"]["marks"].items()))
    # ai3d always works in 1280x720 label coordinates; frames come at W x H
    p = subprocess.Popen([str(R / "brain3d"), key, str(W), str(H), str(FPS), str(lf), str(step)] + [str(b) for b in B], stdout=subprocess.PIPE)
    nf = len(range(0, int(B[-1] * FPS + .5), step)); frames = []
    if not SHEET:
        out = F / f"video/{n:02d}_{key}_silent.mp4"
        enc = subprocess.Popen([FF, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    def nxt():
        b = p.stdout.read(W * H * 3); n = int.from_bytes(p.stdout.read(4), "little"); out = []
        for l in p.stdout.read(n).decode().splitlines():
            f, s, x, y, dx, dy, a = l.split("\t"); out.append((s, float(x) * 1280 / W, float(y) * 1280 / W, float(dx), float(dy), float(a)))
        return b, out
    if SHEET:
        for j in range(nf):
            NOW[0] = j * step / FPS; b, ls = nxt(); im = Image.frombytes("RGB", (W, H), b); draw(im, ls, key); ImageDraw.Draw(im).text((8, H - 22), f"{j*step/FPS:.1f}s", fill=(255, 255, 0)); frames.append(im)
        cols = 4; rows = (len(frames) + cols - 1) // cols; sh = Image.new("RGB", (cols * W, rows * H))
        for j, im in enumerate(frames): sh.paste(im, ((j % cols) * W, (j // cols) * H))
        p.wait(); sh.save(F / f"check/sheet3d_{key}.png"); print(key, len(frames), "frames on sheet"); continue
    for j in range(nf):
        NOW[0] = j * step / FPS; b, ls = nxt(); im = Image.frombytes("RGB", (W, H), b); draw(im, ls, key); enc.stdin.write(im.tobytes())
    enc.stdin.close(); enc.wait(); p.wait()
    lst = F / f"video/{key}.txt"; lst.write_text("".join(f"file '{F}/audio_beats/{key}_{k}.wav'\n" for k in range(i)))
    fin = F / f"video/{n:02d}_{key}.mp4"
    subprocess.run([FF, "-nostdin", "-loglevel", "error", "-y", "-i", str(out), "-f", "concat", "-safe", "0", "-i", str(lst), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(fin)], check=True)
    parts.append(fin); print(key, "done", B[-1], "s", flush=True)
if not SHEET and not ONLY:
    (F / "video/list.txt").write_text("".join(f"file '{p}'\n" for p in parts))
    subprocess.run([FF, "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(F / "video/list.txt"), "-c", "copy", "-movflags", "+faststart", str(F / "video/brain_from_3_slices.mp4")], check=True)

for (k, a, b), t in CLASH.items(): print(f"LABEL CLASH {k}: {a!r} / {b!r} at {t[0]:.1f}..{t[-1]:.1f} s")
print("label clashes:", len(CLASH))
