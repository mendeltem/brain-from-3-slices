"""Step 0. Bring every IXI brain into the same position and size (FSL flirt, 12 degrees of freedom, MNI152 2 mm), cut away
everything outside the brain mask, scale the grey values to 0..255. Groups: Guys + HH hospitals -> train / check / test,
IOP hospital (another scanner) -> other_scanner, kept for fine-tuning.     python 00_prepare_brains.py [--force true]"""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import nibabel as nib, numpy as np
from settings import *

FSL = Path(os.environ["FSLDIR"]); TEMPLATE = FSL / "data/standard/MNI152_T1_2mm.nii.gz"; MASK = FSL / "data/standard/MNI152_T1_2mm_brain_mask.nii.gz"
FORCE = "--force" in sys.argv and sys.argv[sys.argv.index("--force") + 1].lower() == "true"
ENV = dict(os.environ, FSLOUTPUTTYPE="NIFTI_GZ", OMP_NUM_THREADS="1"); (WORK / "aligned").mkdir(parents=True, exist_ok=True)
CUT = (slice(5, 85), slice(7, 103), slice(0, 80))      # 91 x 109 x 91 -> 80 x 96 x 80


def align(path):
    out = WORK / "aligned" / path.name
    if out.exists() and not FORCE: return
    std = WORK / "aligned" / f"std_{path.name}"
    subprocess.run([FSL / "bin/fslreorient2std", path, std], check=True, env=ENV)
    subprocess.run([FSL / "bin/flirt", "-in", std, "-ref", TEMPLATE, "-out", out, "-dof", "12", "-interp", "trilinear"], check=True, env=ENV)


if " " in f"{RAW}{WORK}": sys.exit("FSL cannot read paths with a space: use a link without one (ln -s)")
files = sorted(RAW.glob("IXI*-T1.nii.gz")); print(len(files), "brains found")
with ThreadPoolExecutor(int(os.environ.get("JOBS", 12))) as pool: list(pool.map(align, files))

mask_full = nib.load(MASK).get_fdata() > 0; mask = mask_full[CUT]; print(f"brain mask: {mask.sum() / mask_full.sum():.1%} of it lies inside the cut")
template = nib.load(TEMPLATE).get_fdata()[CUT][mask]; groups = {"home": [], "other_scanner": []}; dropped = []
for f in files:
    v = np.nan_to_num(nib.load(WORK / "aligned" / f.name).get_fdata()[CUT]) * mask; like = np.corrcoef(v[mask], template)[0, 1]
    if like < .40: dropped.append((f.name, round(float(like), 3))); continue          # tilted or shifted head (looked at: below 0.30 visibly tilted, 0.45 fine)
    v = np.clip(v / np.percentile(v[mask], 99.5), 0, 1); groups["other_scanner" if "-IOP-" in f.name else "home"].append((f.name, (v * 255).round().astype(np.uint8)))
order = np.random.default_rng(SEED).permutation(len(groups["home"])); home = [groups["home"][i] for i in order]
parts = {"test": home[:50], "check": home[50:70], "train": home[70:], "other_scanner": groups["other_scanner"]}
np.save(WORK / "mask.npy", mask)
for name, g in parts.items(): np.save(WORK / f"{name}.npy", np.stack([v for _, v in g])); (WORK / f"{name}.txt").write_text("\n".join(n for n, _ in g) + "\n"); print(name, len(g))
print("dropped, not aligned well:", dropped)
