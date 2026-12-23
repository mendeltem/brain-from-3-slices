"""Step 6. Fine-tuning: the network has never seen pictures of the third hospital (another scanner). Teach it with 20 brains,
once with all numbers free, once with LoRA (the big network frozen, thin detours learn), and measure on the other brains.
    python 06_finetune_other_scanner.py"""
import json
from gaplib import *

same_every_time(); brains = load("other_scanner"); few, rest = brains[:20], brains[20:]; seen = fixed_slices(3); result = {}
def note(name, net):
    e = gap_error(net, rest, seen); free = sum(p.numel() for p in net.parameters() if p.requires_grad); result[name] = {"error": round(e.mean().item(), 4), "numbers trained": free}; print(name, result[name], flush=True); return e
net = restore(GapTransformer(), "transformer"); net.requires_grad_(False); before = note("before", net)
net = restore(GapTransformer(), "transformer"); train(net, few, steps=600, rate=5e-5, name="full fine-tuning"); full = note("full fine-tuning", net)
same_every_time(); net = add_lora(restore(GapTransformer(), "transformer")).to(DEVICE); train(net, few, steps=600, rate=1e-3, name="LoRA"); lora = note("LoRA", net)
result["brains"] = {"for fine-tuning": len(few), "for measuring": len(rest), "better after full": int((full < before).sum()), "better after LoRA": int((lora < before).sum())}
json.dump(result, open(RESULTS / "06_finetune.json", "w"), indent=1); print(result["brains"])
print(f"Answer: error {result['before']['error']} before, {result['full fine-tuning']['error']} after full fine-tuning, {result['LoRA']['error']} with LoRA, which trained only {result['LoRA']['numbers trained'] / result['full fine-tuning']['numbers trained']:.1%} of the numbers.")
