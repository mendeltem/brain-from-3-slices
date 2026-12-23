"""Step 1. What does a transformer do? One layer of attention with 4 tokens, small enough to check with a pocket calculator.
    python 01_attention_by_hand.py"""
import numpy as np

names = ["seen: left edge", "seen: right edge", "GAP between them", "seen: far away"]
tokens = np.array([[1., 0.], [1., .2], [.9, .1], [0., 1.]])       # 4 tokens, 2 numbers each: similar place, similar numbers
query = key = value = tokens                                      # a real network learns three matrices for this

score = query @ key.T / np.sqrt(2)                                # how well does every question fit every offer?
who = np.exp(4 * score) / np.exp(4 * score).sum(1, keepdims=True) # softmax: every row adds up to 1 (4 = sharper, so you see it)
new = who @ value                                                 # every token becomes a weighted mean of all tokens

print("How much does the GAP listen to each token?")
for n, w in zip(names, who[2]): print(f"  {w:5.1%}  {n}")
assert np.allclose(who.sum(1), 1) and who[2, 3] == who[2].min()
print("Answer: the gap takes its content mostly from tokens that fit to it, wherever they are in the brain. That is attention.")
print("A U-Net reaches a far place only after several layers; here every token reaches every other one in ONE layer.")
