"""Step 3. The same task for a transformer: 1,200 cubes of the brain talk to each other.     python 03_train_transformer.py [--force true]"""
from gaplib import *

if (WORK / "transformer.pt").exists() and not force(): sys.exit("transformer.pt exists, nothing to do (--force true trains again)")
same_every_time()
net = GapTransformer().to(DEVICE); print("numbers to learn:", sum(p.numel() for p in net.parameters()))
curve = train(net, load("train"), steps=12000, rate=3e-4, batch=8, name="transformer", check=load("check"))
save(net, "transformer"); np.savetxt(RESULTS / "03_transformer_curve.csv", curve, delimiter=",", header="step,loss,error_3_slices", comments="", fmt="%g")
print(f"Answer: the transformer is off by {curve[-1][2]:.3f} (grey values 0 to 1) in the gaps of brains it has not seen.")
