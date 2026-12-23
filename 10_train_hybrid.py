"""Step 10. Best of both: a U-Net with the transformer in its middle, same task as steps 2 and 3.     python 10_train_hybrid.py [--force true]"""
from gaplib import *

if (WORK / "hybrid.pt").exists() and not force(): sys.exit("hybrid.pt exists, nothing to do (--force true trains again)")
same_every_time()
net = Hybrid().to(DEVICE); print("numbers to learn:", sum(p.numel() for p in net.parameters()))
curve = train(net, load("train"), steps=8000, rate=3e-4, batch=4, name="hybrid", check=load("check"))
save(net, "hybrid"); np.savetxt(RESULTS / "10_hybrid_curve.csv", curve, delimiter=",", header="step,loss,error_3_slices", comments="", fmt="%g")
print(f"Answer: the hybrid is off by {curve[-1][2]:.3f} (grey values 0 to 1) in the gaps of brains it has not seen.")
