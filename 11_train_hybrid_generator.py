"""Step 11. The generator of step 7 left cube edges (step 9). The same training, now with the hybrid network.
    python 11_train_hybrid_generator.py [--force true]"""
from gaplib import *

if (WORK / "hybrid_generator.pt").exists() and not force(): sys.exit("hybrid_generator.pt exists, nothing to do (--force true trains again)")
same_every_time()
net = Hybrid(generator=True).to(DEVICE); print("numbers to learn:", sum(p.numel() for p in net.parameters()))
curve = train_generator(net, load("train"), steps=14000, rate=3e-4, batch=4)
save(net, "hybrid_generator"); np.savetxt(RESULTS / "11_hybrid_generator_curve.csv", curve, delimiter=",", header="step,loss", comments="", fmt="%g")
print("Answer: the second generator is trained. Step 12 measures it.")
