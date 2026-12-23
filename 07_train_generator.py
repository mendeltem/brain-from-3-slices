"""Step 7. Detail. The network of step 3 answers with a mean, and a mean is blurred. A generator starts from noise and walks to
ONE possible brain. Do it 8 times: where the 8 brains differ, the slices do not decide.     python 07_train_generator.py [--force true]"""
from gaplib import *

if (WORK / "generator.pt").exists() and not force(): sys.exit("generator.pt exists, nothing to do (--force true trains again)")
same_every_time()
net = GapGenerator().to(DEVICE); print("numbers to learn:", sum(p.numel() for p in net.parameters()))
curve = train_generator(net, load("train"), steps=10000, rate=3e-4)
save(net, "generator"); np.savetxt(RESULTS / "07_generator_curve.csv", curve, delimiter=",", header="step,loss", comments="", fmt="%g")
print("Answer: the generator is trained. Step 8 measures whether sharper also means more correct.")
