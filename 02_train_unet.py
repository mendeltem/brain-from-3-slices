"""Step 2. The network you know: train a small 3D U-Net to fill the gaps.     python 02_train_unet.py [--force true]"""
from gaplib import *

if (WORK / "unet.pt").exists() and not force(): sys.exit("unet.pt exists, nothing to do (--force true trains again)")
same_every_time()
net = UNet().to(DEVICE); print("numbers to learn:", sum(p.numel() for p in net.parameters()))
curve = train(net, load("train"), steps=6000, rate=1e-3, batch=4, name="U-Net", check=load("check"))
save(net, "unet"); np.savetxt(RESULTS / "02_unet_curve.csv", curve, delimiter=",", header="step,loss,error_3_slices", comments="", fmt="%g")
print(f"Answer: the U-Net is off by {curve[-1][2]:.3f} (grey values 0 to 1) in the gaps of brains it has not seen.")
