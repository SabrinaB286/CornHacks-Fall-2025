import argparse, numpy as np, matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("npz")
a = ap.parse_args()

d = np.load(a.npz)
x = d["x"]  # T x F
plt.plot(x[:,:6])  # show first few feature dims
plt.title(a.npz)
plt.xlabel("time"); plt.ylabel("normed feature")
plt.show()
