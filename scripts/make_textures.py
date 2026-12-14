"""Procedural textures -> assets/textures/. Run: python scripts/make_textures.py"""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
rng = np.random.default_rng(3)

# starfield
H, W = 1080, 1920
img = np.zeros((H, W, 3), dtype=np.float32)
ys, xs = rng.integers(0, H, 3500), rng.integers(0, W, 3500)
img[ys, xs] = rng.uniform(.3, 1, (3500, 1))
img = gaussian_filter(img, sigma=(.8, .8, 0)) * 6
plt.imsave("assets/textures/starfield.png", np.clip(img, 0, 1))

# earth-like equirectangular map
h, w = 512, 1024
noise = sum(gaussian_filter(rng.random((h, w)), s, mode="wrap") * s for s in (60, 30, 15, 6))
noise = (noise - noise.min()) / (noise.max() - noise.min())
land = noise > .52
tex = np.zeros((h, w, 3))
tex[~land] = [.05, .22, .55]
tex[land] = [.18, .45, .2]
lat = np.abs(np.linspace(-1, 1, h))[:, None]
tex[(lat > .88)[:, 0]] = [.92, .95, 1]
plt.imsave("assets/textures/earth_procedural.png", np.clip(tex, 0, 1))
print("textures written")