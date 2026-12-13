"""Generates a SYNTHETIC texture dataset only to test that the pipeline runs end-to-end.
It is NOT real fabric: replace with real photos in raw_dataset/ for any real/academic use."""
import cv2, numpy as np
from pathlib import Path
rng = np.random.default_rng(1)
N, S = 60, 256

def tint(g):
    col = rng.uniform(40, 255, 3)
    return np.clip(g[..., None] / 255.0 * col, 0, 255).astype(np.uint8)

def make(cls):
    y, x = np.mgrid[0:S, 0:S].astype(np.float32)
    sc = rng.uniform(0.8, 1.3)
    if cls == "wool":
        g = rng.normal(128, 45, (S, S)).astype(np.float32)
        g = cv2.GaussianBlur(g, (0, 0), 1.5)
        for _ in range(500):
            p = rng.integers(0, S, 2); a = rng.uniform(0, 6.28); L = rng.integers(8, 25)
            cv2.line(g, tuple(map(int, p)), (int(p[0] + L * np.cos(a)), int(p[1] + L * np.sin(a))), float(rng.uniform(60, 220)), 1)
    elif cls == "silk":
        g = 130 + 50 * np.sin((x * 0.02 + y * 0.01) * sc) + rng.normal(0, 3, (S, S))
    elif cls == "denim":
        f = rng.uniform(0.35, 0.5) * sc
        g = 128 + 55 * np.sin((x + y) * f) + rng.normal(0, 14, (S, S))
    elif cls == "cotton":
        f = rng.uniform(0.5, 0.8) * sc
        g = 135 + 28 * np.sin(x * f) * np.sin(y * f) + rng.normal(0, 14, (S, S))
    else:  # polyester: fine regular knit-like pattern
        f = rng.uniform(0.9, 1.2)
        g = 135 + 22 * np.sin(x * f) + 22 * np.sin(y * f * 1.1) + rng.normal(0, 4, (S, S))
    g = np.clip(g * rng.uniform(0.7, 1.15), 0, 255).astype(np.float32)
    m = cv2.getRotationMatrix2D((S / 2, S / 2), rng.uniform(-12, 12), rng.uniform(1.0, 1.15))
    return cv2.warpAffine(tint(g), m, (S, S), borderMode=cv2.BORDER_REFLECT)

for c in ["wool", "silk", "denim", "cotton", "polyester"]:
    d = Path("raw_dataset") / c; d.mkdir(parents=True, exist_ok=True)
    for i in range(N): cv2.imwrite(str(d / f"demo_{i:03d}.png"), make(c))
print("Dataset SINTETIS dibuat di raw_dataset/. Lanjut: python prepare_dataset.py && python train.py --source synthetic")
