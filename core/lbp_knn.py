"""Preprocessing, LBP feature extraction and KNN prediction (no CNN, no random output)."""
import cv2, numpy as np

CLASSES = ["wool", "silk", "denim", "cotton", "polyester"]
IMG_SIZE = 200          # resize target (px)
LBP_P, LBP_R = 8, 1     # neighbours and radius
EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def preprocess(bgr, size=IMG_SIZE):
    """Resize -> grayscale. Returns (resized_bgr, gray)."""
    resized = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
    return resized, cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)


PRESETS = {  # konfigurasi fitur yang diuji; pilih TERBAIK dari data VALIDASI (tune_features.py)
    "base":      dict(scales=[(8, 1)], grid=2, sqrt=False, clahe=False),
    "multi_sqrt": dict(scales=[(8, 1), (16, 2)], grid=2, sqrt=True, clahe=False),
    "multi13":   dict(scales=[(8, 1), (8, 3)], grid=2, sqrt=True, clahe=False),
    "multi123":  dict(scales=[(8, 1), (16, 2), (8, 3)], grid=2, sqrt=True, clahe=False),
    "multi1234": dict(scales=[(8, 1), (16, 2), (8, 3), (16, 4)], grid=2, sqrt=True, clahe=False),
    "multi123_g1": dict(scales=[(8, 1), (16, 2), (8, 3)], grid=1, sqrt=True, clahe=False),
    "multi123_g4": dict(scales=[(8, 1), (16, 2), (8, 3)], grid=4, sqrt=True, clahe=False),
    "multi123_s128": dict(scales=[(8, 1), (16, 2), (8, 3)], grid=2, sqrt=True, clahe=False, size=128),
    "multi123_clahe": dict(scales=[(8, 1), (16, 2), (8, 3)], grid=2, sqrt=True, clahe=True),
}
_TABS = {}


def _table(P):
    """Uniform-pattern lookup: each P-bit code -> bin; all non-uniform codes share the last bin."""
    if P not in _TABS:
        t, n = np.full(2 ** P, -1, np.int32), 0
        for c in range(2 ** P):
            rot = ((c << 1) | (c >> (P - 1))) & (2 ** P - 1)
            if bin(c ^ rot).count("1") <= 2:
                t[c] = n; n += 1
        t[t == -1] = n
        _TABS[P] = (t, n + 1)
    return _TABS[P]


def lbp_image(gray, P=LBP_P, R=LBP_R):
    """Circular LBP with bilinear sampling: bit p = 1 if neighbour >= centre. Returns full-size code map."""
    g = gray.astype(np.float32)
    h, w = g.shape
    code = np.zeros((h, w), np.int32)
    for p in range(P):
        a = 2 * np.pi * p / P
        dx, dy = R * np.cos(a), -R * np.sin(a)
        M = np.float32([[1, 0, -dx], [0, 1, -dy]])
        nb = cv2.warpAffine(g, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        code |= (nb >= g).astype(np.int32) << p
    return code


def _hists(lab, nb, grid):
    def hist(a):
        h = np.bincount(a.ravel(), minlength=nb).astype(np.float64)
        return h / max(h.sum(), 1)
    out, (H, W) = [hist(lab)], lab.shape
    for i in range(grid):
        for j in range(grid):
            out.append(hist(lab[i * H // grid:(i + 1) * H // grid, j * W // grid:(j + 1) * W // grid]))
    return out


def extract(bgr, cfg=None):
    """Returns (feature_vector, resized_bgr, gray, lbp_code_of_first_scale)."""
    cfg = cfg or PRESETS["base"]
    resized, gray = preprocess(bgr, cfg.get('size', IMG_SIZE))
    src = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray) if cfg["clahe"] else gray
    m = max(R for _, R in cfg["scales"])
    feats, first = [], None
    for P, R in cfg["scales"]:
        code = lbp_image(src, P, R)[m:-m, m:-m]
        t, nb = _table(P)
        feats += _hists(t[code], nb, cfg["grid"])
        first = code if first is None else first
    f = np.concatenate(feats)
    if cfg["sqrt"]:
        f = np.sqrt(f)   # Euclidean on sqrt-histograms = Hellinger distance
    return f, resized, gray, first


def lbp_visual(code):
    return (code % 256).astype(np.uint8)


def read_image(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def check_image(gray):
    """Heuristic input check: reject blank / near-uniform images."""
    if float(gray.std()) < 6:
        return "Gambar terlalu seragam (hampir tanpa tekstur). Gunakan foto close-up kain."
    return None


def knn_predict(model, feat):
    """Euclidean distance, K nearest neighbours, majority vote (ties -> smaller summed distance)."""
    k, X, y = model["k"], model["X"], model["y"]
    d = np.sqrt(((X - feat) ** 2).sum(axis=1))
    idx = np.argsort(d)[:k]
    labels, dist = y[idx], d[idx]
    votes = {c: int((labels == c).sum()) for c in CLASSES}
    dsum = {c: float(dist[labels == c].sum()) for c in CLASSES}
    pred = sorted(CLASSES, key=lambda c: (-votes[c], dsum[c]))[0]
    return {
        "pred": pred, "k": k, "votes": votes,
        "confidence": votes[pred] / k,                    # vote share, NOT a calibrated probability
        "idx": [int(i) for i in idx], "nearest": float(dist[0]), "mean_dist": float(dist.mean()),
        "mean_dist_pred": float(dist[labels == pred].mean()),
        "similarity": float(1 / (1 + dist[labels == pred].mean())),
        "threshold": float(model["ood_threshold"]), "unknown": bool(dist[0] > model["ood_threshold"]),
        "neighbors": [{"label": str(l), "distance": float(x)} for l, x in zip(labels, dist)],
    }
