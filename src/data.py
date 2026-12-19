"""Données de la partie génération : ModelNet10 -> nuages de 1 024 points."""
import numpy as np
import torch

CATEGORIES = ["chair", "table", "bed"]
N_POINTS = 1024


def read_off(path):
    """Lit un fichier OFF, y compris le cas où l'entête est collée ("OFF123 456 0")."""
    with open(path) as f:
        lines = f.read().split("\n")
    first = lines[0].strip()
    if first == "OFF":
        n_v, n_f, _ = map(int, lines[1].split()[:3])
        start = 2
    else:
        n_v, n_f, _ = map(int, first[3:].split()[:3])
        start = 1
    verts = np.array([list(map(float, l.split())) for l in lines[start:start + n_v]])
    faces = [list(map(int, l.split()))[1:4]
             for l in lines[start + n_v:start + n_v + n_f] if l.strip()]
    return verts, np.array(faces)


def to_points(path, n_points=N_POINTS):
    """Échantillonne n_points sur la surface du maillage, centre et normalise dans la sphère unité."""
    import trimesh
    v, f = read_off(path)
    pts = trimesh.Trimesh(vertices=v, faces=f, process=False).sample(n_points)
    pts = pts - pts.mean(axis=0)
    pts = pts / np.linalg.norm(pts, axis=1).max()
    return pts.astype(np.float32)


def split_train_val(X, y=None, val_ratio=0.1, seed=42):
    """Met val_ratio du train de côté pour la validation (le test reste intact)."""
    perm = np.random.default_rng(seed).permutation(len(X))
    n_val = int(len(perm) * val_ratio)
    val, tr = perm[:n_val], perm[n_val:]
    if y is None:
        return X[tr], X[val]
    return X[tr], y[tr], X[val], y[val]


def load_v1(path):
    """Charge modelnet10_3cls_1024.npz (notebooks 01 à 03). Renvoie X_train, X_val, X_test."""
    npz = np.load(path)
    X_all = np.concatenate([npz[f"{c}_train"] for c in CATEGORIES])
    X_test = np.concatenate([npz[f"{c}_test"] for c in CATEGORIES])
    X_train, X_val = split_train_val(X_all)
    return X_train, X_val, X_test


def load_v2(path):
    """Charge modelnet10_3cls_1024_v2.npz (notebook 04). Renvoie (X, y) pour train, val et test."""
    d = np.load(path)
    X_train, y_train, X_val, y_val = split_train_val(d["X_train"], d["y_train"])
    return (X_train, y_train), (X_val, y_val), (d["X_test"], d["y_test"])


def rotate_z(x, max_deg=15):
    """Augmentation : rotation aléatoire de ±max_deg degrés autour de l'axe vertical. x : (B, N, 3)."""
    B = x.shape[0]
    a = (torch.rand(B, device=x.device) * 2 - 1) * max_deg * np.pi / 180
    c, s = torch.cos(a), torch.sin(a)
    R = torch.zeros(B, 3, 3, device=x.device)
    R[:, 0, 0] = c
    R[:, 0, 1] = -s
    R[:, 1, 0] = s
    R[:, 1, 1] = c
    R[:, 2, 2] = 1
    return x @ R.transpose(1, 2)
