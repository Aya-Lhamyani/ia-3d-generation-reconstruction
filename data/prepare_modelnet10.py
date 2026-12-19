"""Télécharge ModelNet10 et le convertit en nuages de 1 024 points.

Reproduit exactement la préparation des notebooks :
  --version v1 : notebook 01 (400 objets max par catégorie en entraînement)
                 -> modelnet10_3cls_1024.npz, clés "<categorie>_<split>"
  --version v2 : notebook 04 (600 chaises, toutes les tables et tous les lits)
                 -> modelnet10_3cls_1024_v2.npz, clés X_train, y_train, X_test, y_test

Utilisation dans Colab :
  !pip install -q trimesh huggingface_hub
  !python data/prepare_modelnet10.py --version v2 --out /content/drive/MyDrive/ia3d
"""
import argparse
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import trimesh
from huggingface_hub import snapshot_download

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
    """Échantillonne n_points sur la surface, centre et normalise dans la sphère unité."""
    v, f = read_off(path)
    pts = trimesh.Trimesh(vertices=v, faces=f, process=False).sample(n_points)
    pts = pts - pts.mean(axis=0)
    pts = pts / np.linalg.norm(pts, axis=1).max()
    return pts.astype(np.float32)


def list_files(raw_dir):
    files = defaultdict(list)
    for p in Path(raw_dir).rglob("*.off"):
        split, cls = p.parent.name, p.parent.parent.name
        if cls in CATEGORIES and split in ("train", "test"):
            files[(cls, split)].append(p)
    for k, v in sorted(files.items()):
        print(k, len(v))
    return files


def prepare_v1(files, rng, max_train=400):
    data, skipped = {}, 0
    for (cls, split), paths in sorted(files.items()):
        paths = sorted(paths)
        if split == "train":
            paths = [paths[i] for i in rng.permutation(len(paths))[:max_train]]
        clouds = []
        for p in paths:
            try:
                clouds.append(to_points(p))
            except Exception:
                skipped += 1
        data[f"{cls}_{split}"] = np.stack(clouds)
        print(cls, split, data[f"{cls}_{split}"].shape)
    print("Fichiers ignorés :", skipped)
    return data, "modelnet10_3cls_1024.npz"


def prepare_v2(files, rng, max_train=None):
    max_train = max_train or {"chair": 600, "table": None, "bed": None}
    out = {}
    for split in ["train", "test"]:
        X, Y = [], []
        for ci, cls in enumerate(CATEGORIES):
            paths = sorted(files[(cls, split)])
            cap = max_train[cls] if split == "train" else None
            if cap is not None:
                paths = [paths[i] for i in rng.permutation(len(paths))[:cap]]
            for p in paths:
                try:
                    X.append(to_points(p))
                    Y.append(ci)
                except Exception:
                    pass
        out[f"X_{split}"] = np.stack(X)
        out[f"y_{split}"] = np.array(Y)
        print(split, out[f"X_{split}"].shape, np.bincount(out[f"y_{split}"]))
    return out, "modelnet10_3cls_1024_v2.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=["v1", "v2"], default="v2")
    ap.add_argument("--raw", default="/content/data/raw", help="dossier de téléchargement")
    ap.add_argument("--out", default="/content/drive/MyDrive/ia3d", help="dossier de sortie du .npz")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # Copie Hugging Face de ModelNet10 (original : modelnet.cs.princeton.edu).
    # On ne télécharge que les 3 catégories utilisées.
    raw = snapshot_download(
        repo_id="naderalfares/ModelNet10", repo_type="dataset", local_dir=args.raw,
        allow_patterns=[f"*{c}/*" for c in CATEGORIES],
    )
    files = list_files(raw)
    rng = np.random.default_rng(args.seed)
    data, name = prepare_v1(files, rng) if args.version == "v1" else prepare_v2(files, rng)

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, name)
    np.savez_compressed(path, **data)
    print("Sauvegardé :", path, f"({os.path.getsize(path) / 1e6:.1f} Mo)")


if __name__ == "__main__":
    main()
