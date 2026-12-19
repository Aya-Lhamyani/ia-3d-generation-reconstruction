"""Prépare la scène de reconstruction à partir de CO3Dv2 (sous-ensemble single-sequence).

Reproduit le notebook 05 :
  1. téléchargement du sous-ensemble single-sequence (8,9 Go) avec le script officiel ;
  2. choix d'une catégorie (teddybear) et de sa première séquence ;
  3. extraction de 100 images réparties régulièrement sur la séquence ;
  4. réduction à 1 280 px sur le grand côté.

Utilisation dans Colab :
  !python data/prepare_co3d.py --download --out /content/drive/MyDrive/ia3d/scene_teddybear/images
Si les données sont déjà téléchargées, retirer --download.
Ne JAMAIS télécharger CO3Dv2 complet (plusieurs téraoctets).
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image


def download(co3d_root, code_dir="/content/co3d"):
    if not os.path.exists(code_dir):
        subprocess.run(["git", "clone", "-q", "https://github.com/facebookresearch/co3d.git", code_dir], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "requests", "tqdm", "h5py"], check=True)
    os.makedirs(co3d_root, exist_ok=True)
    subprocess.run([sys.executable, "./co3d/download_dataset.py",
                    "--download_folder", co3d_root, "--single_sequence_subset"],
                   cwd=code_dir, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="télécharger le sous-ensemble single-sequence")
    ap.add_argument("--co3d_root", default="/content/co3d_data")
    ap.add_argument("--category", default="teddybear")
    ap.add_argument("--n_frames", type=int, default=100)
    ap.add_argument("--max_side", type=int, default=1280)
    ap.add_argument("--out", default="/content/scene/images")
    args = ap.parse_args()

    if args.download:
        download(args.co3d_root)

    seqs = sorted(glob.glob(f"{args.co3d_root}/*/*/images"))
    print("Séquences trouvées :", len(seqs))
    cands = [s for s in seqs if f"/{args.category}/" in s]
    if not cands:
        sys.exit(f"Aucune séquence pour la catégorie {args.category}")
    src = cands[0]
    files = sorted(glob.glob(f"{src}/*.jpg"))
    idx = np.linspace(0, len(files) - 1, min(args.n_frames, len(files))).astype(int)

    if os.path.exists(args.out):
        shutil.rmtree(args.out)
    os.makedirs(args.out)
    for k, i in enumerate(idx):
        im = Image.open(files[i])
        im.thumbnail((args.max_side, args.max_side))
        im.save(os.path.join(args.out, f"{k:04d}.jpg"), quality=95)
    print(src, "->", len(idx), "images,", Image.open(os.path.join(args.out, "0000.jpg")).size)


if __name__ == "__main__":
    main()
