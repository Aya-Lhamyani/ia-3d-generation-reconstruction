"""Outils de la partie reconstruction (notebook 07) : rendu gsplat, évaluation, compression, vitesse.

Les fonctions prennent `splats`, le dictionnaire de paramètres du checkpoint gsplat :
means (N, 3), quats (N, 4), scales (N, 3, log), opacities (N, logit), sh0 (N, 1, 3), shN (N, K, 3).
"""
import os
import tempfile
import time

import torch

OPACITE_X_VOLUME = "opacite_x_volume"
OPACITE = "opacite"


def load_splats(ckpt_path, device="cuda"):
    return torch.load(ckpt_path, map_location=device)["splats"]


def render(sp, camtoworld, K, w, h, sh_degree=3):
    """Rend une image (1, h, w, 3) dans [0, 1]."""
    from gsplat.rendering import rasterization
    colors = torch.cat([sp["sh0"], sp["shN"]], 1)
    out, _, _ = rasterization(sp["means"], sp["quats"], torch.exp(sp["scales"]),
                              torch.sigmoid(sp["opacities"]), colors,
                              torch.linalg.inv(camtoworld)[None], K[None], w, h, sh_degree=sh_degree)
    return out.clamp(0, 1)


def evaluate(sp, valset, sh_degree=3, device="cuda"):
    """PSNR, SSIM, LPIPS (AlexNet), temps de rendu moyen et pic mémoire sur les vues de test."""
    from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    psnr = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    lp = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(device)
    ps, ss, ls, ts = [], [], [], []
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        d = valset[0]                                   # rendu d'échauffement
        h, w = d["image"].shape[:2]
        render(sp, d["camtoworld"].to(device), d["K"].to(device), w, h, sh_degree)
        for i in range(len(valset)):
            d = valset[i]
            cam, K = d["camtoworld"].to(device), d["K"].to(device)
            gt = (d["image"].to(device) / 255.0)[None].permute(0, 3, 1, 2)
            h, w = gt.shape[2:]
            torch.cuda.synchronize(); t0 = time.time()
            pr = render(sp, cam, K, w, h, sh_degree).permute(0, 3, 1, 2)
            torch.cuda.synchronize(); ts.append(time.time() - t0)
            ps.append(psnr(pr, gt).item()); ss.append(ssim(pr, gt).item()); ls.append(lp(pr, gt).item())
    m = lambda x: sum(x) / len(x)
    return {"PSNR": m(ps), "SSIM": m(ss), "LPIPS": m(ls),
            "ms/image": 1000 * m(ts), "images/s": 1 / m(ts),
            "pic mémoire (Go)": torch.cuda.max_memory_allocated() / 1024 ** 3,
            "gaussiennes": sp["means"].shape[0]}


def variant(sp, keep=1.0, deg=3, fp16=False, crit=OPACITE_X_VOLUME):
    """Version compressée sans réentraînement :
    - keep : fraction de gaussiennes gardées (les plus importantes selon `crit`) ;
    - deg  : degré des harmoniques sphériques gardé (3, 1 ou 0) ;
    - fp16 : stockage en demi-précision."""
    n = sp["means"].shape[0]
    if keep < 1.0:
        op = torch.sigmoid(sp["opacities"])
        imp = op * torch.exp(sp["scales"]).prod(-1) if crit == OPACITE_X_VOLUME else op
        idx = imp.topk(int(n * keep)).indices
    else:
        idx = torch.arange(n, device=sp["means"].device)
    out = {k: v[idx] for k, v in sp.items()}
    # .clone() : une tranche vide est déjà "contiguë" ; sans copie, torch.save écrirait le tenseur d'origine
    out["shN"] = out["shN"][:, : (deg + 1) ** 2 - 1].clone()
    if fp16:
        out = {k: v.half() for k, v in out.items()}
    return out


def file_size_mb(sp):
    """Taille (Mo) du fichier PyTorch contenant ces paramètres."""
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        path = f.name
    try:
        torch.save(sp, path)
        return os.path.getsize(path) / 1e6
    finally:
        os.remove(path)


def bench(sp, valset, sh_degree=3, n=50, warmup=10, device="cuda"):
    """Temps de rendu médian (ms) sur n rendus de la même vue, après échauffement."""
    d = valset[0]
    cam, K = d["camtoworld"].to(device), d["K"].to(device)
    h, w = d["image"].shape[:2]
    ts = []
    with torch.no_grad():
        for _ in range(warmup):
            render(sp, cam, K, w, h, sh_degree)
        for _ in range(n):
            torch.cuda.synchronize(); t0 = time.time()
            render(sp, cam, K, w, h, sh_degree)
            torch.cuda.synchronize(); ts.append(time.time() - t0)
    ts.sort()
    return 1000 * ts[len(ts) // 2]


def interp_camera(c0, c1, t):
    """Point de vue intermédiaire entre deux caméras (matrices 4x4 camtoworld), t dans [0, 1]."""
    M = (1 - t) * c0 + t * c1
    U, _, Vt = torch.linalg.svd(M[:3, :3])
    out = torch.eye(4, dtype=M.dtype)
    out[:3, :3] = U @ Vt
    out[:3, 3] = M[:3, 3]
    return out
