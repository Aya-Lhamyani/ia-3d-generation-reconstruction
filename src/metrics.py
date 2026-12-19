"""Mesures de la partie génération."""
import numpy as np
import torch


def chamfer(a, b):
    """Distance de Chamfer (distances au carré, moyennées), moyenne sur le lot. a, b : (B, N, 3)."""
    d = torch.cdist(a, b) ** 2
    return (d.min(2)[0].mean(1) + d.min(1)[0].mean(1)).mean()


def kl_div(mu, logvar):
    """Divergence KL vers N(0, I), moyenne sur le lot."""
    return (-0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)).mean()


def cd_matrix(A, B, device="cuda", chunk=50):
    """Matrice de Chamfer entre chaque forme de A (n, N, 3) et chaque forme de B (m, N, 3)."""
    A = torch.as_tensor(A).to(device)
    B = torch.as_tensor(B).to(device)
    M = torch.zeros(len(A), len(B))
    for i in range(len(A)):
        for j in range(0, len(B), chunk):
            b = B[j:j + chunk]
            d = torch.cdist(A[i:i + 1].expand(len(b), -1, -1), b) ** 2
            M[i, j:j + len(b)] = (d.min(2)[0].mean(1) + d.min(1)[0].mean(1)).cpu()
    return M.numpy()


def generation_metrics(generated, reference, device="cuda"):
    """Qualité (générés -> réf.), MMD (réf. -> générés) et couverture (% de formes de réf. qui sont
    le plus proche voisin d'au moins une forme générée). Plus bas = mieux, sauf la couverture."""
    M = cd_matrix(generated, reference, device=device)
    return {
        "qualite_gen_to_ref": float(M.min(1).mean()),
        "mmd_ref_to_gen": float(M.min(0).mean()),
        "couverture_pct": 100.0 * len(np.unique(M.argmin(0))) / M.shape[1],
    }
