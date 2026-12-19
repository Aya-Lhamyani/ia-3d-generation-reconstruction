"""Boucles d'entraînement (mêmes réglages que les notebooks 02 à 04)."""
import torch
from torch.utils.data import DataLoader, TensorDataset

from .data import rotate_z
from .metrics import chamfer, kl_div


def train_ae(model, X_train, X_val, epochs=100, lr=1e-3, batch_size=32, device="cuda", seed=42, log_every=10):
    torch.manual_seed(seed)
    dl = DataLoader(TensorDataset(torch.as_tensor(X_train)), batch_size=batch_size, shuffle=True)
    Xv = torch.as_tensor(X_val).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = {"train": [], "val": []}
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for (x,) in dl:
            x = x.to(device)
            loss = chamfer(model(x)[0], x)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(x)
        hist["train"].append(tot / len(X_train))
        model.eval()
        with torch.no_grad():
            hist["val"].append(chamfer(model(Xv)[0], Xv).item())
        if log_every and ep % log_every == 0:
            print(f"epoch {ep:3d}  train {hist['train'][-1]:.5f}  val {hist['val'][-1]:.5f}")
    return hist


def train_vae(model, X_train, X_val, y_train=None, y_val=None, epochs=100, beta_max=1e-4, warmup=30,
              lr=1e-3, batch_size=32, augment=False, device="cuda", seed=42, log_every=10):
    """Perte = Chamfer + beta * KL, beta monte linéairement jusqu'à beta_max pendant `warmup` epochs.
    Si y_train est donné, le modèle est conditionnel (CVAE)."""
    torch.manual_seed(seed)
    cond = y_train is not None
    tensors = [torch.as_tensor(X_train)] + ([torch.as_tensor(y_train)] if cond else [])
    dl = DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=True)
    Xv = torch.as_tensor(X_val).to(device)
    yv = torch.as_tensor(y_val).to(device) if cond else None
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = {"train": [], "val": [], "kl": []}
    for ep in range(1, epochs + 1):
        beta = beta_max * min(1.0, ep / warmup)
        model.train()
        tot_cd = tot_kl = 0.0
        for batch in dl:
            x = batch[0].to(device)
            if augment:
                x = rotate_z(x)
            if cond:
                y = batch[1].to(device)
                rec, mu, logvar = model(x, y)
            else:
                rec, mu, logvar = model(x)
            cd, kl = chamfer(rec, x), kl_div(mu, logvar)
            loss = cd + beta * kl
            opt.zero_grad(); loss.backward(); opt.step()
            tot_cd += cd.item() * len(x)
            tot_kl += kl.item() * len(x)
        hist["train"].append(tot_cd / len(X_train))
        hist["kl"].append(tot_kl / len(X_train))
        model.eval()
        with torch.no_grad():
            if cond:
                mu_v, _ = model.encode(Xv, yv)
                hist["val"].append(chamfer(model.decode(mu_v, yv), Xv).item())
            else:
                mu_v, _ = model.encode(Xv)
                hist["val"].append(chamfer(model.decode(mu_v), Xv).item())
        if log_every and ep % log_every == 0:
            print(f"epoch {ep:3d}  train {hist['train'][-1]:.5f}  val {hist['val'][-1]:.5f}  KL {hist['kl'][-1]:.1f}")
    return hist
