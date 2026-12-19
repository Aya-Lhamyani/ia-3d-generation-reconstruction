"""Modèles de génération 3D sur nuages de points (encodeur PointNet simplifié, décodeur entièrement connecté)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _point_encoder(out_dim):
    return nn.Sequential(
        nn.Conv1d(3, 64, 1), nn.ReLU(),
        nn.Conv1d(64, 128, 1), nn.ReLU(),
        nn.Conv1d(128, 256, 1), nn.ReLU(),
        *([nn.Conv1d(256, out_dim, 1)] if out_dim != 256 else []),
    )


def _decoder(in_dim, n_points):
    return nn.Sequential(
        nn.Linear(in_dim, 512), nn.ReLU(),
        nn.Linear(512, 1024), nn.ReLU(),
        nn.Linear(1024, n_points * 3),
    )


class PointAE(nn.Module):
    """Baseline (notebook 02) : auto-encodeur, vecteur latent de taille `latent`."""

    def __init__(self, latent=128, n_points=1024):
        super().__init__()
        self.n_points = n_points
        self.encoder = nn.Sequential(
            nn.Conv1d(3, 64, 1), nn.ReLU(),
            nn.Conv1d(64, 128, 1), nn.ReLU(),
            nn.Conv1d(128, 256, 1), nn.ReLU(),
            nn.Conv1d(256, latent, 1),
        )
        self.decoder = _decoder(latent, n_points)

    def forward(self, x):                                   # x : (B, N, 3)
        z = self.encoder(x.transpose(1, 2)).max(dim=2)[0]   # (B, latent)
        return self.decoder(z).view(-1, self.n_points, 3), z


class PointVAE(nn.Module):
    """VAE (notebook 03)."""

    def __init__(self, latent=128, n_points=1024):
        super().__init__()
        self.n_points = n_points
        self.encoder = _point_encoder(256)
        self.fc_mu = nn.Linear(256, latent)
        self.fc_logvar = nn.Linear(256, latent)
        self.decoder = _decoder(latent, n_points)

    def encode(self, x):
        h = self.encoder(x.transpose(1, 2)).max(dim=2)[0]
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z):
        return self.decoder(z).view(-1, self.n_points, 3)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z), mu, logvar


class CVAE(nn.Module):
    """VAE conditionnel (notebook 04) : la catégorie (one-hot) est donnée à l'encodeur et au décodeur."""

    def __init__(self, latent=128, n_points=1024, n_cls=3):
        super().__init__()
        self.n_points, self.n_cls = n_points, n_cls
        self.encoder = _point_encoder(256)
        self.fc_mu = nn.Linear(256 + n_cls, latent)
        self.fc_logvar = nn.Linear(256 + n_cls, latent)
        self.decoder = _decoder(latent + n_cls, n_points)

    def encode(self, x, y):
        h = self.encoder(x.transpose(1, 2)).max(dim=2)[0]
        h = torch.cat([h, F.one_hot(y, self.n_cls).float()], dim=1)
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z, y):
        zy = torch.cat([z, F.one_hot(y, self.n_cls).float()], dim=1)
        return self.decoder(zy).view(-1, self.n_points, 3)

    def forward(self, x, y):
        mu, logvar = self.encode(x, y)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z, y), mu, logvar

    @torch.no_grad()
    def generate(self, y, latent_dim=128, generator=None):
        """Génère une forme par étiquette de y (tenseur d'entiers) en tirant z dans N(0, I)."""
        z = torch.randn(len(y), latent_dim, device=y.device, generator=generator)
        return self.decode(z, y)
