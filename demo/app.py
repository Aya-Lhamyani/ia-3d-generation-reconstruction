"""Démo interactive du projet 6 (Gradio), à lancer dans Google Colab avec un GPU T4.

Onglet 1 : parcourir la scène reconstruite par Gaussian Splatting, comparer au cliché réel
           le plus proche et choisir le niveau de compression (avec tour automatique).
Onglet 2 : générer une chaise, une table ou un lit avec le VAE conditionnel (nuage de points 3D orientable).

Prérequis (notebooks/08_demo.ipynb, cellules 1 et 2) : Drive monté, scène COLMAP dans /content/scene,
gsplat 1.5.3 et ses exemples dans /content/gsplat, corrections appliquées, CUDA compilé, checkpoint copié.
"""
import os
import sys
import time
import traceback

import gradio as gr
import numpy as np
import plotly.graph_objects as go
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CVAE_WEIGHTS = "/content/drive/MyDrive/ia3d/cvae_beta1e-4.pth"
SCENE_DIR = "/content/scene"
GS_CKPT = "/content/results/teddy_7k/ckpts/ckpt_6999_rank0.pt"
GSPLAT_EXAMPLES = "/content/gsplat/examples"
CATEGORIES = {"Chaise": 0, "Table": 1, "Lit": 2}
LATENT = 128
GRADIO_MAJOR = int(gr.__version__.split(".")[0])
THEME = gr.themes.Soft(primary_hue="blue", neutral_hue="slate")

# Variantes de compression (notebook 07) : (fraction gardée, degré SH, fp16, taille Mo, PSNR test dB)
VARIANTES = {
    "Référence (fp32)":            (1.0, 3, False, 59.0, 33.96),
    "fp16":                        (1.0, 3, True,  29.5, 33.95),
    "SH degré 1 + fp16":           (1.0, 1, True,  11.5, 31.04),
    "70 % + SH1 + fp16":           (0.7, 1, True,   8.1, 30.43),
    "50 % + SH0 + fp16":           (0.5, 0, True,   3.5, 28.07),
}

CSS = """
.gradio-container {max-width: 1250px !important; margin: auto;}
#entete {padding: 18px 22px; border-radius: 14px;
         background: linear-gradient(120deg, #1e3a5f 0%, #3b6ea5 100%); color: white;}
#entete h1 {margin: 0 0 4px 0; font-size: 1.7em; color: white;}
#entete p {margin: 0; opacity: .9; color: white;}
.cartes {display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; margin-top: 6px;}
.carte {border: 1px solid #d0d7e2; border-radius: 10px; padding: 10px 12px; background: #f7f9fc;}
.carte .val {font-size: 1.35em; font-weight: 700; color: #1e3a5f;}
.carte .lib {font-size: .82em; color: #5a6b80;}
.note {font-size: .85em; color: #5a6b80;}
"""


def cartes(items):
    """Petites cartes de mesures (libellé, valeur)."""
    html = "".join(f"<div class='carte'><div class='val'>{v}</div><div class='lib'>{k}</div></div>"
                   for k, v in items)
    return f"<div class='cartes'>{html}</div>"


# ---------------------------------------------------------------- génération 3D (notebook 04)
class CVAE(nn.Module):
    """Même architecture que src/models.py et le notebook 04 (les poids se rechargent tels quels)."""

    def __init__(self, latent=128, n_points=1024, n_cls=3):
        super().__init__()
        self.n_points, self.n_cls = n_points, n_cls
        self.encoder = nn.Sequential(
            nn.Conv1d(3, 64, 1), nn.ReLU(),
            nn.Conv1d(64, 128, 1), nn.ReLU(),
            nn.Conv1d(128, 256, 1), nn.ReLU(),
        )
        self.fc_mu = nn.Linear(256 + n_cls, latent)
        self.fc_logvar = nn.Linear(256 + n_cls, latent)
        self.decoder = nn.Sequential(
            nn.Linear(latent + n_cls, 512), nn.ReLU(),
            nn.Linear(512, 1024), nn.ReLU(),
            nn.Linear(1024, n_points * 3),
        )

    def decode(self, z, y):
        zy = torch.cat([z, F.one_hot(y, self.n_cls).float()], dim=1)
        return self.decoder(zy).view(-1, self.n_points, 3)


def load_cvae(path=CVAE_WEIGHTS):
    model = CVAE(latent=LATENT).to(DEVICE)
    if os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        print("VAE conditionnel chargé :", path)
    else:
        print("ATTENTION : poids introuvables, modèle non entraîné :", path)
    return model.eval()


def point_cloud_figure(pts):
    fig = go.Figure(go.Scatter3d(
        x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="markers",
        marker=dict(size=3, color=pts[:, 2], colorscale="Blues", cmin=-1.2, cmax=1.0, opacity=0.9),
        hoverinfo="skip",
    ))
    fig.update_layout(
        height=560, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="white",
        scene=dict(xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
                   aspectmode="data", camera=dict(eye=dict(x=1.4, y=1.4, z=0.9))),
    )
    return fig


def make_generator(model):
    def generate(categorie, graine):
        g = torch.Generator(device=DEVICE).manual_seed(int(graine))
        y = torch.tensor([CATEGORIES[categorie]], device=DEVICE)
        z = torch.randn(1, LATENT, device=DEVICE, generator=g)
        t0 = time.time()
        with torch.no_grad():
            pts = model.decode(z, y)[0].cpu().numpy()
        ms = 1000 * (time.time() - t0)
        info = cartes([("catégorie", categorie), ("graine", int(graine)),
                       ("points générés", "1 024"), ("temps de génération", f"{ms:.1f} ms")])
        return point_cloud_figure(pts), info
    return generate


# ---------------------------------------------------------------- reconstruction (notebook 07)
def variant(sp, keep=1.0, deg=3, fp16=False):
    """Compression sans réentraînement (élagage par opacité x volume), comme src/gs_utils.py."""
    n = sp["means"].shape[0]
    if keep < 1.0:
        imp = torch.sigmoid(sp["opacities"]) * torch.exp(sp["scales"]).prod(-1)
        idx = imp.topk(int(n * keep)).indices
    else:
        idx = torch.arange(n, device=sp["means"].device)
    out = {k: v[idx] for k, v in sp.items()}
    out["shN"] = out["shN"][:, : (deg + 1) ** 2 - 1].clone()
    if fp16:
        out = {k: v.half() for k, v in out.items()}
    return out


def interp_camera(c0, c1, t):
    M = (1 - t) * c0 + t * c1
    U, _, Vt = torch.linalg.svd(M[:3, :3])
    out = torch.eye(4, dtype=M.dtype)
    out[:3, :3] = U @ Vt
    out[:3, 3] = M[:3, 3]
    return out


def load_scene():
    """Charge les caméras (même normalisation que l'entraînement) et prépare les variantes."""
    from gsplat.rendering import rasterization
    sys.path.insert(0, GSPLAT_EXAMPLES)
    for m in [k for k in sys.modules if k == "datasets" or k.startswith("datasets.")]:
        del sys.modules[m]
    from datasets.colmap import Dataset, Parser

    parser = Parser(data_dir=SCENE_DIR, factor=1, normalize=True, test_every=8)
    trainset = Dataset(parser, split="train")
    items = [trainset[i] for i in range(len(trainset))]
    cams = [torch.as_tensor(it["camtoworld"]).float().cpu() for it in items]
    photos = [np.asarray(it["image"]).astype(np.uint8) for it in items]
    K = torch.as_tensor(items[0]["K"]).float().to(DEVICE)
    h, w = photos[0].shape[:2]

    splats = torch.load(GS_CKPT, map_location=DEVICE)["splats"]
    cache = {}
    for nom, (keep, deg, fp16, _, _) in VARIANTES.items():
        v = variant(splats, keep, deg, fp16)
        cache[nom] = ({k: t.float() for k, t in v.items()}, deg)
    del splats

    def render(sp, cam, deg):
        colors = torch.cat([sp["sh0"], sp["shN"]], 1)
        out, _, _ = rasterization(sp["means"], sp["quats"], torch.exp(sp["scales"]),
                                  torch.sigmoid(sp["opacities"]), colors,
                                  torch.linalg.inv(cam)[None], K[None], w, h, sh_degree=deg)
        return out[0].clamp(0, 1)

    def show(position, nom):
        try:
            position = float(position)
            i = min(int(position), len(cams) - 2)
            cam = interp_camera(cams[i], cams[i + 1], position - i).to(DEVICE)
            sp, deg = cache[nom]
            with torch.no_grad():
                torch.cuda.synchronize(); t0 = time.time()
                img = render(sp, cam, deg)
                torch.cuda.synchronize(); ms = 1000 * (time.time() - t0)
            _, _, _, taille, psnr = VARIANTES[nom]
            info = cartes([
                ("gaussiennes", f"{sp['means'].shape[0]:,}".replace(",", " ")),
                ("taille du modèle", f"{taille:g} Mo".replace(".", ",")),
                ("PSNR sur les vues de test", f"{psnr:.2f} dB".replace(".", ",")),
                ("temps de rendu", f"{ms:.1f} ms ({1000 / ms:.0f} images/s)".replace(".", ",")),
            ])
            photo = photos[round(position)] if round(position) < len(photos) else photos[-1]
            return (img.cpu().numpy() * 255).astype(np.uint8), photo, info
        except Exception as e:
            traceback.print_exc()
            return None, None, f"<p style='color:#b00020'>Erreur de rendu : {e!r}</p>"

    print(len(cams), "points de vue,", w, "x", h)
    return show, len(cams)


# ---------------------------------------------------------------- interface
def build_app(generate, show=None, n_views=0):
    style = dict(theme=THEME, css=CSS) if GRADIO_MAJOR < 6 else {}
    with gr.Blocks(title="Projet 6 : génération et reconstruction 3D", **style) as app:
        gr.HTML("<div id='entete'><h1>Génération et reconstruction 3D</h1>"
                "<p>Projet 6 · IA générative visuelle · Gaussian Splatting (CO3Dv2) "
                "et VAE conditionnel (ModelNet10)</p></div>")

        with gr.Tab("Scène reconstruite"):
            if show is None:
                gr.Markdown("La scène n'est pas chargée : exécuter d'abord les cellules 1 et 2 du notebook 08.")
            else:
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1, min_width=300):
                        pos = gr.Slider(0, n_views - 1, value=0, step=0.25, label="Point de vue (tour de l'ours)")
                        var = gr.Radio(list(VARIANTES), value="Référence (fp32)", label="Niveau de compression")
                        tour = gr.Button("▶ Faire le tour de l'objet", variant="primary")
                        mesures = gr.HTML()
                        gr.HTML("<p class='note'>PSNR mesuré dans le notebook 07 sur 13 vues de test. "
                                "Le temps de rendu est mesuré en direct sur le GPU.</p>")
                    with gr.Column(scale=2):
                        rendu = gr.Image(label="Rendu Gaussian Splatting (nouvelle vue)", type="numpy",
                                         interactive=False, height=360)
                        photo = gr.Image(label="Photo réelle la plus proche (entraînement)", type="numpy",
                                         interactive=False, height=360)

                def tourner(nom):
                    for p in np.arange(0, n_views - 1, 0.5):
                        img, ph, info = show(p, nom)
                        yield float(p), img, ph, info

                outs = [rendu, photo, mesures]
                pos.release(show, [pos, var], outs)
                var.change(show, [pos, var], outs)
                tour.click(tourner, [var], [pos] + outs)
                app.load(show, [pos, var], outs)

        with gr.Tab("Génération de formes"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=1, min_width=300):
                    cat = gr.Radio(list(CATEGORIES), value="Chaise", label="Catégorie")
                    seed = gr.Number(value=0, precision=0, label="Graine aléatoire")
                    with gr.Row():
                        btn = gr.Button("Générer", variant="primary")
                        hasard = gr.Button("🎲 Nouvelle forme")
                    infos = gr.HTML()
                    gr.HTML("<p class='note'>VAE conditionnel entraîné sur 1 507 objets ModelNet10. "
                            "Faire tourner le nuage avec la souris, zoomer avec la molette.</p>")
                with gr.Column(scale=2):
                    plot = gr.Plot(label="Nuage de 1 024 points généré")

            def nouvelle(categorie):
                g = int(np.random.randint(0, 10_000))
                fig, info = generate(categorie, g)
                return g, fig, info

            btn.click(generate, [cat, seed], [plot, infos])
            cat.change(generate, [cat, seed], [plot, infos])
            hasard.click(nouvelle, [cat], [seed, plot, infos])
            app.load(generate, [cat, seed], [plot, infos])
    return app


if __name__ == "__main__":
    generate = make_generator(load_cvae())
    try:
        show, n_views = load_scene()
        _, _, test = show(0, "Référence (fp32)")       # vérifie le rendu avant de lancer l'interface
        print("Test de rendu :", "OK" if "Erreur" not in test else test)
    except Exception as e:                            # la génération reste disponible sans la scène
        traceback.print_exc()
        print("Scène non chargée :", repr(e))
        show, n_views = None, 0
    # Gradio 6 prend le thème et le CSS dans launch(), les versions précédentes dans Blocks()
    style = dict(theme=THEME, css=CSS) if GRADIO_MAJOR >= 6 else {}
    build_app(generate, show, n_views).queue().launch(share=True, show_error=True, debug=False, **style)
