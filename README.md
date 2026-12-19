# Génération et reconstruction 3D

Projet 6 du module **IA générative visuelle** (EMSI Rabat, 2026-2027).

Le projet combine deux approches de la 3D :

1. **Génération** : un VAE conditionnel apprend à créer de nouvelles chaises, tables et lits sous forme de nuages de points (ModelNet10).
2. **Reconstruction** : un objet réel (un ours en peluche, CO3Dv2) est reconstruit en 3D à partir de 100 images, avec COLMAP puis le Gaussian Splatting, puis le modèle est compressé et sa vitesse mesurée.

Les deux parties partagent la même représentation de base : le nuage de points, que la génération apprend à créer et dont la reconstruction part (nuage COLMAP de 43 995 points).

Tout tourne sur un GPU T4 de Google Colab, bien en dessous de la limite de 12 Go de mémoire (pic de 0,42 Go).

## Résultats principaux

### Génération 3D (ModelNet10, 3 catégories, 1 024 points par objet)

| Modèle | Notebook | Chamfer de reconstruction (test) | Couverture des formes de test |
|---|---|---|---|
| Auto-encodeur (baseline) | 02 | 0,00464 | – (ne génère pas) |
| VAE, beta = 1e-4 | 03 | 0,00749 | 31,3 % |
| VAE conditionnel + augmentation | 04 | 0,00572 | 33,3 % (chaises 41 %, tables 29 %, lits 26 %) |

La comparaison de trois valeurs de beta montre un effondrement de l'espace latent dès beta = 1e-3 (`results/comparaison_beta.csv`). Le conditionnement par catégorie rend les formes nettement plus lisibles, même si elles restent diffuses.

![Formes générées par le VAE conditionnel](results/generations_cvae.png)

### Reconstruction (CO3Dv2, ours en peluche, 100 images 1280 × 720)

| Étape | Résultat |
|---|---|
| COLMAP | 100 images sur 100 placées, 43 995 points 3D, erreur de reprojection 0,61 px |
| Gaussian Splatting (gsplat, 7 000 étapes, 18 min sur T4) | PSNR 33,96 dB, SSIM 0,914, LPIPS 0,206 sur 13 vues de test |
| Modèle | 249 954 gaussiennes, 59 Mo, environ 150 images/s |

![Photo réelle (gauche) et rendu (droite)](results/comparaison_gs_7k.png)

### Compression (sans réentraînement)

| Variante | Taille | PSNR (dB) | Images/s |
|---|---|---|---|
| Référence (fp32) | 59,0 Mo | 33,96 | 157 |
| fp16 | 29,5 Mo (÷2) | 33,95 | 158 |
| SH degré 1 + fp16 | 11,5 Mo (÷5) | 31,04 | 184 |
| 70 % des gaussiennes + SH1 + fp16 | 8,1 Mo (÷7) | 30,43 | 213 |
| 50 % des gaussiennes + SH0 + fp16 | 3,5 Mo (÷17) | 28,07 | 242 |

Le passage en fp16 divise la taille par 2 sans perte mesurable. Tableau complet des 12 variantes : `results/compression_gs.csv`.

![Compromis taille / qualité](results/compression_psnr_taille.png)

## Démo

- **Application interactive** (`demo/app.py`, Gradio) : parcourir la scène reconstruite en choisissant le niveau de compression, avec la photo réelle la plus proche et les mesures en direct ; générer une chaise, une table ou un lit et le faire tourner à la souris. Elle se lance dans Colab avec `notebooks/08_demo.ipynb` et donne un lien public temporaire.
- **Vidéo** (`demo/traj_6999.mp4`) : un tour complet de la scène reconstruite.

![Démo : scène reconstruite](demo/capture_scene.png)

## Structure du dépôt

| Dossier | Contenu |
|---|---|
| `notebooks/` | 01 données ModelNet10 · 02 baseline · 03 VAE · 04 VAE conditionnel · 05 données CO3Dv2 · 06 COLMAP · 07 Gaussian Splatting, évaluation et compression · 08 démo |
| `src/` | Code réutilisable : données, modèles, métriques, entraînement, outils Gaussian Splatting |
| `configs/` | Paramètres de chaque expérience |
| `data/` | Fiche des données et scripts de téléchargement (aucune donnée lourde) |
| `results/` | Figures et tableaux |
| `demo/` | Application Gradio, captures et vidéo |
| `report/` | Rapport final |
| `docs/` | Licences, fiche des modèles, réflexion éthique |

## Installation et lancement

Tous les notebooks s'exécutent dans **Google Colab avec un GPU T4** et enregistrent leurs résultats sur Google Drive (`MyDrive/ia3d/`). Les modèles et les données ne sont pas dans le dépôt.

Ordre d'exécution :

1. `01_donnees` puis `02`, `03`, `04` : génération 3D (quelques minutes chacun).
2. `05_donnees_reconstruction` : téléchargement de CO3Dv2 single-sequence (8,9 Go) et extraction de 100 images.
3. `06_colmap` : poses de caméra (environ 20 min sur CPU).
4. `07_gaussian_splatting` : entraînement (18 min), évaluation et compression. Installation : `gsplat==1.5.3` et les exemples de la même version.
5. `08_demo` : lancement de l'application (compilation CUDA d'environ 15 min au premier lancement).

Les données se préparent aussi en ligne de commande :

```bash
pip install trimesh huggingface_hub
python data/prepare_modelnet10.py --version v2 --out /content/drive/MyDrive/ia3d
python data/prepare_co3d.py --download --out /content/drive/MyDrive/ia3d/scene_teddybear/images
```

Remarque : les notebooks 07 et 08 contiennent deux corrections de compatibilité pour Colab (conflit entre le dossier `datasets` de gsplat et la bibliothèque Hugging Face, et `pycolmap` avec NumPy 2), expliquées en commentaire. Les sorties du notebook 07 viennent de deux sessions Colab : la cellule « Restauration de la session » permet de reprendre après une coupure sans réentraîner.

## Limites

- Les formes générées restent diffuses : décodeur simple et 1 507 objets d'entraînement.
- La distance de Chamfer favorise les formes floues : les mesures de génération se lisent avec les images.
- Un seul entraînement par réglage : les écarts de l'ordre de 1 % ne sont pas significatifs.
- La reconstruction porte sur une seule scène, avec 13 vues de test issues de la même vidéo.
- La compression est faite sans réentraînement ; un court réentraînement récupérerait probablement de la qualité.

## Données et licences

ModelNet10 (Wu et al., CVPR 2015) et CO3Dv2 (Reizenstein et al., ICCV 2021), utilisés à des fins universitaires non commerciales. Détails : `data/README.md` et `docs/licences.md`. Code du dépôt sous licence MIT.
