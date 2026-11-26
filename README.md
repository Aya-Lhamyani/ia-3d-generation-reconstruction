# Génération 3D et reconstruction par Gaussian Splatting

Projet d'IA générative visuelle (sujet 6 : *Génération et reconstruction 3D*)
**Auteure :** Aya Lhamyani, EMSI Rabat, 5e année, option IA et Data Science

Le projet comporte deux parties qui se complètent :

1. **Génération 3D** : générer de nouvelles formes simples (chaises, tables, lits) sous forme de nuages de points, avec un auto-encodeur, un VAE et un VAE conditionnel.
2. **Reconstruction 3D** : reconstruire un objet réel à partir d'images (COLMAP puis Gaussian Splatting avec `gsplat`), puis **réduire la taille du modèle et mesurer sa vitesse de rendu**.

Tout fonctionne sur **Google Colab (GPU T4)**. Le pic de mémoire allouée par PyTorch est de 0,42 Go à l'entraînement du Gaussian Splatting et de 0,33 Go au rendu, bien en dessous des 12 Go de VRAM autorisés (mesure PyTorch, inférieure à la mémoire totale réservée par le GPU).

---

## Résultats principaux

### Reconstruction : Gaussian Splatting sur l'ours en peluche (CO3Dv2)

Modèle de référence entraîné 7 000 étapes (18 min sur T4), évalué sur 13 images de test mises de côté (une image sur huit) :

| PSNR | SSIM | LPIPS | Gaussiennes | Taille | Rendu |
|---|---|---|---|---|---|
| 33,96 dB | 0,914 | 0,206 | 249 954 | 59 Mo | environ 6,4 ms/image (157 images/s) |

![Photo réelle (colonne de gauche) et rendu (colonne de droite)](results/comparaison_gs_7k.png)

### Compression du modèle (sans réentraînement)

Trois leviers testés seuls et combinés : demi-précision (fp16), réduction des harmoniques sphériques (SH, couleur dépendant de la vue) et élagage des gaussiennes les moins visibles (critère « opacité × volume »).

| Variante | Taille | Réduction | PSNR | SSIM | LPIPS | Images/s |
|---|---|---|---|---|---|---|
| Référence (fp32, SH3) | 59,0 Mo | ×1 | 33,96 | 0,914 | 0,206 | 157 |
| **fp16 seul** | **29,5 Mo** | **×2** | **33,95** | 0,914 | 0,206 | 158 |
| SH degré 1 + fp16 | 11,5 Mo | ×5 | 31,04 | 0,900 | 0,224 | 184 |
| 70 % des gaussiennes + SH1 + fp16 | 8,1 Mo | ×7 | 30,43 | 0,891 | 0,235 | 213 |
| SH degré 0 + fp16 | 7,0 Mo | ×8 | 30,06 | 0,895 | 0,234 | 181 |
| 50 % + SH1 + fp16 | 5,8 Mo | ×10 | 28,51 | 0,862 | 0,270 | 238 |
| 50 % + SH0 + fp16 | 3,5 Mo | ×17 | 28,07 | 0,858 | 0,277 | 242 |

Le tableau complet (12 variantes) est dans [`results/compression_gs.csv`](results/compression_gs.csv).

**Conclusions :**

- Le **fp16 divise la taille par 2 sans perte mesurable** (-0,01 dB) : c'est le meilleur compromis.
- Réduire les harmoniques sphériques est efficace (×5 à ×8) pour une perte de 3 à 4 dB.
- **L'élagage seul est le levier le moins efficace** : à taille égale (29,5 Mo), le fp16 donne 33,95 dB contre 29,48 dB pour un élagage à 50 %. L'élagage sert surtout à accélérer le rendu.
- Le critère « opacité × volume » est meilleur que l'opacité seule (+2,9 dB à 50 % d'élagage).
- Toutes les variantes dépassent 150 images par seconde sur T4 ; les écarts de vitesse inférieurs à environ 10 % sont du bruit de mesure.

![Taille du modèle et PSNR](results/compression_psnr_taille.png)

![Comparaison visuelle des variantes](results/comparaison_visuelle_compression.png)

![Zoom sur l'ours et carte d'erreur](results/zoom_erreur_compression.png)

Sur le zoom (une seule image de test), l'erreur moyenne est de 0,012 pour la référence et pour le fp16 (cartes identiques), 0,021 pour « 70 % + SH1 + fp16 » et 0,031 pour « 50 % + SH0 + fp16 » : la dégradation apparaît d'abord sur la texture fine de la fourrure.

### Génération 3D : nuages de points de 1 024 points (ModelNet10)

Trois catégories (chair, table, bed), nuages normalisés dans la sphère unité. Mesures sur 300 objets de test (100 par catégorie). Le Chamfer est une distance au carré moyennée ; la **couverture** est la part des objets de test qui sont le plus proche voisin d'au moins une forme générée (environ 200 formes générées).

| Modèle | Chamfer de reconstruction (test) | Couverture | Remarque |
|---|---|---|---|
| Auto-encodeur (baseline) | **0,00464** | n.a. | reconstruit, ne génère pas de nouvelles formes |
| VAE, beta max = 1e-4 | 0,00749 | 31,3 % | formes générées diffuses |
| VAE, beta max = 1e-3 | 0,01703 | 29 % | formes presque identiques |
| VAE, beta max = 1e-2 | 0,02417 | 29 % | **effondrement de l'espace latent** (KL ≈ 0,001) |
| VAE conditionnel (catégorie donnée), 150 epochs | 0,00572 | 33,3 % (chaises 41 %, tables 29 %, lits 26 %) | formes lisibles par catégorie |

Observations : plus le poids du terme KL augmente, plus l'espace latent s'effondre ; une gaussienne ajustée sur l'espace latent n'améliore pas la génération ; le conditionnement par catégorie améliore visiblement la lisibilité des formes générées, mais pas les mesures de génération (le Chamfer favorise les formes floues).

![Formes générées par catégorie (VAE conditionnel)](results/generations_cvae.png)

---

## Démo

- **Vidéo :** [`demo/traj_6999.mp4`](demo/traj_6999.mp4), parcours de la scène reconstruite (89 images).
- **Démo interactive :** à la fin du [notebook 07](notebooks/07_gaussian_splatting.ipynb), un curseur permet de se déplacer autour de l'ours (vues intermédiaires entre deux photos) et un menu choisit le niveau de compression. Elle fonctionne dans Colab seulement : GitHub n'affiche pas les widgets. Capture : [`demo/demo_capture.png`](demo/demo_capture.png).

---

## Données

| Partie | Jeu de données | Détail |
|---|---|---|
| Génération | ModelNet10 (Princeton) | 3 catégories (chair, table, bed), 1 024 points par objet |
| Reconstruction | CO3Dv2, sous-ensemble *single-sequence* | séquence `teddybear/187_20215_38541`, 100 images réparties sur les 202 de la séquence, 1280 × 720 |

Le jeu CO3Dv2 est l'alternative citée dans l'énoncé du projet, à la place de photographies personnelles. Détails, sources et licences : [`data/README.md`](data/README.md) et [`docs/`](docs/).

---

## Structure du dépôt

```
notebooks/   notebooks numérotés (voir ci-dessous)
src/         code réutilisable
configs/     paramètres des expériences
data/        fiche des données (sans données lourdes)
results/     figures, tableaux et exemples générés
demo/        vidéo et capture de la démo
report/      rapport final
docs/        licences, fiche du modèle, réflexion éthique
```

| Notebook | Contenu |
|---|---|
| `01_donnees.ipynb` | préparation de ModelNet10 (nuages de points) |
| `02_baseline_autoencodeur.ipynb` | auto-encodeur de nuages de points (baseline) |
| `03_vae.ipynb` | VAE, comparaison de beta, évaluation de la génération |
| `04_vae_conditionnel.ipynb` | VAE conditionnel, plus de données, augmentation |
| `05_donnees_reconstruction.ipynb` | extraction de 100 images CO3Dv2 |
| `06_colmap.ipynb` | poses de caméra et points 3D avec COLMAP |
| `07_gaussian_splatting.ipynb` | Gaussian Splatting (gsplat), compression, vitesse, démo |

**COLMAP :** une caméra partagée (modèle SIMPLE_RADIAL), mise en correspondance séquentielle ; 100 images sur 100 enregistrées, 43 995 points 3D, erreur de reprojection moyenne de 0,61 px.

---

## Installation et lancement

Aucune installation locale : tout s'exécute sur **Google Colab** avec un GPU T4. Chaque notebook se lance dans Colab (**Fichier > Ouvrir le notebook > GitHub**), avec Google Drive monté : les résultats intermédiaires sont enregistrés dans `MyDrive/ia3d/`.

Ordre d'exécution :

1. **Génération :** `01` puis `02`, `03`, `04` (le 01 crée `MyDrive/ia3d/modelnet10_3cls_1024.npz`).
2. **Reconstruction :** `05` (crée `MyDrive/ia3d/scene_teddybear/images`), puis `06` (COLMAP), puis `07`.

Points à connaître pour le notebook 07 :

- La première exécution compile le code CUDA de `gsplat` (environ 15 minutes, une fois par session).
- Il utilise `gsplat` 1.5.3 et les exemples de la même version. Deux corrections sont nécessaires dans l'environnement Colab (conflit de nom avec la bibliothèque `datasets`, incompatibilité de `pycolmap` avec NumPy 2) ; elles sont intégrées dans le notebook.
- Les sorties viennent de **deux sessions Colab** : installation et entraînement dans la première, évaluation, compression et démo dans la seconde, après restauration depuis Drive (cellule « Restauration de la session »).

---

## Limites

- **Une seule scène** (un objet) et **13 images de test** : les conclusions ne se généralisent pas telles quelles.
- Entraînement de **7 000 étapes** seulement (18 min) ; l'entraînement standard est de 30 000 étapes.
- La compression se fait **sans réentraînement** : un réentraînement court après élagage récupérerait probablement une partie de la qualité perdue (non testé).
- La taille indiquée est celle du fichier PyTorch des paramètres ; un format spécialisé pourrait compresser davantage.
- Génération 3D : les formes restent diffuses (décodeur simple, environ 1 500 objets d'entraînement) ; chaque réglage n'a été entraîné qu'une fois (variation d'environ 1 % entre deux entraînements identiques).

## Références

- Kerbl et al., *3D Gaussian Splatting for Real-Time Radiance Field Rendering*, 2023.
- Ye et al., *gsplat: An Open-Source Library for Gaussian Splatting* (nerfstudio-project).
- Reizenstein et al., *Common Objects in 3D*, ICCV 2021.
- Wu et al., *3D ShapeNets: A Deep Representation for Volumetric Shapes* (ModelNet), CVPR 2015.
- Schönberger et Frahm, *Structure-from-Motion Revisited* (COLMAP), CVPR 2016.
