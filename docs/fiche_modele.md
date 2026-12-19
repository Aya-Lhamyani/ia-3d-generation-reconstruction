# Fiche des modèles

Le projet produit deux modèles : un générateur de formes 3D (VAE conditionnel) et une reconstruction 3D d'un objet réel (Gaussian Splatting).

## 1. Générateur de formes 3D : VAE conditionnel (CVAE)

| Élément | Description |
|---|---|
| Notebook | `notebooks/04_vae_conditionnel.ipynb` ; code : `src/models.py` (`CVAE`) ; réglages : `configs/cvae.yaml` |
| Tâche | Générer un nuage de 1 024 points représentant une chaise, une table ou un lit |
| Entrée | Une catégorie (0 = chair, 1 = table, 2 = bed) et un vecteur aléatoire de 128 valeurs tiré dans N(0, I) |
| Sortie | Un nuage de 1 024 points (x, y, z), centré, dans la sphère unité |
| Architecture | Encodeur PointNet simplifié (convolutions 1D 3 → 64 → 128 → 256, max-pooling), espace latent de 128 dimensions, décodeur entièrement connecté (512 → 1024 → 3 072) ; la catégorie est donnée en one-hot à l'encodeur et au décodeur |
| Données d'entraînement | ModelNet10, 1 507 objets (600 chaises, 392 tables, 515 lits), dont 10 % pour la validation ; test : 300 objets (100 par catégorie) |
| Entraînement | 150 epochs, Adam (lr 1e-3), lots de 32, perte Chamfer + beta × KL (beta jusqu'à 1e-4 sur 30 epochs), rotations aléatoires de ±15° ; GPU T4 (Colab) |
| Résultats (test) | Chamfer de reconstruction 0,00572 (baseline auto-encodeur : 0,00464 ; VAE simple : 0,00749) ; couverture 33,3 % (chaises 41 %, tables 29 %, lits 26 %) |
| Comparaisons | Baseline auto-encodeur (notebook 02) ; VAE simple avec trois valeurs de beta (notebook 03) : effondrement de l'espace latent à beta = 1e-2 |
| Limites | Formes générées encore diffuses : les détails fins (pieds, barreaux) sont mal rendus. Peu de diversité (couverture d'environ un tiers des objets de test). La distance de Chamfer favorise les formes floues proches de la moyenne : elle doit être lue avec les images. Un seul entraînement par réglage : les écarts de l'ordre de 1 % ne sont pas significatifs |
| Usage prévu | Démonstration pédagogique de la génération 3D ; pas d'usage en production |

## 2. Reconstruction 3D : Gaussian Splatting de l'ours en peluche

| Élément | Description |
|---|---|
| Notebooks | `05_donnees_reconstruction`, `06_colmap`, `07_gaussian_splatting` ; code : `src/gs_utils.py` ; réglages : `configs/colmap.yaml`, `configs/gsplat_teddy_7k.yml`, `configs/compression.yaml` |
| Tâche | Représenter une scène réelle par des gaussiennes 3D colorées et la rendre depuis de nouveaux points de vue |
| Données | CO3Dv2, séquence teddybear / 187_20215_38541 : 100 images 1280 × 720 ; une image sur huit (13) réservée au test |
| Poses de caméra | COLMAP 3.9.1 : 100 images sur 100 placées, 43 995 points 3D, erreur de reprojection moyenne 0,61 px |
| Entraînement | gsplat 1.5.3, stratégie par défaut, 7 000 étapes, harmoniques sphériques de degré 3 ; 18 min sur un GPU T4 ; pic mémoire 0,42 Go (sous la limite de 12 Go) |
| Modèle | 249 954 gaussiennes, 59 Mo en fp32 |
| Résultats (13 vues de test) | PSNR 33,96 dB, SSIM 0,914, LPIPS 0,206 ; rendu à environ 150 images/s sur T4 (médiane de 50 rendus) |
| Compression (sans réentraînement) | fp16 : 29,5 Mo, PSNR 33,95 dB (aucune perte mesurable) ; harmoniques de degré 1 + fp16 : 11,5 Mo, 31,04 dB ; 50 % des gaussiennes + degré 0 + fp16 : 3,5 Mo (×17), 28,07 dB. Tableau complet : `results/compression_gs.csv` |
| Limites | Une seule scène et 13 images de test, issues de la même vidéo que l'entraînement : les résultats ne se généralisent pas à d'autres scènes. La taille est celle du fichier PyTorch des paramètres, pas celle d'un format compressé spécialisé. Les compressions agressives perdent la texture fine de la fourrure ; un réentraînement après compression n'a pas été testé |
| Usage prévu | Démonstration pédagogique : visionneuse et vidéo de la scène reconstruite |
