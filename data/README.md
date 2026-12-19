# Données

Aucune donnée lourde n'est stockée dans ce dépôt : les deux scripts ci-dessous les téléchargent et les préparent. Les fichiers produits sont gardés sur Google Drive (`MyDrive/ia3d/`).

## 1. Génération 3D : ModelNet10

| Élément | Valeur |
|---|---|
| Source | Princeton ModelNet (modelnet.cs.princeton.edu), via la copie Hugging Face `naderalfares/ModelNet10` |
| Catégories | chair, table, bed |
| Format | maillages OFF convertis en nuages de 1 024 points, centrés et normalisés dans la sphère unité |
| Découpage | split officiel train / test ; 10 % du train mis de côté pour la validation (graine 42) |
| Script | `data/prepare_modelnet10.py` |

Deux versions ont été utilisées :

| Version | Notebooks | Entraînement (chair / table / bed) | Test | Fichier |
|---|---|---|---|---|
| v1 | 01, 02, 03 | 400 / 392 / 400 = 1 192 | 100 / 100 / 100 | `modelnet10_3cls_1024.npz` |
| v2 | 04 | 600 / 392 / 515 = 1 507 | 100 / 100 / 100 | `modelnet10_3cls_1024_v2.npz` |

Avec 1 807 objets au total, la version v2 respecte la consigne du sujet (500 à 2 000 objets, 2 à 4 catégories).

```bash
pip install trimesh huggingface_hub
python data/prepare_modelnet10.py --version v1 --out /content/drive/MyDrive/ia3d
python data/prepare_modelnet10.py --version v2 --out /content/drive/MyDrive/ia3d
```

Remarque : l'échantillonnage des points sur la surface (`trimesh.sample`) est aléatoire, donc les nuages régénérés ne sont pas identiques au point près à ceux utilisés dans les notebooks. Le choix des objets, lui, est reproductible (graine 42).

## 2. Reconstruction : CO3Dv2, sous-ensemble single-sequence

| Élément | Valeur |
|---|---|
| Source | Common Objects in 3D v2 (Reizenstein et al., ICCV 2021), sous-ensemble single-sequence (8,9 Go), alternative citée par le sujet |
| Séquence | teddybear / 187_20215_38541 (ours en peluche, objet mat et opaque) |
| Images | 100 images réparties régulièrement sur les 202 de la séquence, réduites de 1906 × 1072 à 1280 × 720 |
| Test | une image sur huit (13 images), mise de côté par gsplat |
| Script | `data/prepare_co3d.py` |

```bash
python data/prepare_co3d.py --download --out /content/drive/MyDrive/ia3d/scene_teddybear/images
```

Ne jamais télécharger CO3Dv2 complet (plusieurs téraoctets).

## 3. Fichiers produits (sur Drive, hors dépôt)

| Fichier | Produit par |
|---|---|
| `ia3d/modelnet10_3cls_1024.npz` | notebook 01 ou `prepare_modelnet10.py --version v1` |
| `ia3d/modelnet10_3cls_1024_v2.npz` | notebook 04 ou `prepare_modelnet10.py --version v2` |
| `ia3d/scene_teddybear/images/` | notebook 05 ou `prepare_co3d.py` |
| `ia3d/scene_teddybear/sparse/0/` | notebook 06 (COLMAP) |
| `ia3d/results_gs/teddy_7k/` | notebook 07 (Gaussian Splatting) |

## 4. Licences

Les licences des données et des outils sont détaillées dans `docs/licences.md`.
