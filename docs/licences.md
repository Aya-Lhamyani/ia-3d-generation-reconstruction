# Licences

## Code de ce dépôt

Le code des notebooks et du dossier `src/` est sous licence **MIT** (fichier `LICENSE` à la racine).

## Données

| Données | Usage dans le projet | Licence et conditions | Référence à citer |
|---|---|---|---|
| **ModelNet10** (Princeton) | Génération 3D : 3 catégories (chair, table, bed), converties en nuages de points | Aucune licence explicite sur le site du projet. Les modèles CAD ont été collectés sur le web et appartiennent à leurs auteurs : utilisation limitée à la recherche et à l'enseignement, sans redistribution. Le dépôt ne contient aucun modèle ModelNet, seulement un script qui le télécharge | Wu et al., *3D ShapeNets: A Deep Representation for Volumetric Shapes*, CVPR 2015 |
| Copie Hugging Face `naderalfares/ModelNet10` | Source de téléchargement de ModelNet10 | Miroir des fichiers d'origine ; les conditions de ModelNet s'appliquent | – |
| **CO3Dv2**, sous-ensemble single-sequence (Meta AI) | Reconstruction : 100 images de la séquence teddybear / 187_20215_38541 | Le code de CO3D est publié sous **CC BY-NC 4.0** (usage non commercial). La page du dépôt officiel ne précise pas de licence distincte pour les données : elles sont traitées ici avec la même restriction non commerciale. Le dépôt ne contient aucune image CO3D | Reizenstein et al., *Common Objects in 3D: Large-Scale Learning and Evaluation of Real-life 3D Category Reconstruction*, ICCV 2021 |

## Outils et bibliothèques

| Outil | Rôle | Licence |
|---|---|---|
| gsplat 1.5.3 (nerfstudio-project) | Entraînement et rendu du Gaussian Splatting | Apache 2.0 |
| COLMAP 3.9.1 | Poses de caméra et nuage de points initial | BSD (nouvelle licence BSD) |
| PyTorch | Modèles de génération, rendu | BSD |
| torchmetrics, LPIPS | PSNR, SSIM, LPIPS | Apache 2.0 (torchmetrics), BSD 2 clauses (LPIPS) |
| trimesh | Échantillonnage des nuages de points | MIT |
| Méthode 3D Gaussian Splatting | Méthode reproduite par gsplat | Kerbl et al., *3D Gaussian Splatting for Real-Time Radiance Field Rendering*, SIGGRAPH 2023 |

## Conséquence pour ce projet

Le projet est un travail universitaire non commercial, ce qui respecte les conditions de ModelNet et de CO3D. Les modèles entraînés (poids du VAE conditionnel, modèle Gaussian Splatting de l'ours) dérivent de ces données : ils ne sont pas publiés dans le dépôt et ne doivent pas être utilisés à des fins commerciales.
