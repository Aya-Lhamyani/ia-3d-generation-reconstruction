"""Code réutilisable du projet 6 : génération 3D (nuages de points) et reconstruction (Gaussian Splatting).

Modules :
  data         lecture ModelNet10, conversion en nuages de points, découpage, augmentation
  models       PointAE (baseline), PointVAE, CVAE (VAE conditionnel)
  metrics      distance de Chamfer, KL, matrice de Chamfer, qualité / MMD / couverture
  train        boucles d'entraînement de l'auto-encodeur et des VAE
  gs_utils     rendu gsplat, évaluation PSNR/SSIM/LPIPS, compression, vitesse, interpolation de caméras
"""
