# src : code réutilisable

Les notebooks contiennent les expériences ; ce dossier regroupe les fonctions qu'ils utilisent, sans dépendance à Colab.

| Module | Contenu | Notebooks d'origine |
|---|---|---|
| `data.py` | `read_off`, `to_points`, `load_v1`, `load_v2`, `split_train_val`, `rotate_z` | 01, 04 |
| `models.py` | `PointAE`, `PointVAE`, `CVAE` (mêmes architectures : les poids `.pth` se rechargent tels quels) | 02, 03, 04 |
| `metrics.py` | `chamfer`, `kl_div`, `cd_matrix`, `generation_metrics` | 02, 03, 04 |
| `train.py` | `train_ae`, `train_vae` (VAE et VAE conditionnel, avec montée progressive de beta) | 02, 03, 04 |
| `gs_utils.py` | `load_splats`, `render`, `evaluate`, `variant`, `file_size_mb`, `bench`, `interp_camera` | 07 |

## Exemple (Colab, dépôt cloné dans /content/ia3d)

```python
import sys, torch
sys.path.insert(0, "/content/ia3d")
from src.models import CVAE

model = CVAE(latent=128).cuda()
model.load_state_dict(torch.load("/content/drive/MyDrive/ia3d/cvae_beta1e-4.pth"))
model.eval()
chaises = model.generate(torch.zeros(4, dtype=torch.long, device="cuda"))   # 0 = chair, 1 = table, 2 = bed
```

`gs_utils.py` a besoin de `gsplat` et `torchmetrics` (installation : voir le notebook 07).
