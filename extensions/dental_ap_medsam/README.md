# AP-MedSAM (Tooth-Aware Self-Prompt MedSAM)

This extension now includes the full engineering pipeline for your proposed direction:

- Tooth-aware context modeling (`tooth_head` + external tooth prior)
- Tooth-centered ROI sampling (patch training) and full-image mode
- Coarse lesion proposal + automatic prompt translator (`box + point + mask`)
- Lesion-Scale Adapter (LSA) for small lesion enhancement
- MedSAM decoding with self-prompts
- Boundary refinement head (seg + edge logits)
- Composite loss: seg + proposal + boundary + anatomy + prompt consistency + tooth supervision

## Training

### 1) Default (tooth-centered patch training)

```bash
python extensions/dental_ap_medsam/train_ap_medsam.py \
  --tr_npy_path /path/to/dental_npy \
  --checkpoint work_dir/MedSAM/medsam_vit_b.pth \
  --train_mode patch \
  --patch_size 512 \
  --device cuda:0
```

### 2) Full-image training (ablation)

```bash
python extensions/dental_ap_medsam/train_ap_medsam.py \
  --tr_npy_path /path/to/dental_npy \
  --checkpoint work_dir/MedSAM/medsam_vit_b.pth \
  --train_mode full \
  --device cuda:0
```

## Ablation switches

- `--ablate_tooth_prior`
- `--ablate_self_prompt` (fixed box prompt only)
- `--ablate_lsa`
- `--ablate_anatomy_loss`
- `--ablate_boundary_head`

## Expected data layout

```text
/path/to/dental_npy/
  imgs/
    case001.npy
  gts/
    case001.npy
  tooth_priors/          # optional, defaults to all-ones if missing
    case001.npy
  tooth_boxes/           # optional, shape [N, 4] xyxy per file
    case001.npy
```

- `imgs/*.npy`: `(H, W, 3)` image, normalized `[0,1]` or `[0,255]`.
- `gts/*.npy`: `(H, W)` lesion annotation (non-zero treated as lesion).
- `tooth_priors/*.npy`: `(H, W)` binary tooth mask.
- `tooth_boxes/*.npy`: optional tooth ROI boxes for crop sampling.
