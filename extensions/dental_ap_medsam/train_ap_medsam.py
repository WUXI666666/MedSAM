"""Train AP-MedSAM with tooth-centered crop and full-vs-patch ablations.

Data layout under --tr_npy_path:
  imgs/*.npy
  gts/*.npy
  tooth_priors/*.npy          (optional, fallback to ones)
  tooth_boxes/*.npy           (optional [N,4] xyxy; if absent inferred from tooth prior)
"""

import argparse
import glob
import os
import random
from datetime import datetime
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from segment_anything import sam_model_registry

from extensions.dental_ap_medsam.modeling import APMedSAM
from extensions.dental_ap_medsam.losses import APMedSAMLoss

join = os.path.join


class ToothROISampler:
    def __init__(self, patch_size=512, jitter=0.15):
        self.patch_size = patch_size
        self.jitter = jitter

    def _infer_box_from_tooth_prior(self, tooth_prior: np.ndarray, image_shape: Tuple[int, int]):
        ys, xs = np.where(tooth_prior > 0)
        h, w = image_shape
        if len(xs) == 0:
            return np.array([0, 0, w - 1, h - 1], dtype=np.int32)
        return np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.int32)

    def sample_patch(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        tooth_prior: np.ndarray,
        tooth_boxes: np.ndarray = None,
    ) -> Dict[str, np.ndarray]:
        h, w = mask.shape
        if tooth_boxes is None or len(tooth_boxes) == 0:
            tooth_boxes = np.array([self._infer_box_from_tooth_prior(tooth_prior, (h, w))])

        box = tooth_boxes[random.randint(0, len(tooth_boxes) - 1)].astype(np.float32)
        x1, y1, x2, y2 = box
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        bw = max(16.0, x2 - x1)
        bh = max(16.0, y2 - y1)

        cx += np.random.uniform(-self.jitter, self.jitter) * bw
        cy += np.random.uniform(-self.jitter, self.jitter) * bh
        crop_size = max(self.patch_size, int(max(bw, bh) * (1.5 + self.jitter)))

        x1c = int(max(0, cx - crop_size / 2))
        y1c = int(max(0, cy - crop_size / 2))
        x2c = int(min(w, x1c + crop_size))
        y2c = int(min(h, y1c + crop_size))

        x1c = max(0, x2c - crop_size)
        y1c = max(0, y2c - crop_size)

        image_crop = image[y1c:y2c, x1c:x2c]
        mask_crop = mask[y1c:y2c, x1c:x2c]
        tooth_crop = tooth_prior[y1c:y2c, x1c:x2c]

        return {
            "image": image_crop,
            "mask": mask_crop,
            "tooth_prior": tooth_crop,
            "roi_box": np.array([x1c, y1c, x2c, y2c], dtype=np.int32),
        }


def resize_to_square(image: np.ndarray, size: int, is_mask: bool):
    t = torch.from_numpy(image)
    if image.ndim == 2:
        t = t.unsqueeze(0).unsqueeze(0).float()
    elif image.ndim == 3 and image.shape[-1] == 3:
        t = t.permute(2, 0, 1).unsqueeze(0).float()
    else:
        raise ValueError(f"Unexpected shape for resize: {image.shape}")

    mode = "nearest" if is_mask else "bilinear"
    out = F.interpolate(t, size=(size, size), mode=mode, align_corners=False if mode == "bilinear" else None)

    if image.ndim == 2:
        return out[0, 0].numpy()
    return out[0].permute(1, 2, 0).numpy()


class DentalNpyDataset(Dataset):
    def __init__(self, data_root, input_size=1024, train_mode="patch", patch_size=512):
        self.data_root = data_root
        self.input_size = input_size
        self.train_mode = train_mode
        self.img_root = join(data_root, "imgs")
        self.gt_root = join(data_root, "gts")
        self.tooth_root = join(data_root, "tooth_priors")
        self.tooth_box_root = join(data_root, "tooth_boxes")
        self.gt_files = sorted(glob.glob(join(self.gt_root, "*.npy")))
        self.roi_sampler = ToothROISampler(patch_size=patch_size)

    def __len__(self):
        return len(self.gt_files)

    def _load_case(self, name):
        image = np.load(join(self.img_root, name), allow_pickle=True)
        mask = np.load(join(self.gt_root, name), allow_pickle=True)
        tooth_prior_path = join(self.tooth_root, name)
        tooth_prior = np.load(tooth_prior_path, allow_pickle=True) if os.path.exists(tooth_prior_path) else np.ones_like(mask)

        tooth_box_path = join(self.tooth_box_root, name)
        tooth_boxes = np.load(tooth_box_path, allow_pickle=True) if os.path.exists(tooth_box_path) else None

        if image.ndim == 2:
            image = np.repeat(image[..., None], 3, axis=-1)
        image = image.astype(np.float32)
        if image.max() > 1.0:
            image = image / 255.0

        mask = (mask > 0).astype(np.float32)
        tooth_prior = (tooth_prior > 0).astype(np.float32)
        return image, mask, tooth_prior, tooth_boxes

    def __getitem__(self, idx):
        case_path = self.gt_files[idx]
        name = os.path.basename(case_path)
        image, mask, tooth_prior, tooth_boxes = self._load_case(name)

        if self.train_mode == "patch":
            sampled = self.roi_sampler.sample_patch(image, mask, tooth_prior, tooth_boxes)
            image, mask, tooth_prior = sampled["image"], sampled["mask"], sampled["tooth_prior"]
            roi_box = sampled["roi_box"]
        else:
            roi_box = np.array([0, 0, image.shape[1], image.shape[0]], dtype=np.int32)

        image = resize_to_square(image, self.input_size, is_mask=False)
        mask = resize_to_square(mask, self.input_size, is_mask=True)
        tooth_prior = resize_to_square(tooth_prior, self.input_size, is_mask=True)

        image_t = torch.from_numpy(np.transpose(image, (2, 0, 1))).float()
        mask_t = torch.from_numpy(mask[None]).float()
        tooth_t = torch.from_numpy(tooth_prior[None]).float()

        return image_t, mask_t, tooth_t, torch.from_numpy(roi_box), name


def build_argparser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tr_npy_path", type=str, required=True)
    parser.add_argument("--task_name", type=str, default="AP-MedSAM")
    parser.add_argument("--model_type", type=str, default="vit_b")
    parser.add_argument("--checkpoint", type=str, default="work_dir/MedSAM/medsam_vit_b.pth")
    parser.add_argument("--work_dir", type=str, default="./work_dir")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--input_size", type=int, default=1024)
    parser.add_argument("--patch_size", type=int, default=512)
    parser.add_argument(
        "--train_mode",
        type=str,
        choices=["patch", "full"],
        default="patch",
        help="patch: tooth-centered ROI sampling; full: full-image training.",
    )
    parser.add_argument("--ablate_tooth_prior", action="store_true")
    parser.add_argument("--ablate_self_prompt", action="store_true", help="Use fixed full-image box prompt only")
    parser.add_argument("--ablate_lsa", action="store_true")
    parser.add_argument("--ablate_anatomy_loss", action="store_true")
    parser.add_argument("--ablate_boundary_head", action="store_true")
    return parser


def run_prompt_consistency(model, image, tooth_prior):
    logits = []
    for mode in ("box_only", "box_point", "all"):
        out = model(image, tooth_prior=tooth_prior, prompt_mode=mode)
        logits.append(out["medsam_logits"])
    return logits


def main():
    args = build_argparser().parse_args()
    device = torch.device(args.device)

    run_id = datetime.now().strftime("%Y%m%d-%H%M")
    exp_name = f"{args.task_name}-{args.train_mode}-{run_id}"
    save_dir = join(args.work_dir, exp_name)
    os.makedirs(save_dir, exist_ok=True)

    sam_model = sam_model_registry[args.model_type](checkpoint=args.checkpoint)
    model = APMedSAM(
        image_encoder=sam_model.image_encoder,
        mask_decoder=sam_model.mask_decoder,
        prompt_encoder=sam_model.prompt_encoder,
        use_lsa=not args.ablate_lsa,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = APMedSAMLoss(
        lambda_prop=0.5,
        lambda_bd=0.0 if args.ablate_boundary_head else 0.2,
        lambda_ana=0.0 if args.ablate_anatomy_loss else 0.1,
        lambda_cons=0.1,
        lambda_tooth=0.2,
    )

    dataset = DentalNpyDataset(
        args.tr_npy_path,
        input_size=args.input_size,
        train_mode=args.train_mode,
        patch_size=args.patch_size,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    best_loss = float("inf")
    for epoch in range(args.num_epochs):
        model.train()
        running = 0.0

        for image, gt, tooth_prior, _, _ in tqdm(loader, desc=f"Epoch {epoch}"):
            image = image.to(device)
            gt = gt.to(device)
            tooth_prior = tooth_prior.to(device)
            if args.ablate_tooth_prior:
                tooth_prior = torch.ones_like(tooth_prior)

            prompt_mode = "box_only" if args.ablate_self_prompt else "all"
            outputs = model(image, tooth_prior=tooth_prior, prompt_mode=prompt_mode)
            if args.ablate_boundary_head:
                outputs["edge_logits"] = torch.zeros_like(outputs["edge_logits"])

            prompt_variants = None if args.ablate_self_prompt else run_prompt_consistency(model, image, tooth_prior)
            total_loss, logs = criterion(outputs, gt, tooth_prior=tooth_prior, prompt_variants=prompt_variants)

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            running += total_loss.item()

        avg_loss = running / max(1, len(loader))
        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "loss": avg_loss,
            "args": vars(args),
        }
        torch.save(ckpt, join(save_dir, "ap_medsam_latest.pth"))
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(ckpt, join(save_dir, "ap_medsam_best.pth"))

        print(f"Epoch {epoch}: avg_loss={avg_loss:.5f} | logs={logs}")


if __name__ == "__main__":
    main()
