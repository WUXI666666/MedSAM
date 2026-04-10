import torch
import torch.nn as nn
import torch.nn.functional as F


class LesionScaleAdapter(nn.Module):
    """Lightweight small-lesion adapter on top of encoder embeddings."""

    def __init__(self, channels: int = 256, bottleneck: int = 64, dilation: int = 2):
        super().__init__()
        self.down = nn.Conv2d(channels, bottleneck, kernel_size=1)
        self.dw = nn.Conv2d(
            bottleneck,
            bottleneck,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
            groups=bottleneck,
        )
        self.mix = nn.Conv2d(bottleneck, bottleneck, kernel_size=3, padding=1)
        self.up = nn.Conv2d(bottleneck, channels, kernel_size=1)
        self.norm = nn.InstanceNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.down(x)
        x = F.gelu(self.dw(x))
        x = F.gelu(self.mix(x))
        x = self.up(x)
        x = self.norm(x)
        return residual + x


class ToothContextHead(nn.Module):
    """Predict tooth prior map when explicit tooth annotations are unavailable."""

    def __init__(self, in_channels: int = 256, hidden_channels: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=1),
            nn.InstanceNorm2d(hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.InstanceNorm2d(hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 1, 1),
        )

    def forward(self, image_embeddings: torch.Tensor, image_shape) -> torch.Tensor:
        logits = self.net(image_embeddings)
        return F.interpolate(logits, size=image_shape, mode="bilinear", align_corners=False)


class CoarseProposalHead(nn.Module):
    """Predict coarse lesion proposal from MedSAM image embeddings + tooth prior."""

    def __init__(self, in_channels: int = 256, hidden_channels: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels + 1, hidden_channels, kernel_size=3, padding=1),
            nn.InstanceNorm2d(hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.InstanceNorm2d(hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
        )

    def forward(self, image_embeddings: torch.Tensor, tooth_prior: torch.Tensor) -> torch.Tensor:
        if tooth_prior is None:
            tooth_prior = torch.ones(
                image_embeddings.shape[0],
                1,
                image_embeddings.shape[2],
                image_embeddings.shape[3],
                device=image_embeddings.device,
                dtype=image_embeddings.dtype,
            )
        x = torch.cat([image_embeddings, tooth_prior], dim=1)
        return self.net(x)


class BoundaryRefinementHead(nn.Module):
    def __init__(self, in_channels: int = 5, hidden_channels: int = 32):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.GELU(),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.GELU(),
        )
        self.edge_head = nn.Conv2d(hidden_channels, 1, 1)
        self.seg_head = nn.Conv2d(hidden_channels, 1, 1)

    def forward(self, image: torch.Tensor, coarse_mask_logits: torch.Tensor, tooth_prior: torch.Tensor):
        if tooth_prior is None:
            tooth_prior = torch.ones_like(coarse_mask_logits)
        x = torch.cat([image, coarse_mask_logits, tooth_prior], dim=1)
        x = self.block1(x)
        x = self.block2(x)
        seg_logits = self.seg_head(x)
        edge_logits = self.edge_head(x)
        return seg_logits, edge_logits


class PromptTranslator:
    """Translate coarse proposal masks to SAM prompts (box + points + mask)."""

    def __init__(self, threshold: float = 0.5, topk_pos: int = 3, num_neg: int = 3):
        self.threshold = threshold
        self.topk_pos = topk_pos
        self.num_neg = num_neg

    def __call__(self, proposal_logits: torch.Tensor, tooth_prior: torch.Tensor, image_size):
        prob = torch.sigmoid(proposal_logits)
        binary = (prob > self.threshold).float()
        boxes = self._mask_to_boxes(binary, image_size)
        points, labels = self._mask_to_points(binary, tooth_prior, image_size)
        return boxes, points, labels, prob

    def _mask_to_boxes(self, mask: torch.Tensor, image_size):
        b, _, h, w = mask.shape
        ih, iw = image_size
        boxes = []
        for i in range(b):
            ys, xs = torch.where(mask[i, 0] > 0)
            if len(xs) == 0:
                boxes.append(torch.tensor([0, 0, iw - 1, ih - 1], device=mask.device))
                continue
            x_min = xs.min().float() / max(1, w - 1) * (iw - 1)
            x_max = xs.max().float() / max(1, w - 1) * (iw - 1)
            y_min = ys.min().float() / max(1, h - 1) * (ih - 1)
            y_max = ys.max().float() / max(1, h - 1) * (ih - 1)
            boxes.append(torch.stack([x_min, y_min, x_max, y_max]))
        return torch.stack(boxes, dim=0)

    def _mask_to_points(self, mask: torch.Tensor, tooth_prior: torch.Tensor, image_size):
        b, _, h, w = mask.shape
        ih, iw = image_size
        points_list = []
        labels_list = []
        if tooth_prior is None:
            tooth_prior = torch.ones_like(mask)

        for i in range(b):
            fg = torch.nonzero(mask[i, 0] > 0, as_tuple=False)
            ring = F.max_pool2d(mask[i : i + 1], kernel_size=5, stride=1, padding=2)[0, 0] - mask[i, 0]
            neg_mask = (ring > 0) & (tooth_prior[i, 0] > 0)
            bg = torch.nonzero(neg_mask, as_tuple=False)
            if bg.shape[0] == 0:
                bg = torch.nonzero(mask[i, 0] <= 0, as_tuple=False)

            if fg.shape[0] == 0:
                fg_pts = torch.tensor([[h // 2, w // 2]], device=mask.device)
            else:
                step = max(1, fg.shape[0] // self.topk_pos)
                fg_pts = fg[::step][: self.topk_pos]

            if bg.shape[0] == 0:
                bg_pts = torch.tensor([[0, 0]], device=mask.device)
            else:
                step = max(1, bg.shape[0] // self.num_neg)
                bg_pts = bg[::step][: self.num_neg]

            p = torch.cat([fg_pts, bg_pts], dim=0).float()
            p[:, 0] = p[:, 0] / max(1, h - 1) * (ih - 1)
            p[:, 1] = p[:, 1] / max(1, w - 1) * (iw - 1)
            p = p[:, [1, 0]]
            l = torch.cat(
                [
                    torch.ones(fg_pts.shape[0], device=mask.device, dtype=torch.int64),
                    torch.zeros(bg_pts.shape[0], device=mask.device, dtype=torch.int64),
                ]
            )
            points_list.append(p)
            labels_list.append(l)

        max_n = max(p.shape[0] for p in points_list)
        padded_points = []
        padded_labels = []
        for p, l in zip(points_list, labels_list):
            if p.shape[0] < max_n:
                pad_n = max_n - p.shape[0]
                p_pad = torch.zeros((pad_n, 2), device=p.device)
                l_pad = -torch.ones((pad_n,), device=l.device, dtype=l.dtype)
                p = torch.cat([p, p_pad], dim=0)
                l = torch.cat([l, l_pad], dim=0)
            padded_points.append(p)
            padded_labels.append(l)

        return torch.stack(padded_points, dim=0), torch.stack(padded_labels, dim=0)


class APMedSAM(nn.Module):
    """AP-MedSAM full model with anatomy prior, self-prompting and boundary refinement."""

    def __init__(self, image_encoder, mask_decoder, prompt_encoder, use_lsa: bool = True):
        super().__init__()
        self.image_encoder = image_encoder
        self.mask_decoder = mask_decoder
        self.prompt_encoder = prompt_encoder
        for p in self.prompt_encoder.parameters():
            p.requires_grad = False

        self.use_lsa = use_lsa
        self.lsa = LesionScaleAdapter(channels=256) if use_lsa else nn.Identity()
        self.tooth_head = ToothContextHead(in_channels=256)
        self.proposal_head = CoarseProposalHead(in_channels=256)
        self.refine_head = BoundaryRefinementHead(in_channels=5)
        self.prompt_translator = PromptTranslator()

    def forward(self, image: torch.Tensor, tooth_prior: torch.Tensor = None, prompt_mode: str = "all"):
        image_embeddings = self.image_encoder(image)
        image_embeddings = self.lsa(image_embeddings)

        pred_tooth_logits = self.tooth_head(image_embeddings, image_shape=(image.shape[-2], image.shape[-1]))
        if tooth_prior is None:
            tooth_prior = torch.sigmoid(pred_tooth_logits).detach()

        proposal_prior = F.interpolate(tooth_prior, size=image_embeddings.shape[-2:], mode="bilinear", align_corners=False)
        proposal_logits = self.proposal_head(image_embeddings, proposal_prior)

        with torch.no_grad():
            boxes, points, labels, mask_prompt = self.prompt_translator(
                proposal_logits.detach(),
                F.interpolate(tooth_prior, size=proposal_logits.shape[-2:], mode="nearest"),
                image_size=(image.shape[-2], image.shape[-1]),
            )

            prompt_points = (points, labels) if prompt_mode in ("all", "box_point", "point_only") else None
            prompt_boxes = boxes[:, None, :] if prompt_mode in ("all", "box_only", "box_point") else None
            prompt_masks = mask_prompt if prompt_mode in ("all", "mask_only") else None

            sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=prompt_points,
                boxes=prompt_boxes,
                masks=prompt_masks,
            )

        low_res_masks, _ = self.mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=self.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False,
        )

        medsam_logits = F.interpolate(
            low_res_masks,
            size=(image.shape[-2], image.shape[-1]),
            mode="bilinear",
            align_corners=False,
        )
        refined_logits, edge_logits = self.refine_head(image, medsam_logits, tooth_prior)

        return {
            "tooth_logits": pred_tooth_logits,
            "proposal_logits": F.interpolate(
                proposal_logits, size=(image.shape[-2], image.shape[-1]), mode="bilinear", align_corners=False
            ),
            "medsam_logits": medsam_logits,
            "refined_logits": refined_logits,
            "edge_logits": edge_logits,
        }
