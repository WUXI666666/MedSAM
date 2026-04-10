import torch
import torch.nn as nn
import torch.nn.functional as F


def dice_loss_with_logits(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6):
    pred = torch.sigmoid(logits)
    pred = pred.flatten(1)
    target = target.float().flatten(1)
    inter = (pred * target).sum(dim=1)
    denom = pred.sum(dim=1) + target.sum(dim=1)
    dice = (2 * inter + eps) / (denom + eps)
    return 1 - dice.mean()


def boundary_target(mask: torch.Tensor):
    mask = mask.float()
    pooled = F.max_pool2d(mask, kernel_size=3, stride=1, padding=1)
    eroded = -F.max_pool2d(-mask, kernel_size=3, stride=1, padding=1)
    edge = (pooled - eroded).clamp(min=0.0, max=1.0)
    return edge


def anatomy_constraint_loss(mask_logits: torch.Tensor, tooth_prior: torch.Tensor, eps: float = 1e-6):
    if tooth_prior is None:
        return mask_logits.new_tensor(0.0)
    pred = torch.sigmoid(mask_logits)
    outside = pred * (1.0 - tooth_prior)
    return outside.sum() / (pred.sum() + eps)


class APMedSAMLoss(nn.Module):
    def __init__(
        self,
        lambda_prop=0.5,
        lambda_bd=0.2,
        lambda_ana=0.1,
        lambda_cons=0.1,
        lambda_tooth=0.2,
    ):
        super().__init__()
        self.lambda_prop = lambda_prop
        self.lambda_bd = lambda_bd
        self.lambda_ana = lambda_ana
        self.lambda_cons = lambda_cons
        self.lambda_tooth = lambda_tooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(
        self,
        outputs,
        target,
        tooth_prior=None,
        prompt_variants=None,
    ):
        refined = outputs["refined_logits"]
        medsam = outputs["medsam_logits"]
        proposal = outputs["proposal_logits"]
        edge_logits = outputs["edge_logits"]
        tooth_logits = outputs["tooth_logits"]

        l_seg = dice_loss_with_logits(refined, target) + self.bce(refined, target.float())
        l_prop = dice_loss_with_logits(proposal, target) + self.bce(proposal, target.float())

        gt_edge = boundary_target(target.float())
        l_bd = dice_loss_with_logits(edge_logits, gt_edge) + self.bce(edge_logits, gt_edge)

        l_ana = anatomy_constraint_loss(refined, tooth_prior)
        l_tooth = self.bce(tooth_logits, tooth_prior.float()) if tooth_prior is not None else refined.new_tensor(0.0)

        l_cons = refined.new_tensor(0.0)
        if prompt_variants is not None and len(prompt_variants) >= 2:
            for i in range(len(prompt_variants) - 1):
                l_cons = l_cons + dice_loss_with_logits(prompt_variants[i], torch.sigmoid(prompt_variants[i + 1]).detach())
            l_cons = l_cons / (len(prompt_variants) - 1)
        else:
            l_cons = dice_loss_with_logits(medsam, torch.sigmoid(refined).detach())

        total = (
            l_seg
            + self.lambda_prop * l_prop
            + self.lambda_bd * l_bd
            + self.lambda_ana * l_ana
            + self.lambda_cons * l_cons
            + self.lambda_tooth * l_tooth
        )

        return total, {
            "loss_total": total.item(),
            "loss_seg": l_seg.item(),
            "loss_prop": l_prop.item(),
            "loss_bd": l_bd.item(),
            "loss_ana": l_ana.item(),
            "loss_cons": l_cons.item(),
            "loss_tooth": l_tooth.item() if isinstance(l_tooth, torch.Tensor) else float(l_tooth),
        }
