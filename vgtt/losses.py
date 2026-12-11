"""Training objective for Visual Geometry Token Transmission."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from vggt.utils.pose_enc import extri_intri_to_pose_encoding


def _check_shape(prediction: Tensor, target: Tensor, name: str) -> None:
    if prediction.shape != target.shape:
        raise ValueError(
            f"{name} prediction has shape {tuple(prediction.shape)}, "
            f"expected {tuple(target.shape)}"
        )


def masked_berhu(prediction: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    """Mean reverse Huber over valid scalar depth or point-coordinate residuals.

    The transition is one fifth of the largest absolute valid residual in the
    minibatch. A batch with no valid measurements contributes zero gradient.
    """
    _check_shape(prediction, target, "BerHu")
    if valid.dtype != torch.bool:
        raise TypeError("The geometry validity mask must be boolean.")
    if prediction.ndim == valid.ndim + 1:
        valid = valid.unsqueeze(-1).expand_as(target)
    if valid.shape != target.shape:
        raise ValueError("The geometry mask must match the spatial target dimensions.")

    prediction = prediction[valid].float()
    target = target[valid].detach().float()
    error = (prediction - target).abs()
    if error.numel() == 0:
        return error.sum()

    threshold = 0.2 * error.detach().amax()
    denominator = (2 * threshold).clamp_min(torch.finfo(error.dtype).tiny)
    excess = (error - threshold).clamp_min(0)
    return (error + excess.square() / denominator).mean()


class VGTTLoss(nn.Module):
    """Losses for recovered anchors, inferred auxiliary features, and predicted geometry in Eq. (4)."""

    def __init__(self, stage: int):
        super().__init__()
        if stage not in (1, 2):
            raise ValueError("VGTT stage must be 1 or 2.")
        self.lambda_1, self.lambda_2, self.lambda_3 = (
            (1.0, 0.5, 0.1) if stage == 1 else (0.1, 0.1, 1.0)
        )

    def forward(self, predictions: dict, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """Compare received features and geometry with clean tokens and CO3D targets.

        Batch cameras are OpenCV world-to-camera matrices in the normalized
        first-view frame. Depth and world points use that same scene scale.
        """
        layer_losses = {}
        for layer in (4, 11, 17, 23):
            received = predictions["recovered_tokens"][layer]
            reference = predictions["target_tokens"][layer]
            _check_shape(received, reference, f"Layer {layer}")
            layer_losses[layer] = F.mse_loss(received.float(), reference.detach().float())
        anchor_loss = layer_losses[23] + layer_losses[11]
        auxiliary_loss = layer_losses[17] + layer_losses[4]

        target_pose = extri_intri_to_pose_encoding(
            batch["extrinsics"].detach().float(),
            batch["intrinsics"].detach().float(),
            batch["images"].shape[-2:],
        )
        pose = predictions["pose_enc"]
        _check_shape(pose, target_pose, "Camera")
        camera = F.l1_loss(pose.float(), target_pose)

        depths = batch["depths"]
        points = batch["world_points"]
        valid = batch["point_masks"]
        if valid.dtype != torch.bool or valid.shape != depths.shape:
            raise ValueError("Expected a boolean point_masks tensor matching depths.")
        if points.shape != (*valid.shape, 3):
            raise ValueError("Expected world_points to hold one XYZ vector per pixel.")
        depth_pred = predictions["depth"]
        if depth_pred.shape != (*depths.shape, 1):
            raise ValueError("Expected a singleton depth channel after the spatial dimensions.")
        depth = masked_berhu(
            depth_pred.squeeze(-1), depths, valid & torch.isfinite(depths) & (depths > 0)
        )
        point_loss = masked_berhu(
            predictions["world_points"], points, valid & torch.isfinite(points).all(dim=-1)
        )
        total = (
            self.lambda_1 * anchor_loss
            + self.lambda_2 * auxiliary_loss
            + self.lambda_3 * (camera + depth + point_loss)
        )
        return {
            "total": total,
            "anchor": anchor_loss,
            "auxiliary": auxiliary_loss,
            "camera": camera,
            "depth": depth,
            "points": point_loss,
        }
