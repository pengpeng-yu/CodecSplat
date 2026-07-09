from dataclasses import dataclass

from jaxtyping import Float
from torch import Tensor
import torch

from ..dataset.types import BatchedExample
from ..model.decoder.decoder import DecoderOutput
from ..model.types import Gaussians
from .loss import Loss


@dataclass
class LossMseCfg:
    weight: float


@dataclass
class LossMseCfgWrapper:
    mse: LossMseCfg


class LossMse(Loss[LossMseCfg, LossMseCfgWrapper]):
    def forward(
        self,
        prediction: DecoderOutput,
        batch: BatchedExample,
        gaussians: Gaussians,
        global_step: int,
        l1_loss: bool,
        clamp_large_error: float,
        valid_depth_mask: Tensor | None,
        reduction: str = "mean",
    ) -> Float[Tensor, "*batch"]:
        # Loss accumulation is not a feature transform; keep it in FP32 under
        # mixed precision for stable gradients and logging.
        delta = prediction.color.float() - batch["target"]["image"].float()

        if l1_loss:
            loss_map = delta.abs()
        else:
            loss_map = delta**2

        valid_map = torch.ones_like(loss_map, dtype=torch.bool)
        if (
            valid_depth_mask is not None
            and valid_depth_mask.max() > 0.5
            and valid_depth_mask.min() < 0.5
        ):
            valid_map = valid_map & (~valid_depth_mask)

        if clamp_large_error > 0:
            valid_map = valid_map & ((delta ** 2) < clamp_large_error)

        if reduction == "mean":
            masked_loss = loss_map[valid_map]
            if masked_loss.numel() == 0:
                return torch.tensor(0.0, device=loss_map.device, dtype=loss_map.dtype)
            return self.cfg.weight * masked_loss.mean()

        if reduction == "none":
            batch_size = loss_map.shape[0]
            flat_loss = loss_map.reshape(batch_size, -1)
            flat_valid = valid_map.reshape(batch_size, -1).to(loss_map.dtype)
            valid_counts = flat_valid.sum(dim=1).clamp_min(1.0)
            sample_loss = (flat_loss * flat_valid).sum(dim=1) / valid_counts
            return self.cfg.weight * sample_loss

        raise ValueError(f"Unsupported reduction={reduction}")
