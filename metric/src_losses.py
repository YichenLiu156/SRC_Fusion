"""Losses used by the two-stage SRC-Fusion training scheme.

Response pretraining:
    L_rep = lambda_rec * L_rec
          + lambda_g^m * L_grad^m
          + lambda_c   * L_con

Fusion training:
    L_fus = lambda_int * L_int
          + lambda_g^f * L_grad^f

"""

from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_arg(args: Any, name: str, default: Any) -> Any:
    """Read an option from an argparse namespace or a dictionary."""
    if args is None:
        return default
    if isinstance(args, dict):
        return args.get(name, default)
    return getattr(args, name, default)


def get_first_arg(args: Any, names: Sequence[str], default: Any) -> Any:
    """Read the first available option from a sequence of equivalent names."""
    sentinel = object()
    for name in names:
        value = get_arg(args, name, sentinel)
        if value is not sentinel:
            return value
    return default


def to_1ch(x: torch.Tensor) -> torch.Tensor:
    """Convert input to [B, 1, H, W]."""
    if x is None:
        return None

    if x.dim() == 3:
        x = x.unsqueeze(1)

    if x.size(1) == 1:
        return x

    return x.mean(dim=1, keepdim=True)


def gradient_map(x: torch.Tensor) -> torch.Tensor:
    """Compute a channel-wise Sobel gradient magnitude map."""
    if x.ndim != 4:
        raise ValueError(f"Expected [B, C, H, W], got {tuple(x.shape)}")

    channels = x.shape[1]
    sobel_x = x.new_tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
    ).view(1, 1, 3, 3)
    sobel_y = x.new_tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]
    ).view(1, 1, 3, 3)

    sobel_x = sobel_x.repeat(channels, 1, 1, 1)
    sobel_y = sobel_y.repeat(channels, 1, 1, 1)

    x = F.pad(x, (1, 1, 1, 1), mode="reflect")
    grad_x = F.conv2d(x, sobel_x, groups=channels)
    grad_y = F.conv2d(x, sobel_y, groups=channels)
    return torch.sqrt(grad_x.square() + grad_y.square() + 1e-8)


def _require_same_shape(*tensors: torch.Tensor) -> None:
    shapes = [tuple(t.shape) for t in tensors]
    if len(set(shapes)) != 1:
        raise ValueError(f"All image tensors must have the same shape, got {shapes}")


def _response_representation(outputs: Dict[str, torch.Tensor]) -> torch.Tensor:

    for key in ("p_rt", "proj_z_rt", "projected_z_rt", "z_rt"):
        value = outputs.get(key)
        if isinstance(value, torch.Tensor):
            return value
    raise KeyError(
        "Response outputs must contain one of: p_rt, proj_z_rt, "
        "projected_z_rt, z_rt."
    )


def _normalized_vector(z: torch.Tensor) -> torch.Tensor:
    """Convert a feature map/vector to a normalized per-sample vector."""
    if z.ndim == 4:
        z = F.adaptive_avg_pool2d(z, output_size=1).flatten(1)
    elif z.ndim == 3:
        z = z.mean(dim=-1)
    elif z.ndim != 2:
        raise ValueError(
            "Response representation must be [B, C], [B, C, N], or "
            f"[B, C, H, W], got {tuple(z.shape)}"
        )
    return F.normalize(z, dim=1)


def hw_standardize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Spatial standardization along H, W for [B, C, H, W] tensors."""
    if x.dim() != 4:
        raise ValueError(f"x should be [B, C, H, W], got {x.shape}")

    mean = x.mean(dim=(2, 3), keepdim=True)
    var = x.var(dim=(2, 3), keepdim=True, unbiased=False)

    return (x - mean) / torch.sqrt(var + eps)


class ReflectionResponseRegularizationLoss(nn.Module):
    """Reflection response regularization on the reflective branch z_r.

        L_ref = alpha * ||S(z_r)||_1 + beta * ||z_r - S(z_r)||_1

    S is average pooling with kernel size 5, stride 1, padding 2.
    Negative pool/residual weights are allowed.
    """

    def __init__(
        self,
        pool_kernel_size: int = 5,
        pool_weight: float = 1.0,
        residual_weight: float = 1.0,
    ) -> None:
        super().__init__()

        if pool_kernel_size < 1 or pool_kernel_size % 2 == 0:
            raise ValueError(
                "pool_kernel_size must be a positive odd integer, "
                f"got {pool_kernel_size}."
            )

        self.pool_kernel_size = int(pool_kernel_size)
        self.pool_weight = float(pool_weight)
        self.residual_weight = float(residual_weight)

    def forward(
        self,
        z_r: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if z_r.dim() != 4:
            raise ValueError(f"z_r should be [B, C, H, W], got {z_r.shape}")

        pad = self.pool_kernel_size // 2

        pooled = F.avg_pool2d(
            z_r,
            kernel_size=self.pool_kernel_size,
            stride=1,
            padding=pad,
            count_include_pad=False,
        )

        loss_pool = pooled.abs().mean()
        loss_residual = (z_r - pooled).abs().mean()

        loss = (
            self.pool_weight * loss_pool
            + self.residual_weight * loss_residual
        )

        return loss, {
            "loss_reflection_pool": loss_pool.detach(),
            "loss_reflection_residual": loss_residual.detach(),
        }


class ThermalResponseCorrelationLoss(nn.Module):
    """Global thermal response correlation between z_e and the IR image.

        L_thermal = -Mean(z_e_hat * ir_hat)
    """

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)

    def forward(
        self,
        z_e: torch.Tensor,
        ir: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if z_e.dim() != 4:
            raise ValueError(f"z_e should be [B, C, H, W], got {z_e.shape}")

        ir = to_1ch(ir)

        if ir.shape[-2:] != z_e.shape[-2:]:
            ir = F.interpolate(
                ir,
                size=z_e.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        z_e_hat = hw_standardize(z_e, eps=self.eps)
        ir_hat = hw_standardize(ir, eps=self.eps)

        loss = -(z_e_hat * ir_hat).mean()

        return loss, {
            "loss_thm": loss.detach(),
        }


class LocalThermalSaliencyAlignmentLoss(nn.Module):
    """Local Thermal Saliency Alignment on z_e.

        S(X) = AvgPool_{5x5}(ReflectPad(X))
        T(X) = |X - S(X)|
        R = mean_{b,c} PCC(T(z_e)^c, T(ir))
        L_thm = 1 - R        (positive weight)
        L_negative = 1 + R       (negative weight; still added to total loss)
    """

    def __init__(
        self,
        pool_kernel_size: int = 5,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()

        if pool_kernel_size < 1 or pool_kernel_size % 2 == 0:
            raise ValueError(
                "pool_kernel_size must be a positive odd integer, "
                f"got {pool_kernel_size}."
            )

        self.pool_kernel_size = int(pool_kernel_size)
        self.eps = float(eps)

    def _local_pool(self, x: torch.Tensor) -> torch.Tensor:
        pad = self.pool_kernel_size // 2
        if pad == 0:
            return x

        if x.shape[-2] > pad and x.shape[-1] > pad:
            x_pad = F.pad(x, (pad, pad, pad, pad), mode="reflect")
        else:
            x_pad = F.pad(x, (pad, pad, pad, pad), mode="replicate")

        return F.avg_pool2d(
            x_pad,
            kernel_size=self.pool_kernel_size,
            stride=1,
            padding=0,
        )

    def _local_saliency(self, x: torch.Tensor) -> torch.Tensor:
        return torch.abs(x - self._local_pool(x))

    def forward(
        self,
        z_e: torch.Tensor,
        ir: torch.Tensor,
        negative_weight: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if z_e.dim() != 4:
            raise ValueError(f"z_e should be [B, C, H, W], got {z_e.shape}")

        ir = to_1ch(ir)

        if ir.shape[-2:] != z_e.shape[-2:]:
            ir = F.interpolate(
                ir,
                size=z_e.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        z_e_f = z_e.float()
        ir_f = ir.float()

        t_z = self._local_saliency(z_e_f)
        t_ir = self._local_saliency(ir_f)

        t_z_mean = t_z.mean(dim=(2, 3), keepdim=True)
        t_ir_mean = t_ir.mean(dim=(2, 3), keepdim=True)

        t_z_centered = t_z - t_z_mean
        t_ir_centered = t_ir - t_ir_mean

        var_z = (t_z_centered * t_z_centered).mean(
            dim=(2, 3), keepdim=True
        )
        var_ir = (t_ir_centered * t_ir_centered).mean(
            dim=(2, 3), keepdim=True
        )
        cov = (t_z_centered * t_ir_centered).mean(
            dim=(2, 3), keepdim=True
        )

        denom = torch.sqrt(
            (var_z.clamp_min(0.0) + self.eps)
            * (var_ir.clamp_min(0.0) + self.eps)
        )
        pcc = torch.clamp(cov / denom, min=-1.0, max=1.0)
        mean_pcc = pcc.mean()

        if negative_weight:
            loss = 1.0 + mean_pcc
        else:
            loss = 1.0 - mean_pcc

        return loss, {
            "loss_thm": loss.detach(),
            "loss_thermal_saliency": loss.detach(),
            "loss_thermal_pcc": mean_pcc.detach(),
            "loss_thermal_pcc_abs": mean_pcc.abs().detach(),
        }


class ImageReconstructionLoss(nn.Module):
    """L_rec: reconstruct the infrared and visible inputs."""

    def forward(
        self,
        recon_ir: torch.Tensor,
        recon_vis: torch.Tensor,
        ir: torch.Tensor,
        vis: torch.Tensor,
    ) -> torch.Tensor:
        _require_same_shape(recon_ir, ir)
        _require_same_shape(recon_vis, vis)
        return F.l1_loss(recon_ir, ir) + F.l1_loss(recon_vis, vis)


class GradientReconstructionLoss(nn.Module):
    """L_grad^m: preserve response-related boundaries and local structures."""

    def forward(
        self,
        recon_ir: torch.Tensor,
        recon_vis: torch.Tensor,
        ir: torch.Tensor,
        vis: torch.Tensor,
    ) -> torch.Tensor:
        _require_same_shape(recon_ir, ir)
        _require_same_shape(recon_vis, vis)
        return F.l1_loss(gradient_map(recon_ir), gradient_map(ir)) + F.l1_loss(
            gradient_map(recon_vis), gradient_map(vis)
        )


class PerturbationConsistencyLoss(nn.Module):
    """Perturbation consistency loss L_con.

    L_con = log(1 + exp((s_n - s_p) / tau))

    s_p is the cosine similarity between two independently perturbed views of
    the same registered pair; s_n is the cosine similarity to one negative
    patch pair sampled from a different registered image pair.
    """

    def __init__(self, temperature: float = 0.2) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature

    def forward(
        self,
        z_anchor: torch.Tensor,
        z_positive: torch.Tensor,
        z_negative: torch.Tensor,
    ) -> torch.Tensor:
        anchor = _normalized_vector(z_anchor)
        positive = _normalized_vector(z_positive)
        negative = _normalized_vector(z_negative)

        if positive.shape != anchor.shape:
            raise ValueError(
                "Anchor and positive representations must have the same shape, "
                f"got {tuple(anchor.shape)} and {tuple(positive.shape)}"
            )

        if negative.shape[0] == 1 and anchor.shape[0] > 1:
            negative = negative.expand(anchor.shape[0], -1)
        if negative.shape != anchor.shape:
            raise ValueError(
                "Each anchor must have one corresponding negative representation, "
                f"got {tuple(anchor.shape)} and {tuple(negative.shape)}"
            )

        positive_similarity = (anchor * positive).sum(dim=1)
        negative_similarity = (anchor * negative).sum(dim=1)

        return F.softplus(
            (negative_similarity - positive_similarity) / self.temperature
        ).mean()


class ResponseStageLoss(nn.Module):

    def __init__(
        self,
        recon_weight: float = 1.0,
        grad_weight: float = 0.5,
        contrast_weight: float = 0.1,
        temperature: float = 0.2,
        reflection_response_weight: float = 0.0,
        reflection_pool_weight: float = 1.0,
        reflection_residual_weight: float = 1.0,
        reflection_pool_kernel_size: int = 5,
        thermal_response_weight: float = 0.0,
        thermal_loss_type: str = "local_saliency",
        thermal_pool_kernel_size: int = 5,
        thermal_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if thermal_loss_type not in {"local_saliency", "global_correlation"}:
            raise ValueError(
                "thermal_loss_type must be 'local_saliency' or "
                f"'global_correlation', got {thermal_loss_type!r}."
            )

        self.recon_weight = recon_weight
        self.grad_weight = grad_weight
        self.contrast_weight = contrast_weight
        self.reflection_response_weight = reflection_response_weight
        self.thermal_response_weight = thermal_response_weight
        self.thermal_loss_type = thermal_loss_type

        self.reconstruction = ImageReconstructionLoss()
        self.gradient_reconstruction = GradientReconstructionLoss()
        self.perturbation_consistency = PerturbationConsistencyLoss(temperature)

        self.reflection_response_loss = ReflectionResponseRegularizationLoss(
            pool_kernel_size=reflection_pool_kernel_size,
            pool_weight=reflection_pool_weight,
            residual_weight=reflection_residual_weight,
        )

        if self.thermal_loss_type == "local_saliency":
            self.thermal_response_loss = LocalThermalSaliencyAlignmentLoss(
                pool_kernel_size=thermal_pool_kernel_size,
                eps=thermal_eps,
            )
        else:
            self.thermal_response_loss = ThermalResponseCorrelationLoss()

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        ir: torch.Tensor,
        vis: torch.Tensor,
        outputs_aug1: Optional[Dict[str, torch.Tensor]] = None,
        outputs_aug2: Optional[Dict[str, torch.Tensor]] = None,
        outputs_neg: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        recon_ir = outputs["recon_ir"]
        recon_vis = outputs["recon_vis"]

        loss_recon = self.reconstruction(recon_ir, recon_vis, ir, vis)
        loss_grad = self.gradient_reconstruction(recon_ir, recon_vis, ir, vis)

        if self.contrast_weight > 0:
            if outputs_aug1 is None or outputs_aug2 is None or outputs_neg is None:
                raise ValueError(
                    "L_con requires outputs_aug1, outputs_aug2, and outputs_neg."
                )
            loss_con = self.perturbation_consistency(
                _response_representation(outputs_aug1),
                _response_representation(outputs_aug2),
                _response_representation(outputs_neg),
            )
        else:
            loss_con = recon_ir.new_zeros(())

        # Reflection / thermal response constraints on z_rt = [z_r, z_e].
        # Guard with != 0.0 (not > 0) so negative weights are allowed.
        need_reflection = self.reflection_response_weight != 0.0
        need_thermal = self.thermal_response_weight != 0.0

        z_rt = outputs.get("z_rt")

        if (need_reflection or need_thermal) and z_rt is None:
            raise KeyError(
                "Reflection/thermal response constraints require outputs['z_rt']."
            )

        z_r = None
        z_e = None
        if need_reflection or need_thermal:
            if z_rt.dim() != 4:
                raise ValueError(f"z_rt should be [B, C, H, W], got {z_rt.shape}")

            if z_rt.shape[1] % 2 != 0:
                raise ValueError(
                    "z_rt channels must be even for z_r / z_e split, "
                    f"got {z_rt.shape[1]}."
                )

            z_r, z_e = torch.chunk(z_rt, chunks=2, dim=1)

        if need_reflection:
            loss_ref, reflection_dict = (
                self.reflection_response_loss(z_r)
            )
        else:
            loss_ref = recon_ir.new_zeros(())
            reflection_dict = {
                "loss_reflection_pool": loss_ref.detach(),
                "loss_reflection_residual": loss_ref.detach(),
            }

        if need_thermal:
            if self.thermal_loss_type == "local_saliency":
                thermal_negative = self.thermal_response_weight < 0.0
                loss_thm, thermal_dict = (
                    self.thermal_response_loss(
                        z_e=z_e,
                        ir=ir,
                        negative_weight=thermal_negative,
                    )
                )
                thermal_scale = abs(self.thermal_response_weight)
            else:
                loss_thm, thermal_dict = (
                    self.thermal_response_loss(
                        z_e=z_e,
                        ir=ir,
                    )
                )
                thermal_scale = self.thermal_response_weight
        else:
            loss_thm = recon_ir.new_zeros(())
            thermal_scale = 0.0
            thermal_dict = {
                "loss_thm": loss_thm.detach(),
                "loss_thermal_saliency": loss_thm.detach(),
                "loss_thermal_pcc": loss_thm.detach(),
                "loss_thermal_pcc_abs": loss_thm.detach(),
            }

        total = (
            self.recon_weight * loss_recon
            + self.grad_weight * loss_grad
            + self.contrast_weight * loss_con
            + self.reflection_response_weight * loss_ref
            + thermal_scale * loss_thm
        )

        loss_dict = {
            "loss_total": total.detach(),
            "loss_recon": loss_recon.detach(),
            "loss_grad_recon": loss_grad.detach(),
            "loss_con": loss_con.detach(),
            "loss_ref": loss_ref.detach(),
        }
        loss_dict.update(reflection_dict)
        loss_dict.update(thermal_dict)

        return total, loss_dict


def build_response_stage_loss(args: Any = None) -> ResponseStageLoss:
    return ResponseStageLoss(
        recon_weight=get_arg(args, "recon_weight", 1.0),
        grad_weight=get_arg(args, "grad_weight", 0.5),
        contrast_weight=get_first_arg(
            args,
            ("con_weight", "consistency_weight"),
            0.1,
        ),
        temperature=get_first_arg(
            args,
            ("con_temperature", "negative_temperature"),
            0.2,
        ),

        # Reflection response regularization (z_r branch).
        reflection_response_weight=get_arg(args, "reflection_response_weight", 0.0),
        reflection_pool_weight=get_arg(args, "reflection_pool_weight", 1.0),
        reflection_residual_weight=get_arg(args, "reflection_residual_weight", 1.0),
        reflection_pool_kernel_size=get_arg(args, "reflection_pool_kernel_size", 5),

        # Thermal response constraint (z_e branch vs. IR image).
        thermal_response_weight=get_arg(args, "thermal_response_weight", 0.0),
        thermal_loss_type=get_arg(args, "thermal_loss_type", "local_saliency"),
        thermal_pool_kernel_size=get_arg(args, "thermal_pool_kernel_size", 5),
        thermal_eps=get_arg(args, "thermal_eps", 1e-6),
    )




class FusionIntensityLoss(nn.Module):
    """L_int: combine salient source intensity and average modality intensity."""

    def __init__(self, salient_weight: float = 0.6) -> None:
        super().__init__()
        if not 0.0 <= salient_weight <= 1.0:
            raise ValueError("salient_weight must be in [0, 1]")
        self.salient_weight = salient_weight

    def forward(
        self,
        fused: torch.Tensor,
        ir: torch.Tensor,
        vis: torch.Tensor,
    ) -> torch.Tensor:
        _require_same_shape(fused, ir, vis)
        salient = torch.maximum(ir, vis)
        average = 0.5 * (ir + vis)
        target = self.salient_weight * salient + (
            1.0 - self.salient_weight
        ) * average
        return F.l1_loss(fused, target)


class FusionGradientLoss(nn.Module):
    """L_grad^f: preserve the strongest source-image structural gradients."""

    def forward(
        self,
        fused: torch.Tensor,
        ir: torch.Tensor,
        vis: torch.Tensor,
    ) -> torch.Tensor:
        _require_same_shape(fused, ir, vis)
        target_gradient = torch.maximum(gradient_map(ir), gradient_map(vis))
        return F.l1_loss(gradient_map(fused), target_gradient)


class FusionStageLoss(nn.Module):

    def __init__(
        self,
        intensity_weight: float = 0.35,
        gradient_weight: float = 1.20,
        salient_weight: float = 0.58,
    ) -> None:
        super().__init__()
        self.intensity_weight = intensity_weight
        self.gradient_weight = gradient_weight
        self.intensity = FusionIntensityLoss(salient_weight=salient_weight)
        self.gradient = FusionGradientLoss()

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        ir: torch.Tensor,
        vis: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        fused = outputs["fused"]
        loss_intensity = self.intensity(fused, ir, vis)
        loss_gradient = self.gradient(fused, ir, vis)

        total = (
            self.intensity_weight * loss_intensity
            + self.gradient_weight * loss_gradient
        )

        return total, {
            "loss_total": total.detach(),
            "loss_intensity": loss_intensity.detach(),
            "loss_gradient": loss_gradient.detach(),
        }


def build_fusion_stage_loss(args: Any = None) -> FusionStageLoss:
    return FusionStageLoss(
        intensity_weight=get_arg(args, "fusion_intensity_weight", 0.35),
        gradient_weight=get_arg(args, "fusion_gradient_weight", 1.20),
        salient_weight=get_first_arg(
            args,
            ("fusion_salient_weight", "fusion_intensity_alpha"),
            0.58,
        ),
    )


__all__ = [
    "to_1ch",
    "gradient_map",
    "hw_standardize",
    "ReflectionResponseRegularizationLoss",
    "ThermalResponseCorrelationLoss",
    "LocalThermalSaliencyAlignmentLoss",
    "ImageReconstructionLoss",
    "GradientReconstructionLoss",
    "PerturbationConsistencyLoss",
    "ResponseStageLoss",
    "build_response_stage_loss",
    "FusionIntensityLoss",
    "FusionGradientLoss",
    "FusionStageLoss",
    "build_fusion_stage_loss",
]
