"""
MRC modules for SRCFusion.

This file implements two independent modality-adaptive reliability-contrast
fusion modules:

1. LowFrequencyMRC:
   Response-guided contrast fusion for low-frequency features.

2. HighFrequencyMRC:
   Response-guided reliability selection for high-frequency features.

The modules are designed to be placed after frequency-branch decoding and
before OutputLayers / IDWT.

Expected inputs:
    d_l_ir, d_l_vis:
        [B, C, H_l, W_l]

    d_h_ir, d_h_vis:
        [B, 3C, H_h, W_h]

    z_rt:
        [B, C_rt, H, W] or any spatial size. It will be resized internally.

Outputs:
    d_l_f:
        [B, C, H_l, W_l]

    d_h_f:
        [B, 3C, H_h, W_h]

No dependency on old FrequenceDomainInteractionBlock or output_attn.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNPReLU(nn.Module):
    """Small Conv-BN-PReLU block used inside MRC modules."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        groups: int = 1,
        use_bn: bool = True,
        use_act: bool = True,
    ) -> None:
        super().__init__()

        layers = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=not use_bn,
            )
        ]

        if use_bn:
            layers.append(nn.BatchNorm2d(out_channels))

        if use_act:
            layers.append(nn.PReLU(out_channels))

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


def resize_like(
    x: torch.Tensor,
    ref: torch.Tensor,
    mode: str = "bilinear",
) -> torch.Tensor:
    """Resize x to the spatial size of ref if necessary."""
    if x.shape[-2:] == ref.shape[-2:]:
        return x
    return F.interpolate(x, size=ref.shape[-2:], mode=mode, align_corners=False)


class LowFrequencyMRC(nn.Module):
    """
    Low-frequency modality-adaptive contrast fusion module.

    Low-frequency features usually contain region structure, object contour,
    background intensity and response base information. Therefore, this module
    uses a response-guided Contrast factor to control the interaction between
    infrared and visible low-frequency features.

    Main idea:
        C = sigmoid(Psi_C([d_l_ir, d_l_vis, |d_l_ir-d_l_vis|, z_rt]))

        d_int_l = phi_i([d_l_ir, d_l_vis, d_l_ir * d_l_vis])
        d_base_l    = phi_b([d_l_ir, d_l_vis])

        d_l_f = C * d_int_l + (1 - C) * d_base_l

    Ablation:
        - use_response=False:
            z_rt is not used.
        - use_Contrast=False:
            C is fixed to 1, so the module only uses interactive fusion.
    """

    def __init__(
        self,
        feature_channels: int = 64,
        response_channels: int = 64,
        hidden_channels: int = 64,
        use_response: bool = True,
        use_contrast: bool = True,
        return_aux: bool = True,
    ) -> None:
        super().__init__()

        self.feature_channels = feature_channels
        self.response_channels = response_channels
        self.hidden_channels = hidden_channels
        self.use_response = use_response
        self.use_contrast = use_contrast
        self.return_aux = return_aux

        # Project response representation to the same channel dimension as low features.
        if use_response:
            self.response_proj = nn.Sequential(
                nn.Conv2d(response_channels, feature_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(feature_channels),
                nn.PReLU(feature_channels),
            )
            contrast_in_channels = feature_channels * 4
        else:
            self.response_proj = None
            contrast_in_channels = feature_channels * 3

        # Estimate low-frequency cross-modal contrast factor C.
        self.contrast_estimator = nn.Sequential(
            ConvBNPReLU(contrast_in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.Conv2d(hidden_channels, feature_channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        # Interactive branch: emphasizes coordinated cross-modal structure.
        self.interaction_branch = nn.Sequential(
            ConvBNPReLU(feature_channels * 3, hidden_channels, kernel_size=3, padding=1),
            ConvBNPReLU(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.Conv2d(hidden_channels, feature_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(feature_channels),
            nn.PReLU(feature_channels),
        )

        # Base branch: preserves stable low-frequency information.
        self.base_branch = nn.Sequential(
            ConvBNPReLU(feature_channels * 2, hidden_channels, kernel_size=3, padding=1),
            nn.Conv2d(hidden_channels, feature_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(feature_channels),
            nn.PReLU(feature_channels),
        )

        # Final refinement after contrast-controlled fusion.
        self.refine = nn.Sequential(
            ConvBNPReLU(feature_channels, feature_channels, kernel_size=3, padding=1),
            nn.Conv2d(feature_channels, feature_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(feature_channels),
        )
        self.out_act = nn.PReLU(feature_channels)

    def forward(
        self,
        d_l_ir: torch.Tensor,
        d_l_vis: torch.Tensor,
        z_rt: Optional[torch.Tensor] = None,
        return_aux: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Optional[torch.Tensor]]]:
        """
        Args:
            d_l_ir:
                [B, C, H, W], infrared low-frequency decoded feature.
            d_l_vis:
                [B, C, H, W], visible low-frequency decoded feature.
            z_rt:
                [B, C_rt, H_z, W_z], response representation.
            return_aux:
                Whether to return intermediate tensors.

        Returns:
            d_l_f:
                [B, C, H, W]
            aux:
                Dictionary containing contrast map and intermediate features.
        """
        if d_l_ir.shape != d_l_vis.shape:
            raise ValueError(
                f"d_l_ir and d_l_vis must have the same shape, got "
                f"{d_l_ir.shape} and {d_l_vis.shape}."
            )
        if d_l_ir.dim() != 4:
            raise ValueError("d_l_ir and d_l_vis must be 4D tensors: [B, C, H, W].")
        if d_l_ir.shape[1] != self.feature_channels:
            raise ValueError(
                f"Expected feature_channels={self.feature_channels}, "
                f"but got low feature channels={d_l_ir.shape[1]}."
            )
        if self.use_response and z_rt is None:
            raise ValueError("z_rt must be provided when use_response=True.")

        if return_aux is None:
            return_aux = self.return_aux

        diff = torch.abs(d_l_ir - d_l_vis)
        prod = d_l_ir * d_l_vis

        # Low-frequency interactive feature.
        d_int_l = self.interaction_branch(torch.cat([d_l_ir, d_l_vis, prod], dim=1))

        # Stable base feature.

        # base = self.base_branch(torch.cat([d_l_vis, d_l_ir], dim=1))
        # 0521实验
        # base = self.base_branch(torch.cat([d_l_vis, d_l_vis], dim=1))

        #0727实验
        # low-frequency IR injection test
        lambda_ir = 0.25

        low_base_input = torch.cat(
            [
                d_l_vis,
                (1 - lambda_ir) * d_l_vis + lambda_ir * d_l_ir

            ],
            dim=1
        )

        d_base_l = self.base_branch(low_base_input)

        # Response-guided contrast estimation.
        response_feat: Optional[torch.Tensor] = None
        if self.use_response:
            response_feat = resize_like(z_rt, d_l_ir)
            response_feat = self.response_proj(response_feat)
            contrast_input = torch.cat([d_l_ir, d_l_vis, diff, response_feat], dim=1)
        else:
            contrast_input = torch.cat([d_l_ir, d_l_vis, diff], dim=1)

        if self.use_contrast:
            c_map = self.contrast_estimator(contrast_input)
        else:
            c_map = torch.ones_like(d_l_ir)

        d_l_f_raw = c_map * d_int_l + (1.0 - c_map) * d_base_l
        d_l_f = self.out_act(self.refine(d_l_f_raw) + d_l_f_raw)

        aux: Dict[str, Optional[torch.Tensor]] = {}
        if return_aux:
            aux = {
                "low_contrast": c_map,
                "low_interactive": d_int_l,
                "low_base": d_base_l,
                "low_response_feat": response_feat,
                "d_l_f_raw": d_l_f_raw,
            }

        return d_l_f, aux


class HighFrequencyComplementResidual(nn.Module):
    """Lightweight complement executor for reliability-weighted high features.

    The output projection is zero-initialized, so loading an old T8 checkpoint
    starts from the exact original high-frequency path. The caller applies a
    source-envelope bound before adding this residual to the convex mixture.
    """

    def __init__(self, high_channels: int) -> None:
        super().__init__()

        input_channels = high_channels * 3

        self.depthwise = nn.Conv2d(
            input_channels,
            input_channels,
            kernel_size=3,
            padding=1,
            groups=input_channels,
            bias=False,
        )
        self.reduce = nn.Conv2d(
            input_channels,
            high_channels,
            kernel_size=1,
            bias=False,
        )
        self.act = nn.PReLU(high_channels)
        self.spatial = nn.Conv2d(
            high_channels,
            high_channels,
            kernel_size=3,
            padding=1,
            groups=high_channels,
            bias=False,
        )
        self.project = nn.Conv2d(
            high_channels,
            high_channels,
            kernel_size=1,
            bias=True,
        )

        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.reduce(x)
        x = self.act(x)
        x = self.spatial(x)
        return self.project(x)


class HighFrequencyMRC(nn.Module):
    """
    High-frequency modality-adaptive reliability fusion module.

    High-frequency features usually contain edges, textures, thermal boundaries
    and small salient structures. Infrared and visible high-frequency components
    are relatively independent, so this module uses response-guided reliability
    weights to select more trustworthy modal details.

    Main idea:
        [q_ir, q_vis] = softmax(Psi_Q([d_h_ir, d_h_vis, |d_h_ir-d_h_vis|, z_rt]))

        d_h_f = q_ir * d_h_ir + q_vis * d_h_vis

    Ablation:
        - use_response=False:
            reliability is estimated without z_rt.
        - use_reliability=False:
            fixed equal weights are used.
    """

    def __init__(
        self,
        feature_channels: int = 64,
        response_channels: int = 64,
        hidden_channels: int = 64,
        use_response: bool = True,
        use_reliability: bool = True,
        return_aux: bool = True,
        use_complement_residual: bool = False,
        complement_residual_scale: float = 0.15,
    ) -> None:
        super().__init__()

        self.feature_channels = feature_channels
        self.high_channels = feature_channels * 3
        self.response_channels = response_channels
        self.hidden_channels = hidden_channels
        self.use_response = use_response
        self.use_reliability = use_reliability
        self.return_aux = return_aux
        self.use_complement_residual = use_complement_residual
        self.complement_residual_scale = float(complement_residual_scale)

        if self.complement_residual_scale < 0.0:
            raise ValueError("complement_residual_scale must be non-negative.")

        # Project response representation to high-frequency channel dimension.
        if use_response:
            self.response_proj = nn.Sequential(
                nn.Conv2d(response_channels, self.high_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(self.high_channels),
                nn.PReLU(self.high_channels),
            )
            reliability_in_channels = self.high_channels * 4
        else:
            self.response_proj = None
            reliability_in_channels = self.high_channels * 3

        # Estimate two modal reliability logits.
        # Output channel = 2 * high_channels, then reshape to
        # [B, 2, high_channels, H, W] and apply softmax over modal dimension.
        self.reliability_estimator = nn.Sequential(
            ConvBNPReLU(reliability_in_channels, hidden_channels, kernel_size=3, padding=1),
            ConvBNPReLU(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.Conv2d(hidden_channels, self.high_channels * 2, kernel_size=1, bias=True),
        )

        # Complement branch is disabled by default, preserving the old interface
        # and the exact old forward path for existing configurations.
        if self.use_complement_residual:
            self.complement_residual = HighFrequencyComplementResidual(
                high_channels=self.high_channels,
            )
        else:
            self.complement_residual = None

        # Optional refinement after reliability-weighted high-frequency selection.
        self.refine = nn.Sequential(
            ConvBNPReLU(self.high_channels, self.high_channels, kernel_size=3, padding=1),
            nn.Conv2d(self.high_channels, self.high_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(self.high_channels),
        )
        self.out_act = nn.PReLU(self.high_channels)

    def forward(
        self,
        d_h_ir: torch.Tensor,
        d_h_vis: torch.Tensor,
        z_rt: Optional[torch.Tensor] = None,
        return_aux: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Optional[torch.Tensor]]]:
        """
        Args:
            d_h_ir:
                [B, 3C, H, W], infrared high-frequency decoded feature.
            d_h_vis:
                [B, 3C, H, W], visible high-frequency decoded feature.
            z_rt:
                [B, C_rt, H_z, W_z], response representation.
            return_aux:
                Whether to return intermediate tensors.

        Returns:
            d_h_f:
                [B, 3C, H, W]
            aux:
                Dictionary containing reliability weights and intermediate features.
        """
        if d_h_ir.shape != d_h_vis.shape:
            raise ValueError(
                f"d_h_ir and d_h_vis must have the same shape, got "
                f"{d_h_ir.shape} and {d_h_vis.shape}."
            )
        if d_h_ir.dim() != 4:
            raise ValueError("d_h_ir and d_h_vis must be 4D tensors: [B, C, H, W].")
        if d_h_ir.shape[1] != self.high_channels:
            raise ValueError(
                f"Expected high feature channels={self.high_channels}, "
                f"but got high feature channels={d_h_ir.shape[1]}."
            )
        if self.use_response and z_rt is None:
            raise ValueError("z_rt must be provided when use_response=True.")

        if return_aux is None:
            return_aux = self.return_aux

        diff = torch.abs(d_h_ir - d_h_vis)

        response_feat: Optional[torch.Tensor] = None
        if self.use_response:
            response_feat = resize_like(z_rt, d_h_ir)
            response_feat = self.response_proj(response_feat)
            reliability_input = torch.cat([d_h_ir, d_h_vis, diff, response_feat], dim=1)
        else:
            reliability_input = torch.cat([d_h_ir, d_h_vis, diff], dim=1)

        if self.use_reliability:
            B, _, H, W = d_h_ir.shape
            logits = self.reliability_estimator(reliability_input)
            logits = logits.view(B, 2, self.high_channels, H, W)
            weights = torch.softmax(logits, dim=1)

            q_ir = weights[:, 0, :, :, :]
            q_vis = weights[:, 1, :, :, :]
        else:
            q_ir = torch.full_like(d_h_ir, 0.5)
            q_vis = torch.full_like(d_h_vis, 0.5)

        weighted_ir = q_ir * d_h_ir
        weighted_vis = q_vis * d_h_vis

        # Original reliability-controlled convex path.
        d_h_f_raw = weighted_ir + weighted_vis

        # The envelope is detached because it limits execution amplitude rather
        # than training the source branches toward larger feature magnitudes.
        high_envelope = torch.maximum(
            torch.abs(d_h_ir),
            torch.abs(d_h_vis),
        ).detach()

        if self.complement_residual is not None:
            complement_input = torch.cat(
                [
                    weighted_ir,
                    weighted_vis,
                    torch.abs(d_h_ir - d_h_vis),
                ],
                dim=1,
            )
            complement_raw = self.complement_residual(complement_input)
            high_complement_residual = (
                self.complement_residual_scale
                * high_envelope
                * torch.tanh(complement_raw)
            )
        else:
            high_complement_residual = torch.zeros_like(d_h_f_raw)

        d_h_f_with_complement = (
            d_h_f_raw + high_complement_residual
        )
        d_h_f = self.out_act(
            self.refine(d_h_f_with_complement)
            + d_h_f_with_complement
        )

        high_complement_ratio = (
            high_complement_residual.abs().mean()
            / (high_envelope.mean() + 1e-6)
        )

        aux: Dict[str, Optional[torch.Tensor]] = {}
        if return_aux:
            aux = {
                "high_reliability_ir": q_ir,
                "high_reliability_vis": q_vis,
                "high_response_feat": response_feat,
                "d_h_f_raw": d_h_f_raw,
                "d_h_f_with_complement": d_h_f_with_complement,
                "high_complement_residual": high_complement_residual,
                "high_complement_ratio": high_complement_ratio,
                "high_complement_abs_mean": (
                    high_complement_residual.abs().mean()
                ),
            }

        return d_h_f, aux


class ModalityAdaptiveMRC(nn.Module):
    """
    Wrapper module that contains both LowFrequencyMRC and HighFrequencyMRC.

    This wrapper is optional. It is useful in the main fusion network because
    low-frequency and high-frequency fusion can be called together.
    """

    def __init__(
        self,
        feature_channels: int = 64,
        response_channels: int = 64,
        hidden_channels: int = 64,
        use_response: bool = True,
        use_low_mrc: bool = True,
        use_high_mrc: bool = True,
        use_low_contrast: bool = True,
        use_high_reliability: bool = True,
        return_aux: bool = True,
        use_high_complement_residual: bool = False,
        high_complement_residual_scale: float = 0.15,
    ) -> None:
        super().__init__()

        self.feature_channels = feature_channels
        self.use_low_mrc = use_low_mrc
        self.use_high_mrc = use_high_mrc
        self.return_aux = return_aux

        self.low_mrc = LowFrequencyMRC(
            feature_channels=feature_channels,
            response_channels=response_channels,
            hidden_channels=hidden_channels,
            use_response=use_response,
            use_contrast=use_low_contrast,
            return_aux=return_aux,
        )

        self.high_mrc = HighFrequencyMRC(
            feature_channels=feature_channels,
            response_channels=response_channels,
            hidden_channels=hidden_channels,
            use_response=use_response,
            use_reliability=use_high_reliability,
            return_aux=return_aux,
            use_complement_residual=use_high_complement_residual,
            complement_residual_scale=high_complement_residual_scale,
        )

    def forward(
        self,
        d_l_ir: torch.Tensor,
        d_l_vis: torch.Tensor,
        d_h_ir: torch.Tensor,
        d_h_vis: torch.Tensor,
        z_rt: Optional[torch.Tensor] = None,
        return_aux: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Dict[str, Optional[torch.Tensor]]]]:
        """
        Args:
            d_l_ir, d_l_vis:
                [B, C, H_l, W_l]
            d_h_ir, d_h_vis:
                [B, 3C, H_h, W_h]
            z_rt:
                [B, C_rt, H_z, W_z]

        Returns:
            d_l_f:
                [B, C, H_l, W_l]
            d_h_f:
                [B, 3C, H_h, W_h]
            aux:
                {
                    "low": {...},
                    "high": {...}
                }
        """
        if return_aux is None:
            return_aux = self.return_aux

        if self.use_low_mrc:
            d_l_f, low_aux = self.low_mrc(
                d_l_ir=d_l_ir,
                d_l_vis=d_l_vis,
                z_rt=z_rt,
                return_aux=return_aux,
            )
        else:
            d_l_f = 0.5 * (d_l_ir + d_l_vis)
            low_aux = {}

        if self.use_high_mrc:
            d_h_f, high_aux = self.high_mrc(
                d_h_ir=d_h_ir,
                d_h_vis=d_h_vis,
                z_rt=z_rt,
                return_aux=return_aux,
            )
        else:
            d_h_f = 0.5 * (d_h_ir + d_h_vis)
            high_aux = {}

        aux = {
            "low": low_aux,
            "high": high_aux,
        }

        return d_l_f, d_h_f, aux


# if __name__ == "__main__":
#     # Quick shape test.
#     B, C = 2, 64
#     H_low, W_low = 64, 64
#     H_high, W_high = 64, 64
#
#     d_l_ir = torch.randn(B, C, H_low, W_low)
#     d_l_vis = torch.randn(B, C, H_low, W_low)
#
#     d_h_ir = torch.randn(B, 3 * C, H_high, W_high)
#     d_h_vis = torch.randn(B, 3 * C, H_high, W_high)
#
#     z_rt = torch.randn(B, C, 128, 128)
#
#     mrc = ModalityAdaptiveMRC(
#         feature_channels=C,
#         response_channels=C,
#         hidden_channels=64,
#         use_response=True,
#         use_low_mrc=True,
#         use_high_mrc=True,
#         use_low_contrast=True,
#         use_high_reliability=True,
#         return_aux=True,
#     )
#
#     d_l_f, d_h_f, aux = mrc(
#         d_l_ir=d_l_ir,
#         d_l_vis=d_l_vis,
#         d_h_ir=d_h_ir,
#         d_h_vis=d_h_vis,
#         z_rt=z_rt,
#     )
#
#     print("d_l_f:", tuple(d_l_f.shape))
#     print("d_h_f:", tuple(d_h_f.shape))
#
#     print("\nLow aux:")
#     for k, v in aux["low"].items():
#         print(k, None if v is None else tuple(v.shape))
#
#     print("\nHigh aux:")
#     for k, v in aux["high"].items():
#         print(k, None if v is None else tuple(v.shape))

if __name__ == "__main__":
    import gc
    import time

    def format_mb(num_bytes):
        """Convert bytes to MB."""
        return num_bytes / 1024 / 1024

    def print_cuda_memory(title, device):
        """Print current and peak CUDA memory usage."""
        if device.type != "cuda":
            return

        torch.cuda.synchronize(device)

        allocated = torch.cuda.memory_allocated(device)
        reserved = torch.cuda.memory_reserved(device)
        max_allocated = torch.cuda.max_memory_allocated(device)
        max_reserved = torch.cuda.max_memory_reserved(device)

        print(f"\n[{title}]")
        print(f"Current allocated memory : {format_mb(allocated):.2f} MB")
        print(f"Current reserved memory  : {format_mb(reserved):.2f} MB")
        print(f"Peak allocated memory    : {format_mb(max_allocated):.2f} MB")
        print(f"Peak reserved memory     : {format_mb(max_reserved):.2f} MB")

    def count_parameters(model):
        """Return total and trainable parameter numbers."""
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return total, trainable

    def warmup_cuda(
        model,
        d_l_ir,
        d_l_vis,
        d_h_ir,
        d_h_vis,
        z_rt,
        iters=5,
    ):
        """Warm up CUDA kernels for more stable timing."""
        model.eval()
        with torch.no_grad():
            for _ in range(iters):
                _ = model(
                    d_l_ir=d_l_ir,
                    d_l_vis=d_l_vis,
                    d_h_ir=d_h_ir,
                    d_h_vis=d_h_vis,
                    z_rt=z_rt,
                    return_aux=False,
                )

    # -----------------------------
    # 1. Device setting
    # -----------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if device.type == "cuda":
        print(f"GPU name: {torch.cuda.get_device_name(device)}")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    # -----------------------------
    # 2. Test input size
    # -----------------------------
    B, C = 2, 64

    # Decoder outputs before MRC.
    # Low-frequency decoded feature:  [B, C, H_l, W_l]
    # High-frequency decoded feature: [B, 3C, H_h, W_h]
    H_low, W_low = 64, 64
    H_high, W_high = 64, 64

    # Joint response representation z_rt is usually generated at shallow feature scale.
    H_z, W_z = 128, 128

    d_l_ir = torch.randn(B, C, H_low, W_low, device=device)
    d_l_vis = torch.randn(B, C, H_low, W_low, device=device)

    d_h_ir = torch.randn(B, 3 * C, H_high, W_high, device=device)
    d_h_vis = torch.randn(B, 3 * C, H_high, W_high, device=device)

    z_rt = torch.randn(B, C, H_z, W_z, device=device)

    # -----------------------------
    # 3. Build MRC module
    # -----------------------------
    mrc = ModalityAdaptiveMRC(
        feature_channels=C,
        response_channels=C,
        hidden_channels=64,
        use_response=True,
        use_low_mrc=True,
        use_high_mrc=True,
        use_low_contrast=True,
        use_high_reliability=True,
        return_aux=True,
    ).to(device)

    total_params, trainable_params = count_parameters(mrc)
    print(f"Total parameters    : {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    print_cuda_memory("After model and input initialization", device)

    # -----------------------------
    # 4. Inference memory and time test
    # -----------------------------
    mrc.eval()

    if device.type == "cuda":
        warmup_cuda(mrc, d_l_ir, d_l_vis, d_h_ir, d_h_vis, z_rt, iters=5)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    infer_iters = 20

    with torch.no_grad():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        start_time = time.time()

        for _ in range(infer_iters):
            d_l_f, d_h_f, aux = mrc(
                d_l_ir=d_l_ir,
                d_l_vis=d_l_vis,
                d_h_ir=d_h_ir,
                d_h_vis=d_h_vis,
                z_rt=z_rt,
                return_aux=True,
            )

        if device.type == "cuda":
            torch.cuda.synchronize(device)

        end_time = time.time()

    print("\n========== Inference Test ==========")
    print("d_l_f shape :", tuple(d_l_f.shape))
    print("d_h_f shape:", tuple(d_h_f.shape))
    print(f"Average inference time: {(end_time - start_time) * 1000 / infer_iters:.2f} ms")

    print("\nLow aux:")
    for k, v in aux["low"].items():
        print(k, None if v is None else tuple(v.shape))

    print("\nHigh aux:")
    for k, v in aux["high"].items():
        print(k, None if v is None else tuple(v.shape))

    print_cuda_memory("Inference memory usage", device)

    # Clear inference tensors.
    del d_l_f, d_h_f, aux
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # -----------------------------
    # 5. Training forward + backward memory and time test
    # -----------------------------
    mrc.train()

    d_l_ir_train = torch.randn(
        B, C, H_low, W_low,
        device=device,
        requires_grad=True,
    )
    d_l_vis_train = torch.randn(
        B, C, H_low, W_low,
        device=device,
        requires_grad=True,
    )

    d_h_ir_train = torch.randn(
        B, 3 * C, H_high, W_high,
        device=device,
        requires_grad=True,
    )
    d_h_vis_train = torch.randn(
        B, 3 * C, H_high, W_high,
        device=device,
        requires_grad=True,
    )

    z_rt_train = torch.randn(
        B, C, H_z, W_z,
        device=device,
        requires_grad=True,
    )

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    start_time = time.time()

    d_l_f, d_h_f, aux = mrc(
        d_l_ir=d_l_ir_train,
        d_l_vis=d_l_vis_train,
        d_h_ir=d_h_ir_train,
        d_h_vis=d_h_vis_train,
        z_rt=z_rt_train,
        return_aux=True,
    )

    # Dummy loss for backward memory test.
    loss = d_l_f.mean() + d_h_f.mean()

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    print_cuda_memory("Training forward memory usage", device)

    loss.backward()

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    end_time = time.time()

    print("\n========== Training Test ==========")
    print("d_l_f shape :", tuple(d_l_f.shape))
    print("d_h_f shape:", tuple(d_h_f.shape))
    print("loss:", float(loss.detach().cpu()))
    print(f"Forward + backward time: {(end_time - start_time) * 1000:.2f} ms")

    print_cuda_memory("Training forward + backward memory usage", device)

    # -----------------------------
    # 6. Ablation shape sanity check
    # -----------------------------
    print("\n========== Ablation Shape Sanity Check ==========")

    ablation_settings = [
        {
            "name": "w/o response",
            "kwargs": dict(use_response=False),
            "z_input": None,
        },
        {
            "name": "w/o low MRC",
            "kwargs": dict(use_low_mrc=False),
            "z_input": z_rt,
        },
        {
            "name": "w/o high MRC",
            "kwargs": dict(use_high_mrc=False),
            "z_input": z_rt,
        },
        {
            "name": "w/o low contrast",
            "kwargs": dict(use_low_contrast=False),
            "z_input": z_rt,
        },
        {
            "name": "w/o high reliability",
            "kwargs": dict(use_high_reliability=False),
            "z_input": z_rt,
        },
    ]

    for item in ablation_settings:
        kwargs = dict(
            feature_channels=C,
            response_channels=C,
            hidden_channels=64,
            use_response=True,
            use_low_mrc=True,
            use_high_mrc=True,
            use_low_contrast=True,
            use_high_reliability=True,
            return_aux=False,
        )
        kwargs.update(item["kwargs"])

        model_ablation = ModalityAdaptiveMRC(**kwargs).to(device)
        model_ablation.eval()

        with torch.no_grad():
            lf, hf, _ = model_ablation(
                d_l_ir=d_l_ir,
                d_l_vis=d_l_vis,
                d_h_ir=d_h_ir,
                d_h_vis=d_h_vis,
                z_rt=item["z_input"],
                return_aux=False,
            )

        print(f"{item['name']:<22} low: {tuple(lf.shape)}, high: {tuple(hf.shape)}")

        del model_ablation, lf, hf
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # -----------------------------
    # 7. Final cleanup
    # -----------------------------
    mrc.zero_grad(set_to_none=True)

    del d_l_f, d_h_f, aux, loss
    del d_l_ir, d_l_vis, d_h_ir, d_h_vis, z_rt
    del d_l_ir_train, d_l_vis_train
    del d_h_ir_train, d_h_vis_train
    del z_rt_train
    del mrc

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        print_cuda_memory("After cleanup", device)