import os
import json
from typing import Dict, Optional, Tuple, Any

import torch
import torch.nn as nn


from model.src_backbone import FDEncoder, FDDecoder, OutputLayers

from model.response_module import SensingResponseExtractor
from model.mrc_module import ModalityAdaptiveMRC

from utils.get_args import GetArgs


def get_arg(args, name: str, default: Any):
    """
    安全读取 args 中的参数。

    如果 args 为 None，或者 JSON 中没有该字段，就返回 default。
    """
    if args is None:
        return default
    return getattr(args, name, default)


class SRCFusionNet(nn.Module):
    """
    Sensing-Mechanism-Guided Reliability–Contrast Fusion Network.

    整体流程：

        IR, VIS
          ↓
        独立或共享 FDEncoder
          ↓
        E_IR^S, E_VIS^S
          ↓
        SensingResponseExtractor 得到 z_rt
          ↓
        DWT + 低频/高频编码
          ↓
        FDDecoder 得到 IR/VIS 的低频和高频解码特征
          ↓
        MRC^L / MRC^H
          ↓
        OutputLayers + IDWT
          ↓
        fused image

    支持两个阶段：

        stage="pretrain_response":
            输出 recon_ir, recon_vis, z_rt
            不经过 MRC，不输出 fused

        stage="fusion":
            输出 fused
            可选输出 recon_ir, recon_vis
    """

    def __init__(self, args=None):
        super().__init__()

        self.args = args

        # -----------------------------
        # 1. Basic network parameters
        # -----------------------------
        self.in_channels = get_arg(args, "in_channels", 1)
        self.out_channels = get_arg(args, "out_channels", 1)
        self.base_channels = get_arg(args, "base_channels", 64)
        self.wave = get_arg(args, "wave", "haar")

        self.default_stage = get_arg(args, "default_stage", "fusion")

        # IR / VIS 是否使用不共享的浅层特征提取器
        self.use_independent_stem = get_arg(args, "use_independent_stem", True)

        # 是否默认返回中间特征
        self.return_aux_default = get_arg(args, "return_aux", True)

        # fusion 阶段是否默认返回 recon_ir / recon_vis
        self.return_reconstruction_default = get_arg(args, "return_reconstruction", True)

        # -----------------------------
        # 2. Response module parameters
        # -----------------------------
        self.use_response = get_arg(args, "use_response", True)

        self.response_mode = get_arg(args, "response_mode", "downsampled_ssm")
        self.response_hidden_channels = get_arg(args, "response_hidden_channels", self.base_channels)
        self.response_out_channels = get_arg(args, "response_out_channels", self.base_channels)
        self.response_downsample_ratio = get_arg(args, "response_downsample_ratio", 2)
        self.response_bidirectional = get_arg(args, "response_bidirectional", True)

        # -----------------------------
        # 3. MRC parameters
        # -----------------------------
        self.mrc_hidden_channels = get_arg(args, "mrc_hidden_channels", self.base_channels)

        self.use_low_mrc = get_arg(args, "use_low_mrc", True)
        self.use_high_mrc = get_arg(args, "use_high_mrc", True)
        self.use_low_contrast = get_arg(args, "use_low_contrast", True)
        self.use_high_reliability = get_arg(args, "use_high_reliability", True)

        # -----------------------------
        # 4. Encoder
        # -----------------------------
        if self.use_independent_stem:
            # 红外和可见光不共享 FDEncoder
            self.encoder_ir = FDEncoder(
                in_channels=self.in_channels,
                base_channels=self.base_channels,
                wave=self.wave,
            )

            self.encoder_vis = FDEncoder(
                in_channels=self.in_channels,
                base_channels=self.base_channels,
                wave=self.wave,
            )
        else:
            # 红外和可见光共享同一个 FDEncoder
            self.encoder_shared = FDEncoder(
                in_channels=self.in_channels,
                base_channels=self.base_channels,
                wave=self.wave,
            )

        # -----------------------------
        # 5. Sensing-response extractor
        # -----------------------------
        if self.use_response:
            self.response_extractor = SensingResponseExtractor(
                in_channels=self.base_channels,
                hidden_channels=self.response_hidden_channels,
                out_channels=self.response_out_channels,
                mode=self.response_mode,
                downsample_ratio=self.response_downsample_ratio,
                bidirectional=self.response_bidirectional,
                return_aux=self.return_aux_default,
            )
        else:
            self.response_extractor = None

        # -----------------------------
        # 6. Frequency decoder
        # -----------------------------
        self.decoder = FDDecoder(
            channels=self.base_channels,
        )

        # -----------------------------
        # 7. MRC module
        # -----------------------------
        self.mrc = ModalityAdaptiveMRC(
            feature_channels=self.base_channels,
            response_channels=self.response_out_channels,
            hidden_channels=self.mrc_hidden_channels,
            use_response=self.use_response,
            use_low_mrc=self.use_low_mrc,
            use_high_mrc=self.use_high_mrc,
            use_low_contrast=self.use_low_contrast,
            use_high_reliability=self.use_high_reliability,
            return_aux=self.return_aux_default,
            use_high_complement_residual=get_arg(
                args,
                "use_high_complement_residual",
                False,
            ),
            high_complement_residual_scale=get_arg(
                args,
                "high_complement_residual_scale",
                0.15,
            ),
        )

        # -----------------------------
        # 8. Output layer / IDWT
        # -----------------------------
        # self.output_layers = OutputLayers(
        #     channels=self.base_channels,
        #     wave=self.wave,
        #     out_channels=self.out_channels,
        # )
        self.output_layers = OutputLayers(
            channels=self.base_channels,
            wave=self.wave,
            out_channels=self.out_channels,
            output_high_scale=get_arg(args, "output_high_scale", 0.5),
            limit_output_high=get_arg(args, "limit_output_high", True),
            use_output_bn=get_arg(args, "use_output_bn", False),
            use_output_calibration=get_arg(
                args,
                "use_output_calibration",
                False,
            ),
            output_calibration_gain_range=get_arg(
                args,
                "output_calibration_gain_range",
                0.35,
            ),
            output_calibration_bias_range=get_arg(
                args,
                "output_calibration_bias_range",
                0.05,
            ),
            output_calibration_center=get_arg(
                args,
                "output_calibration_center",
                0.5,
            ),
            use_output_residual_refiner=get_arg(
                args,
                "use_output_residual_refiner",
                False,
            ),
            output_residual_context_channels=get_arg(
                args,
                "output_residual_context_channels",
                8,
            ),
            output_residual_hidden_channels=get_arg(
                args,
                "output_residual_hidden_channels",
                16,
            ),
            output_residual_mid_inner_kernel=get_arg(
                args,
                "output_residual_mid_inner_kernel",
                3,
            ),
            output_residual_outer_kernel=get_arg(
                args,
                "output_residual_outer_kernel",
                15,
            ),
            output_residual_detail_scale=get_arg(
                args,
                "output_residual_detail_scale",
                0.25,
            ),
            output_residual_mid_scale=get_arg(
                args,
                "output_residual_mid_scale",
                0.10,
            ),
            output_residual_contrast_scale=get_arg(
                args,
                "output_residual_contrast_scale",
                0.05,
            ),
            output_residual_init_std=get_arg(
                args,
                "output_residual_init_std",
                1e-3,
            ),
        )

    # =========================================================
    # Utility functions
    # =========================================================

    def _encode_single(self, encoder: nn.Module, x: torch.Tensor) -> Dict[str, Any]:
        """
        对单一路径进行 FDEncoder 编码。
        """
        stem_feat, low_feats, high_feats, yl, yh = encoder(x)

        return {
            "stem": stem_feat,
            "low_feats": low_feats,
            "high_feats": high_feats,
            "yl": yl,
            "yh": yh,
        }

    def _encode_pair(self, ir: torch.Tensor, vis: torch.Tensor) -> Dict[str, Any]:
        """
        对 IR / VIS 同时编码。
        """
        if self.use_independent_stem:
            ir_pack = self._encode_single(self.encoder_ir, ir)
            vis_pack = self._encode_single(self.encoder_vis, vis)
        else:
            ir_pack = self._encode_single(self.encoder_shared, ir)
            vis_pack = self._encode_single(self.encoder_shared, vis)

        return {
            "ir": ir_pack,
            "vis": vis_pack,
        }

    def _extract_response(
        self,
        e_ir_1: torch.Tensor,
        e_vis_1: torch.Tensor,
        return_aux: bool,
    ) -> Tuple[Optional[torch.Tensor], Dict[str, Optional[torch.Tensor]]]:
        """
        从 IR/VIS 浅层特征中提取反射—热响应表征 z_rt。
        """
        if not self.use_response:
            return None, {}

        z_rt, response_aux = self.response_extractor(
            e_ir_1,
            e_vis_1,
            return_aux=return_aux,
        )

        return z_rt, response_aux

    def _apply_response_intervention(
            self,
            z_rt: Optional[torch.Tensor],
            response_intervention: str = "none",
    ) -> Optional[torch.Tensor]:
        """
        反射—热响应表征干预函数，用于消融实验。

        response_intervention:
            "none" / "full" / "normal":
                不干预，使用原始 z_rt = [z_r, z_e]

            "zero" / "zero_zrt" / "wo_response":
                z_rt = [0, 0]

            "only_zr":
                z_rt = [z_r, 0]

            "only_ze":
                z_rt = [0, z_e]

            "swap":
                z_rt = [z_e, z_r]
        """
        if z_rt is None:
            return None

        if response_intervention is None:
            response_intervention = "none"

        mode = str(response_intervention).lower()

        if mode in {"none", "full", "normal"}:
            return z_rt

        if mode in {"zero", "zero_zrt", "wo_response", "without_response"}:
            return torch.zeros_like(z_rt)

        if z_rt.dim() != 4:
            raise ValueError(f"z_rt should be [B, C, H, W], got {z_rt.shape}")

        c = z_rt.shape[1]

        if c % 2 != 0:
            raise ValueError(
                f"z_rt channel number must be even for z_r / z_e split, got {c}."
            )

        z_r, z_e = torch.chunk(z_rt, chunks=2, dim=1)

        if mode in {"only_zr", "zr", "keep_zr"}:
            z_e_zero = torch.zeros_like(z_e)
            return torch.cat([z_r, z_e_zero], dim=1)

        if mode in {"only_ze", "ze", "keep_ze"}:
            z_r_zero = torch.zeros_like(z_r)
            return torch.cat([z_r_zero, z_e], dim=1)

        if mode in {"swap", "swap_zr_ze", "swap_ze_zr"}:
            return torch.cat([z_e, z_r], dim=1)

        raise ValueError(
            f"Unsupported response_intervention: {response_intervention}. "
            f"Expected 'none', 'zero', 'only_zr', 'only_ze', or 'swap'."
        )

    def _decode_pair(self, encoded: Dict[str, Any]) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        对 IR/VIS 的 low/high features 分别解码。

        返回：
            {
                "ir":  {"low": ..., "high": ...},
                "vis": {"low": ..., "high": ...}
            }
        """
        decoder_out = self.decoder(
            low_feats_ir=encoded["ir"]["low_feats"],
            high_feats_ir=encoded["ir"]["high_feats"],
            low_feats_vis=encoded["vis"]["low_feats"],
            high_feats_vis=encoded["vis"]["high_feats"],
            mode="reconstruct",
        )

        return decoder_out

    def _reconstruct_modal_images(
        self,
        decoder_out: Dict[str, Dict[str, torch.Tensor]],
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        使用 OutputLayers 重建 IR / VIS。
        """
        recon_out = self.output_layers(
            decoder_out,
            mode="reconstruct",
        )
        return recon_out

    def _fuse_decoded_features(
        self,
        decoder_out: Dict[str, Dict[str, torch.Tensor]],
        z_rt: Optional[torch.Tensor],
        return_aux: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Dict[str, Optional[torch.Tensor]]]]:
        """
        使用 MRC 融合 decoder 后的 low/high 特征。
        """
        d_l_ir = decoder_out["ir"]["low"]
        d_l_vis = decoder_out["vis"]["low"]

        d_h_ir = decoder_out["ir"]["high"]
        d_h_vis = decoder_out["vis"]["high"]

        d_l_f, d_h_f, mrc_aux = self.mrc(
            d_l_ir=d_l_ir,
            d_l_vis=d_l_vis,
            d_h_ir=d_h_ir,
            d_h_vis=d_h_vis,
            z_rt=z_rt,
            return_aux=return_aux,
        )

        return d_l_f, d_h_f, mrc_aux

    def _output_fused_image(
        self,
        d_l_f: torch.Tensor,
        d_h_f: torch.Tensor,
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        将融合后的 low/high 特征送入 OutputLayers，并通过 IDWT 输出融合图像。
        """
        decoder_out_fused = {
            "fused": {
                "low": d_l_f,
                "high": d_h_f,
            }
        }

        fused_out = self.output_layers(
            decoder_out_fused,
            mode="fusion",
        )

        return fused_out

    # =========================================================
    # Stage forward functions
    # =========================================================

    def forward_pretrain_response(
            self,
            ir: torch.Tensor,
            vis: torch.Tensor,
            return_aux: bool,
            return_wavelet_detail: bool = False,
    ) -> Dict[str, Any]:
        """
        第一阶段：响应表征预训练阶段。

        该阶段：
            1. 提取 IR/VIS 浅层特征
            2. 得到 z_rt
            3. 分别重建 IR / VIS
            4. 不进行融合，不经过 MRC
        """
        encoded = self._encode_pair(ir, vis)

        e_ir_1 = encoded["ir"]["stem"]
        e_vis_1 = encoded["vis"]["stem"]

        z_rt, response_aux = self._extract_response(
            e_ir_1,
            e_vis_1,
            return_aux=return_aux,
        )

        decoder_out = self._decode_pair(encoded)
        recon_out = self._reconstruct_modal_images(decoder_out)

        outputs = {
            "stage": "pretrain_response",

            "recon_ir": recon_out["ir"]["image"],
            "recon_vis": recon_out["vis"]["image"],

            "z_rt": z_rt,
            "response_aux": response_aux,
        }

        # 只返回 low/high 小波系数细节，用于小波域重建损失。
        # 不额外返回 encoded / decoder_out，避免显存上涨太多。
        if return_wavelet_detail:
            outputs["recon_detail"] = recon_out

        if return_aux:
            outputs.update({
                "encoded": encoded,
                "decoder_out": decoder_out,
                "recon_detail": recon_out,
            })

        return outputs

    def forward_fusion(
        self,
        ir: torch.Tensor,
        vis: torch.Tensor,
        return_aux: bool,
        return_reconstruction: bool,
        response_intervention: str = "none"
    ) -> Dict[str, Any]:
        """
        第二阶段：完整融合训练 / 测试阶段。

        该阶段：
            1. 提取 IR/VIS 浅层特征
            2. 得到 z_rt
            3. 分别解码 IR/VIS low/high features
            4. 使用 MRC 融合 low/high features
            5. 使用 OutputLayers + IDWT 得到融合图像
            6. 可选返回 recon_ir / recon_vis
        """
        encoded = self._encode_pair(ir, vis)

        e_ir_1 = encoded["ir"]["stem"]
        e_vis_1 = encoded["vis"]["stem"]

        z_rt, response_aux = self._extract_response(
            e_ir_1,
            e_vis_1,
            return_aux=return_aux,
        )

        # 保存原始 z_rt，方便后续调试或对比
        z_rt_raw = z_rt

        # --------------------------------------------------
        # Response intervention for ablation study
        # 实验1：response_intervention="zero" 时，将 z_rt 置零
        # --------------------------------------------------
        z_rt = self._apply_response_intervention(
            z_rt=z_rt,
            response_intervention=response_intervention,
        )

        decoder_out = self._decode_pair(encoded)

        d_l_f, d_h_f, mrc_aux = self._fuse_decoded_features(
            decoder_out=decoder_out,
            z_rt=z_rt,
            return_aux=return_aux,
        )

        fused_out = self._output_fused_image(
            d_l_f=d_l_f,
            d_h_f=d_h_f,
        )

        fused_pack = fused_out["fused"]
        high_aux = mrc_aux.get("high", {}) if isinstance(mrc_aux, dict) else {}

        outputs = {
            "stage": "fusion",

            "fused": fused_pack["image"],
            "fused_base": fused_pack.get(
                "base_image",
                fused_pack["image"],
            ),
            "fused_low": fused_pack["low"],
            "fused_high": fused_pack["high"],
            "fused_pre_calibration": fused_pack.get(
                "pre_calibration_image",
                fused_pack["image"],
            ),
            "output_residual": fused_pack.get(
                "output_residual",
                torch.zeros_like(fused_pack["image"]),
            ),
            "output_residual_logit": fused_pack.get(
                "output_residual_logit",
                torch.zeros_like(fused_pack["image"]),
            ),
            "output_residual_detail": fused_pack.get(
                "output_residual_detail",
                torch.zeros_like(fused_pack["image"]),
            ),
            "output_residual_mid": fused_pack.get(
                "output_residual_mid",
                torch.zeros_like(fused_pack["image"]),
            ),
            "output_residual_contrast": fused_pack.get(
                "output_residual_contrast",
                torch.zeros_like(fused_pack["image"]),
            ),
            "output_residual_ratio": fused_pack.get(
                "output_residual_ratio",
                fused_pack["image"].new_zeros([]),
            ),
            "output_residual_logit_ratio": fused_pack.get(
                "output_residual_logit_ratio",
                fused_pack["image"].new_zeros([]),
            ),
            "output_residual_abs_mean": fused_pack.get(
                "output_residual_abs_mean",
                fused_pack["image"].new_zeros([]),
            ),
            "output_residual_logit_abs_mean": fused_pack.get(
                "output_residual_logit_abs_mean",
                fused_pack["image"].new_zeros([]),
            ),
            "output_residual_detail_ratio": fused_pack.get(
                "output_residual_detail_ratio",
                fused_pack["image"].new_zeros([]),
            ),
            "output_residual_mid_ratio": fused_pack.get(
                "output_residual_mid_ratio",
                fused_pack["image"].new_zeros([]),
            ),
            "output_residual_contrast_ratio": fused_pack.get(
                "output_residual_contrast_ratio",
                fused_pack["image"].new_zeros([]),
            ),
            "output_residual_detail_abs_mean": fused_pack.get(
                "output_residual_detail_abs_mean",
                fused_pack["image"].new_zeros([]),
            ),
            "output_residual_mid_abs_mean": fused_pack.get(
                "output_residual_mid_abs_mean",
                fused_pack["image"].new_zeros([]),
            ),
            "output_residual_contrast_abs_mean": fused_pack.get(
                "output_residual_contrast_abs_mean",
                fused_pack["image"].new_zeros([]),
            ),
            "calibration_gain": fused_pack.get(
                "calibration_gain",
                fused_pack["image"].new_ones([]),
            ),
            "calibration_bias": fused_pack.get(
                "calibration_bias",
                fused_pack["image"].new_zeros([]),
            ),
            "high_complement_ratio": high_aux.get(
                "high_complement_ratio",
                fused_pack["image"].new_zeros([]),
            ),
            "high_complement_abs_mean": high_aux.get(
                "high_complement_abs_mean",
                fused_pack["image"].new_zeros([]),
            ),

            # z_rt 是干预后的反射—热响应表征。
            # 当 response_intervention="zero" 时，这里就是全零。
            "z_rt": z_rt,

            # z_rt_raw 是干预前的原始反射—热响应表征，便于调试。
            "z_rt_raw": z_rt_raw,

            "response_intervention": response_intervention,
            "response_aux": response_aux,
            "mrc_aux": mrc_aux,
        }

        if return_reconstruction:
            recon_out = self._reconstruct_modal_images(decoder_out)

            outputs.update({
                "recon_ir": recon_out["ir"]["image"],
                "recon_vis": recon_out["vis"]["image"],
            })

            if return_aux:
                outputs["recon_detail"] = recon_out

        if return_aux:
            outputs.update({
                "encoded": encoded,
                "decoder_out": decoder_out,
                "d_l_f_feat": d_l_f,
                "d_h_f_feat": d_h_f,
                "fused_detail": fused_out,
            })

        return outputs

    # =========================================================
    # Public forward
    # =========================================================

    def forward(
            self,
            ir: torch.Tensor,
            vis: torch.Tensor,
            stage: Optional[str] = None,
            return_aux: Optional[bool] = None,
            return_reconstruction: Optional[bool] = None,
            return_wavelet_detail: bool = False,
            response_intervention: str = "none",
    ) -> Dict[str, Any]:
        """
        Args:
            ir:
                [B, 1, H, W] 红外图像
            vis:
                [B, 1, H, W] 可见光图像
            stage:
                "pretrain_response" 或 "fusion"
            return_aux:
                是否返回中间特征
            return_reconstruction:
                fusion 阶段是否返回 recon_ir / recon_vis

        Returns:
            outputs: dict
        """
        if ir.shape != vis.shape:
            raise ValueError(
                f"ir and vis must have the same shape, got {ir.shape} and {vis.shape}."
            )

        if ir.dim() != 4:
            raise ValueError("ir and vis must be 4D tensors: [B, C, H, W].")

        if stage is None:
            stage = self.default_stage

        if return_aux is None:
            return_aux = self.return_aux_default

        if return_reconstruction is None:
            return_reconstruction = self.return_reconstruction_default

        if stage in {"pretrain", "pretrain_response", "response"}:
            return self.forward_pretrain_response(
                ir=ir,
                vis=vis,
                return_aux=return_aux,
                return_wavelet_detail=return_wavelet_detail,
            )

        if stage in {"fusion", "train_fusion", "test"}:
            return self.forward_fusion(
                ir=ir,
                vis=vis,
                return_aux=return_aux,
                return_reconstruction=return_reconstruction,
                response_intervention=response_intervention,
            )

        raise ValueError(
            f"Unsupported stage: {stage}. "
            f"Expected 'pretrain_response' or 'fusion'."
        )

    # =========================================================
    # Trainable stage control
    # =========================================================

    def set_train_stage(self, stage: str, freeze_response: Optional[bool] = None):
        """
        根据训练阶段设置 requires_grad。

        注意：
            这个函数只是辅助函数。
            如果你的 optimizer 已经创建，修改 requires_grad 后，
            最好重新创建 optimizer 或确保 optimizer 只包含 requires_grad=True 的参数。
        """
        # 先全部打开
        for p in self.parameters():
            p.requires_grad = True

        if stage in {"pretrain", "pretrain_response", "response"}:
            # 第一阶段不训练 MRC
            for p in self.mrc.parameters():
                p.requires_grad = False

        elif stage in {"fusion", "train_fusion"}:
            # 第二阶段默认全部训练
            if freeze_response is None:
                freeze_response = get_arg(self.args, "freeze_response_in_fusion", False)

            if freeze_response and self.response_extractor is not None:
                for p in self.response_extractor.parameters():
                    p.requires_grad = False
        else:
            raise ValueError(
                f"Unsupported training stage: {stage}. "
                f"Expected 'pretrain_response' or 'fusion'."
            )

        return self


if __name__ == "__main__":
    import gc
    import time

    def format_mb(num_bytes):
        return num_bytes / 1024 / 1024

    def print_cuda_memory(title, device):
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
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return total, trainable

    # -----------------------------
    # 1. Load args
    # -----------------------------
    json_path = "../params/default/fusion_network.json"

    if os.path.exists(json_path):
        args = GetArgs(json_path)
        print(f"Loaded config from: {json_path}")
    else:
        args = None
        print("Config file not found. Use default arguments.")

    # -----------------------------
    # 2. Device
    # -----------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if device.type == "cuda":
        print(f"GPU name: {torch.cuda.get_device_name(device)}")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    # -----------------------------
    # 3. Build model
    # -----------------------------
    model = SRCFusionNet(args=args).to(device)

    total_params, trainable_params = count_parameters(model)
    print(f"Total parameters    : {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # -----------------------------
    # 4. Test input
    # -----------------------------
    B = get_arg(args, "test_batch_size", 2)
    C = get_arg(args, "in_channels", 1)
    H = get_arg(args, "test_height", 128)
    W = get_arg(args, "test_width", 128)

    ir = torch.randn(B, C, H, W, device=device)
    vis = torch.randn(B, C, H, W, device=device)

    print_cuda_memory("After model and input initialization", device)

    # -----------------------------
    # 5. Stage 1: pretrain_response test
    # -----------------------------
    model.eval()

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    with torch.no_grad():
        start_time = time.time()

        out_pre = model(
            ir,
            vis,
            stage="pretrain_response",
            return_aux=False,
        )

        if device.type == "cuda":
            torch.cuda.synchronize(device)

        end_time = time.time()

    print("\n========== Stage 1: pretrain_response ==========")
    print("recon_ir :", tuple(out_pre["recon_ir"].shape))
    print("recon_vis:", tuple(out_pre["recon_vis"].shape))
    print("z_rt      :", None if out_pre["z_rt"] is None else tuple(out_pre["z_rt"].shape))
    print(f"Inference time: {(end_time - start_time) * 1000:.2f} ms")

    print_cuda_memory("Stage 1 inference memory usage", device)

    del out_pre
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # -----------------------------
    # 6. Stage 2: fusion test
    # -----------------------------
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    with torch.no_grad():
        start_time = time.time()

        out_fusion = model(
            ir,
            vis,
            stage="fusion",
            return_aux=False,
            return_reconstruction=True,
        )

        if device.type == "cuda":
            torch.cuda.synchronize(device)

        end_time = time.time()

    print("\n========== Stage 2: fusion ==========")
    print("fused    :", tuple(out_fusion["fused"].shape))
    print("recon_ir :", tuple(out_fusion["recon_ir"].shape))
    print("recon_vis:", tuple(out_fusion["recon_vis"].shape))
    print("z_rt      :", None if out_fusion["z_rt"] is None else tuple(out_fusion["z_rt"].shape))
    print(f"Inference time: {(end_time - start_time) * 1000:.2f} ms")

    print_cuda_memory("Stage 2 inference memory usage", device)

    del out_fusion
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # -----------------------------
    # 7. Training forward + backward test
    # -----------------------------
    model.train()
    model.set_train_stage("fusion")

    ir_train = torch.randn(B, C, H, W, device=device, requires_grad=True)
    vis_train = torch.randn(B, C, H, W, device=device, requires_grad=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    start_time = time.time()

    out_train = model(
        ir_train,
        vis_train,
        stage="fusion",
        return_aux=False,
        return_reconstruction=True,
    )

    loss = (
        out_train["fused"].mean()
        + 0.5 * out_train["recon_ir"].mean()
        + 0.5 * out_train["recon_vis"].mean()
    )

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    print_cuda_memory("Training forward memory usage", device)

    loss.backward()

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    end_time = time.time()

    print("\n========== Training Test ==========")
    print("fused:", tuple(out_train["fused"].shape))
    print("loss :", float(loss.detach().cpu()))
    print(f"Forward + backward time: {(end_time - start_time) * 1000:.2f} ms")

    print_cuda_memory("Training forward + backward memory usage", device)

    # -----------------------------
    # 8. Cleanup
    # -----------------------------
    model.zero_grad(set_to_none=True)

    del out_train, loss
    del ir, vis, ir_train, vis_train
    del model

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        print_cuda_memory("After cleanup", device)