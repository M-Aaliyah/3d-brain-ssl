#!/usr/bin/env python
"""
Code taken from https://github.com/NYUMedML/Neuro-JEPA.

Changes made:
  - single channel / single modality (FOMO60k), data is a length-1 list.
  - cubic 96^3 crop + patch 16 so the tokeniser matches VoCo-ViT for a fair cross-method comparison. Grid 6^3=216.
  - MoE disabled (use_moe=False)
"""

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.vision_transformer import vit_tiny, vit_small, vit_base
from src.models.vit_predictor import vit_predictor
from src.utils.wrappers import MultiSeqWrapper, PredictorMultiSeqWrapper
from src.utils.jepa_loss import loss_fn

VIT = {"vit_tiny": vit_tiny, "vit_small": vit_small, "vit_base": vit_base}
EMBED = {"vit_tiny": 192, "vit_small": 384, "vit_base": 768}


@torch.no_grad()
def update_momentum(model: nn.Module, mom_model: nn.Module, m: float):
    """Taken from neurojepa/utils/misc.py"""
    for pq, pk in zip(model.parameters(), mom_model.parameters()):
        pk.data.mul_(m).add_((1.0 - m) * pq.detach().data)
    for (_nq, bq), (_nk, bk) in zip(model.named_buffers(), mom_model.named_buffers()):
        bk.data.copy_(bq.data)


class JEPAModel(nn.Module):
    def __init__(
        self,
        model_size="vit_tiny",
        img_size=(96, 96, 96),
        patch_size=(16, 16, 16),
        in_chans=1,
        pred_embed_dim=None,
        pred_depth=12,
        pred_num_heads=6,
        num_mask_scales=3,
        use_rope=True,
        uniform_power=True,
    ):
        super().__init__()
        embed_dim = EMBED[model_size]

        enc = VIT[model_size](
            patch_size=patch_size,
            img_size=img_size,
            in_chans=in_chans,
            use_moe=False,
            use_rope=use_rope,
            use_sdpa=True,
            uniform_power=uniform_power,
            use_activation_checkpointing=False,
        )
        self.encoder = MultiSeqWrapper(enc)
        self.target_encoder = MultiSeqWrapper(copy.deepcopy(enc))
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        if pred_embed_dim is None:
            pred_embed_dim = embed_dim // 2

        pred = vit_predictor(
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            predictor_embed_dim=pred_embed_dim,
            depth=pred_depth,
            num_heads=pred_num_heads,
            use_mask_tokens=True,
            num_mask_tokens=max(2, num_mask_scales),
            zero_init_mask_tokens=True,
            use_rope=use_rope,
            uniform_power=uniform_power,
        )
        self.predictor = PredictorMultiSeqWrapper(pred)
        self.embed_dim = embed_dim

    @torch.no_grad()
    def ema_update(self, m: float):
        update_momentum(self.encoder, self.target_encoder, m)

    def forward(
        self, img, masks_enc, masks_pred, fg_map=None, loss_exp=1.0, bg_weight=0.1
    ):
        """
        img        : (B, C, D, H, W)
        masks_enc  : list of `num_mask_scales` LongTensors (B, N_ctx)
        masks_pred : list of `num_mask_scales` LongTensors (B, N_pred)
        fg_map     : (B, N) float foreground map, or None
        Returns scalar loss. Mirrors engines/pretrain.py single-modality path.
        """
        data = [img]
        me = [masks_enc]
        mp = [masks_pred]

        with torch.no_grad():
            h = self.target_encoder(data)
            h = [F.layer_norm(hi, (hi.size(-1),)) for hi in h]

        z, _s = self.encoder(data, me)
        z = self.predictor(z, me, mp)
        loss = loss_fn(z, h, mp, loss_exp, fg_map=fg_map, bg_weight=bg_weight)
        return loss
