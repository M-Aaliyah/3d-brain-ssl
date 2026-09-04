# Copyright 2020 - 2022 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
VoCo pretraining head adapted from:
https://github.com/Luffy03/VoCo

Changes made:
- Replaced Swin-UNETR with the project ViT-Tiny encoder.
- Reused the VoCo projection head, assignment and loss functions.
- Finetuning transfers only the pretrained student encoder.
"""

import copy
import torch
import torch.nn as nn

from src.models.vit_encoder import ViTEncoder
from src.models.voco_head_unetb import (
    projection_head,
    online_assign,
    regularization_loss,
    ce_loss,
)


class ViTVoCoEncoder(nn.Module):
    """ViT encoder + VoCo projection head."""

    def __init__(
        self,
        model_size="vit_tiny",
        crop_size=64,
        patch_size=16,
        in_chans=1,
        proj_hidden_dim=2048,
        proj_out_dim=2048,
    ):
        super().__init__()
        self.encoder = ViTEncoder(
            model_size=model_size,
            crop_size=crop_size,
            patch_size=patch_size,
            in_chans=in_chans,
            output_mode="global",
        )
        self.proj_head = projection_head(
            in_dim=self.encoder.embed_dim,
            hidden_dim=proj_hidden_dim,
            out_dim=proj_out_dim,
        )

    def forward(self, x):
        feat = self.encoder(x)
        assert feat.dim() == 2, (
            f"ViTEncoder(output_mode='global') must return [B, embed_dim]; "
            f"got {tuple(feat.shape)}"
        )
        return self.proj_head(feat)


class VoCoHeadViT(nn.Module):
    def __init__(
        self,
        model_size="vit_tiny",
        crop_size=64,
        patch_size=16,
        in_chans=1,
        proj_hidden_dim=2048,
        proj_out_dim=2048,
    ):
        super().__init__()
        self.student = ViTVoCoEncoder(
            model_size=model_size,
            crop_size=crop_size,
            patch_size=patch_size,
            in_chans=in_chans,
            proj_hidden_dim=proj_hidden_dim,
            proj_out_dim=proj_out_dim,
        )
        self.teacher = copy.deepcopy(self.student)
        for p in self.teacher.parameters():
            p.requires_grad_(False)

    def encoder_state_dict(self):
        """Weights to transfer at finetuning: the trained student encoder only.
        Projection head and EMA teacher are intentionally excluded, so the
        finetuning model receives just the pretrained encoder and trains it
        unfrozen."""
        return self.student.encoder.state_dict()

    @torch.no_grad()
    def _EMA_update_encoder_teacher(self):
        momentum = 0.9
        for param, param_t in zip(self.student.parameters(), self.teacher.parameters()):
            param_t.data = momentum * param_t.data + (1.0 - momentum) * param.data

    def forward(self, img, crops, labels):
        batch_size = labels.size(0)
        total_size = img.size(0)
        sw_size = total_size // batch_size
        n_bases = labels.size(-1)
        pos, neg, total_b_loss = 0.0, 0.0, 0.0

        if hasattr(img, "as_tensor"):
            img = img.as_tensor()
        if hasattr(crops, "as_tensor"):
            crops = crops.as_tensor()

        inputs = torch.cat([img, crops], dim=0)

        students_all = self.student(inputs)
        self._EMA_update_encoder_teacher()
        with torch.no_grad():
            teachers_all = self.teacher(inputs).detach()

        x_stu_all, bases_stu_all = students_all[:total_size], students_all[total_size:]
        x_tea_all, bases_tea_all = teachers_all[:total_size], teachers_all[total_size:]

        for i in range(batch_size):
            label = labels[i]

            x_stu = x_stu_all[i * sw_size : (i + 1) * sw_size]
            bases_stu = bases_stu_all[i * n_bases : (i + 1) * n_bases]
            x_tea = x_tea_all[i * sw_size : (i + 1) * sw_size]
            bases_tea = bases_tea_all[i * n_bases : (i + 1) * n_bases]

            logits1 = online_assign(x_stu, bases_tea)
            logits2 = online_assign(x_tea, bases_stu)
            logits = (logits1 + logits2) * 0.5

            pos_loss, neg_loss = ce_loss(label, logits)
            pos += pos_loss
            neg += neg_loss
            total_b_loss += regularization_loss(bases_stu)

        return pos / batch_size, neg / batch_size, total_b_loss / batch_size
