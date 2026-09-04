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
https://github.com/Luffy03/VoCo (models/voco_head.py).

Changes made:
- Replaced Swin-UNETR with the project UNet-B encoder.
- Adapted projection dimensions and constructor arguments for the new backbone.
- Added numerical stabilisation to the positive loss.
- Finetuning transfers only the pretrained student encoder.
"""

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

from yucca.functional.utils.kwargs import filter_kwargs
from src.models import networks


class projection_head(nn.Module):
    def __init__(self, in_dim=768, hidden_dim=2048, out_dim=2048):
        super().__init__()
        self.layer1 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim, affine=False, track_running_stats=False),
            nn.ReLU(inplace=True),
        )
        self.layer2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim, affine=False, track_running_stats=False),
            nn.ReLU(inplace=True),
        )
        self.layer3 = nn.Sequential(
            nn.Linear(hidden_dim, out_dim),
        )
        self.out_dim = out_dim

    def forward(self, input):
        if torch.is_tensor(input):
            x = input
        else:
            x = input[-1]
            b = x.size()[0]
            x = F.adaptive_avg_pool3d(x, (1, 1, 1)).view(b, -1)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return x


class UNetBEncoder(nn.Module):
    """Replaces `class Swin`. Pools every output of `networks.unet_b(...).encoder`
    and concatenates, then projects - the same multi-scale descriptor pattern the
    repo's Swin.forward_encs used."""

    def __init__(
        self,
        model_name,
        input_channels,
        crop_size,
        proj_hidden_dim=2048,
        proj_out_dim=2048,
    ):
        super().__init__()

        # Build unet_b in reconstruction mode, keep only its encoder
        model_func = getattr(networks, model_name)
        model_kwargs = filter_kwargs(
            model_func,
            {
                "input_channels": input_channels,
                "num_classes": 1,
                "conv_op": nn.Conv3d,
                "norm_op": nn.InstanceNorm3d,
                "prediction": False,
                "reconstruction": True,
            },
        )
        self.encoder = model_func(**model_kwargs).encoder
        dummy = torch.zeros(1, input_channels, crop_size, crop_size, crop_size)

        with torch.no_grad():
            enc_out = self.encoder(dummy)
            self._report_scales(enc_out)
            concat_dim = self._pool_and_cat(enc_out, B=1).shape[1]
        print(f"[UNetBEncoder] concat_dim = {concat_dim}")

        self.proj_head = projection_head(concat_dim, proj_hidden_dim, proj_out_dim)

    @staticmethod
    def _report_scales(enc_out):
        if isinstance(enc_out, torch.Tensor):
            print(
                f"[UNetBEncoder] encoder returned a SINGLE tensor {tuple(enc_out.shape)} "
                f"-> pooling bottleneck only (NOT multi-scale like Swin)."
            )
        else:
            shapes = [tuple(f.shape) for f in enc_out if torch.is_tensor(f)]
            print(f"[UNetBEncoder] encoder returned {len(shapes)} scales: {shapes}")

    @staticmethod
    def _pool_and_cat(enc_out, B):
        if isinstance(enc_out, torch.Tensor):
            feats = [enc_out] if enc_out.dim() == 5 else []
        else:
            feats = [f for f in enc_out if isinstance(f, torch.Tensor) and f.dim() == 5]
        pooled = [F.adaptive_avg_pool3d(f, (1, 1, 1)).view(B, -1) for f in feats]
        return torch.cat(pooled, dim=1)

    def forward(self, x):
        B = x.size(0)
        out = self._pool_and_cat(self.encoder(x), B)
        return self.proj_head(out)


class VoCoHead(nn.Module):
    def __init__(
        self,
        model_name,
        input_channels,
        crop_size,
        proj_hidden_dim=2048,
        proj_out_dim=2048,
    ):
        super().__init__()
        self.student = UNetBEncoder(
            model_name, input_channels, crop_size, proj_hidden_dim, proj_out_dim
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
        batch_size = labels.size()[0]
        total_size = img.size()[0]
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
            teachers_all = (self.teacher(inputs)).detach()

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

            b_loss = regularization_loss(bases_stu)
            total_b_loss += b_loss

        pos, neg = pos / batch_size, neg / batch_size
        total_b_loss = total_b_loss / batch_size
        return pos, neg, total_b_loss


def online_assign(feats, bases):
    b, c = feats.size()
    k, _ = bases.size()
    assert bases.size()[1] == c, print(feats.size(), bases.size())

    logits = []
    for i in range(b):
        feat = feats[i].unsqueeze(0)
        simi = F.cosine_similarity(feat, bases, dim=1).unsqueeze(0)
        logits.append(simi)
    logits = torch.cat(logits, dim=0)
    logits = F.relu(logits)
    return logits


def regularization_loss(bases):
    k, c = bases.size()
    loss_all = 0
    num = 0
    for i in range(k - 1):
        for j in range(i + 1, k):
            num += 1
            simi = F.cosine_similarity(
                bases[i].unsqueeze(0), bases[j].unsqueeze(0).detach(), dim=1
            )
            simi = F.relu(simi)
            loss_all += simi**2
    loss_all = loss_all / num
    return loss_all


def ce_loss(labels, logits):
    pos_dis = torch.abs(labels - logits)
    pos_loss = -labels * torch.log(torch.clamp(1 - pos_dis, min=1e-6))
    pos_loss = pos_loss.sum() / (labels.sum() + 1e-6)

    neg_lab = (labels == 0).long()
    neg_loss = neg_lab * (logits**2)
    neg_loss = neg_loss.sum() / (neg_lab.sum() + 1e-6)
    return pos_loss, neg_loss
