"""
ViT encoder with CNN upsampling decoder for segmentation.

# Shared between JEPA-ViT and VoCo-ViT finetuning on BraTS-MEN so that
# both methods use identical finetuning architecture and comparisons are fair.
# The ViT encoder wraps the Neuro-JEPA VisionTransformer:
#   NYUMedML/Neuro-JEPA (MIT License), https://github.com/NYUMedML/Neuro-JEPA
# The decoder is written for this project.
"""

import torch
import torch.nn as nn
from src.models.vit_encoder import ViTEncoder


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch),
            nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ViTSegmentationModel(nn.Module):
    """
    ViT encoder + 4-stage progressive upsampling decoder.

    Pretrained encoder weights from JEPA or VoCo-ViT are loaded via
    load_pretrained_weights() in src/utils/utils.py using the key remappings
    added there. If no checkpoint is given the model trains from scratch.
    """

    def __init__(
        self,
        model_size="vit_tiny",
        crop_size=96,
        patch_size=16,
        in_chans=1,
        num_classes=4,
    ):
        super().__init__()
        self.encoder = ViTEncoder(
            model_size=model_size,
            crop_size=crop_size,
            patch_size=patch_size,
            in_chans=in_chans,
            output_mode="tokens",
        )
        embed_dim = self.encoder.embed_dim
        n_per_side = crop_size // patch_size
        self.n_per_side = n_per_side
        self.embed_dim = embed_dim

        ch = [embed_dim, 256, 128, 64, 32]
        self.decoder = nn.ModuleList()
        for i in range(4):
            self.decoder.append(
                nn.Sequential(
                    nn.ConvTranspose3d(ch[i], ch[i + 1], kernel_size=2, stride=2),
                    ConvBlock(ch[i + 1], ch[i + 1]),
                )
            )

        self.seg_head = nn.Conv3d(ch[-1], num_classes, kernel_size=1)

    def forward(self, x):
        B = x.size(0)
        tokens = self.encoder(x)
        n = self.n_per_side
        feat = tokens.permute(0, 2, 1).reshape(B, self.embed_dim, n, n, n)
        for stage in self.decoder:
            feat = stage(feat)
        return self.seg_head(feat)
