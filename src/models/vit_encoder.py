"""
Wrapper around the 3D VisionTransformer from Neuro-JEPA.

The VisionTransformer, Block, PatchEmbed3D, positional embedding, and
masking utilities originate from that repository and are copied into
this repo under src/models/ and src/utils/ with updated import paths.
This wrapper file is written for this project.
"""

import torch.nn as nn
from src.models.vision_transformer import vit_tiny, vit_small

VIT_VARIANTS = {
    "vit_tiny": vit_tiny,
    "vit_small": vit_small,
}


class ViTEncoder(nn.Module):
    """
    Thin wrapper around the Neuro-JEPA VisionTransformer.

    Used in:
      - VoCo-ViT pretraining (output_mode global, mean-pooled representation)
      - JEPA pretraining (output_mode tokens, full token sequence)
      - ViTSegmentationModel finetuning (output_mode tokens)

    output_mode:
        "global"  returns (B, embed_dim) via mean pooling over tokens
        "tokens"  returns (B, N, embed_dim) full token sequence
    """

    def __init__(
        self,
        model_size="vit_tiny",
        crop_size=64,
        patch_size=16,
        in_chans=1,
        output_mode="global",
    ):
        super().__init__()
        assert (
            model_size in VIT_VARIANTS
        ), f"model_size must be one of {list(VIT_VARIANTS)}"
        self.output_mode = output_mode
        self.vit = VIT_VARIANTS[model_size](
            patch_size=patch_size,
            img_size=(crop_size, crop_size, crop_size),
            in_chans=in_chans,
            use_moe=False,
            use_rope=True,
            use_sdpa=True,
            use_activation_checkpointing=False,
        )
        self.embed_dim = self.vit.embed_dim
        self.patch_size = patch_size
        self.crop_size = crop_size

    def forward(self, x, masks=None):
        tokens, _ = self.vit(x, masks=masks)
        if self.output_mode == "global":
            return tokens.mean(dim=1)
        return tokens
