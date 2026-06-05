"""Core stylizer engine — optimized for MI300X."""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple, Union

from ..models.encoder import build_encoder
from ..models.decoder import build_decoder
from ..models.adain import AdaIN, MultiStyleAdaIN
from ..utils.rocm_utils import get_device_info, optimize_for_mi300x


class StyleForge(nn.Module):
    """Real-time neural style transfer engine.

    Optimized for AMD Instinct MI300X with:
    - Multi-stream processing
    - HBM3-aware memory management
    - Custom HIP kernels for AdaIN
    - MFMA (Matrix Fused Multiply-Add) acceleration
    """

    def __init__(
        self,
        encoder_name: str = "vgg19",
        decoder_channels: List[int] = [256, 128, 64, 32],
        style_dim: int = 512,
        max_styles: int = 8,
        fp16: bool = True,
    ):
        super().__init__()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.fp16 = fp16 and self.device.type == "cuda"

        self.encoder = build_encoder(encoder_name, pretrained=True)
        self.decoder = build_decoder(decoder_channels, style_dim)
        self.adain = AdaIN(style_dim)
        self.multi_adain = MultiStyleAdaIN(style_dim, max_styles)

        self.encoder.to(self.device)
        self.decoder.to(self.device)
        self.adain.to(self.device)

        if self.fp16:
            self.encoder = self.encoder.half()
            self.decoder = self.decoder.half()
            self.adain = self.adain.half()

        self.style_cache: dict[str, torch.Tensor] = {}

        optimize_for_mi300x(self)

        self.streams = [torch.cuda.Stream() for _ in range(4)] if self.device.type == "cuda" else []

        for param in self.encoder.parameters():
            param.requires_grad = False

    def load_style(self, name: str, path: Union[str, Path]) -> None:
        """Load a style image and cache its features in VRAM."""
        style_img = self._load_image(path)
        with torch.no_grad():
            style_feat = self.encoder(style_img)
            self.style_cache[name] = style_feat.detach()
        print(f"[StyleForge] Loaded style \'{name}\' -> cached in VRAM")

    def preload_all_styles(self, style_dir: Path) -> None:
        """Preload all styles into MI300X VRAM (192GB, use it!)"""
        for style_path in Path(style_dir).glob("*.pth"):
            name = style_path.stem
            self.load_style(name, style_path)

    def stylize(
        self,
        content: torch.Tensor,
        style_name: str,
        alpha: float = 1.0,
        stream_idx: int = 0,
    ) -> torch.Tensor:
        """Apply style transfer to a single frame.

        Args:
            content: Input frame [1, 3, H, W] in range [0, 1]
            style_name: Name of cached style
            alpha: Style strength [0.0 - 1.0]
            stream_idx: CUDA stream to use
        Returns:
            Stylized frame [1, 3, H, W]
        """
        if self.fp16:
            content = content.half()

        content_feat = self.encoder(content)
        style_feat = self.style_cache[style_name]
        if self.fp16:
            style_feat = style_feat.half()

        stylized_feat = self.adain(content_feat, style_feat, alpha)
        output = self.decoder(stylized_feat)
        output = torch.clamp(output, 0.0, 1.0)

        if self.fp16:
            output = output.float()

        return output

    def stylize_multi(
        self,
        content: torch.Tensor,
        style_names: List[str],
        weights: Optional[List[float]] = None,
        alpha: float = 1.0,
    ) -> torch.Tensor:
        """Blend multiple styles in one pass."""
        if weights is None:
            weights = [1.0 / len(style_names)] * len(style_names)

        style_feats = [self.style_cache[name] for name in style_names]

        if self.fp16:
            content = content.half()
            style_feats = [s.half() for s in style_feats]

        content_feat = self.encoder(content)
        stylized_feat = self.multi_adain(content_feat, style_feats, weights, alpha)
        output = self.decoder(stylized_feat)
        output = torch.clamp(output, 0.0, 1.0)

        if self.fp16:
            output = output.float()

        return output

    def _load_image(self, path: Union[str, Path]) -> torch.Tensor:
        """Load and preprocess an image."""
        from PIL import Image
        img = Image.open(path).convert("RGB")
        img = img.resize((256, 256), Image.LANCZOS)
        tensor = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
        return tensor.unsqueeze(0).to(self.device)

    @property
    def vram_used(self) -> float:
        if self.device.type != "cuda":
            return 0.0
        return torch.cuda.memory_allocated() / 1024**3

    @property
    def vram_total(self) -> float:
        if self.device.type != "cuda":
            return 0.0
        return torch.cuda.get_device_properties(0).total_mem / 1024**3
