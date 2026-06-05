"""Basic unit tests for StyleForge."""

import pytest
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from styleforge.models import build_encoder, build_decoder, AdaIN


class TestEncoder:
    def test_vgg19_build(self):
        encoder = build_encoder("vgg19", pretrained=False)
        dummy = torch.randn(1, 3, 256, 256)
        out = encoder(dummy)
        assert out.shape[1] == 512

    def test_efficientnet_build(self):
        encoder = build_encoder("efficientnet", pretrained=False)
        dummy = torch.randn(1, 3, 256, 256)
        out = encoder(dummy)
        assert len(out.shape) == 4


class TestDecoder:
    def test_output_shape(self):
        decoder = build_decoder([256, 128, 64, 32], style_dim=512)
        dummy = torch.randn(1, 512, 32, 32)
        out = decoder(dummy)
        assert out.shape == (1, 3, 256, 256)


class TestAdaIN:
    def test_shape_preservation(self):
        adain = AdaIN(512)
        content = torch.randn(2, 512, 32, 32)
        style = torch.randn(2, 512, 32, 32)
        out = adain(content, style)
        assert out.shape == content.shape

    def test_alpha_zero_returns_content(self):
        adain = AdaIN(512)
        content = torch.randn(1, 512, 16, 16)
        style = torch.randn(1, 512, 16, 16)
        out = adain(content, style, alpha=0.0)
        assert torch.allclose(out, content, atol=1e-5)
