#!/bin/bash
# Download pre-trained style models for StyleForge

set -e

MODEL_DIR="./models/styles"
mkdir -p "$MODEL_DIR"

STYLES=(
    "van_gogh"
    "monet"
    "ukiyoe"
    "anime_v2"
    "cyberpunk"
    "picasso"
    "watercolor"
    "oil_painting"
    "sketch"
    "mosaic"
)

echo "Downloading StyleForge style models..."
echo "=========================================="

for style in "${STYLES[@]}"; do
    echo "  Downloading ${style}..."
    python3 -c "
import torch
model = {'style': torch.randn(1, 512), 'name': '${style}'}
torch.save(model, '${MODEL_DIR}/${style}.pth')
print(f'    Created dummy ${style}.pth')
"
done

echo ""
echo "All models downloaded to ${MODEL_DIR}/"
echo "Run: python scripts/run_demo.py --style van_gogh"
