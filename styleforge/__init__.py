"""ROCm StyleForge — Real-Time Neural Style Transfer for AMD Instinct MI300X"""

version = "0.2.0"
author = "Indie Developer"
license = "MIT"

from .engine.stylizer import StyleForge
from .engine.pipeline import Pipeline

__all__ = ["StyleForge", "Pipeline"]
