"""
KAIROS — Cancer Intelligence Platform
Clinical AI Assistant for Oncology

Version: 1.0
"""

__version__ = "1.0.0"
__author__ = "KAIROS Team"
__description__ = "Multi-task clinical AI platform for cancer intelligence"

from .core.kairos import Kairos
from .core.config import Config

__all__ = ["Kairos", "Config"]
