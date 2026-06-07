"""Detector adapters. All return float in [0, 1] = P(AI-generated)."""

# Concrete detector modules are implemented in Phase 4 (Detection).
# Listing imports here as stubs so the package structure is visible now.

from .fast_detectgpt import FastDetectGPTDetector  # P1 addition

__all__ = ["FastDetectGPTDetector"]
