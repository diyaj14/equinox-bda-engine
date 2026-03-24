"""
Equinox Engine — forensic module registry.
Import the master verdict engine or individual modules directly.
"""

from .verdict_engine import EquinoxVerdictEngine        # master aggregator

# Tier 1 — ML Oracles
from .vit_classifier import SatelliteDeepfakeViT
from .splice_localizer import SpliceLocalizer
from .gan_fingerprint_detector import GANFingerprintDetector

# Tier 2 — Physics-based signals
from .ela_detector import ELADetector
from .copy_move_detector import CopyMoveDetector
from .noise_forensics import NoiseForensicsAnalyzer

# Tier 3 — Geometric / physical consistency
from .shadow_analyzer import ShadowConsistencyAnalyzer
from .object_geometry import ObjectGeometryAnalyzer

# Tier 4 — Spectral / provenance
from .frequency_analyzer import FrequencyAnalyzer
from .metadata_verifier import MetadataVerifier

__all__ = [
    'EquinoxVerdictEngine',
    # Tier 1
    'SatelliteDeepfakeViT',
    'SpliceLocalizer',
    'GANFingerprintDetector',
    # Tier 2
    'ELADetector',
    'CopyMoveDetector',
    'NoiseForensicsAnalyzer',
    # Tier 3
    'ShadowConsistencyAnalyzer',
    'ObjectGeometryAnalyzer',
    # Tier 4
    'FrequencyAnalyzer',
    'MetadataVerifier',
]
