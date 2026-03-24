"""
EQUINOX MASTER VERDICT ENGINE
===============================
Aggregates all forensic modules into a single, weighted verdict:

    ✅ VERIFIED AUTHENTIC
    or
    🔴 SPOOFED FEED DETECTED

This is the Zero-Trust Authenticity Stamp.

Module Roster (9 modules, weights sum to 1.00):

  TIER 1 — ML ORACLES (40%):
    vit               25%  (existing)
    splice_localizer  10%  (NEW)
    gan_fingerprint    5%  (NEW)

  TIER 2 — PHYSICS-BASED SIGNALS (40%):
    ela               18%  (existing)
    copy_move         12%  (existing)
    noise             10%  (existing)

  TIER 3 — GEOMETRIC / PHYSICAL CONSISTENCY (15%):
    shadow             8%  (existing)
    object_geometry    7%  (NEW)

  TIER 4 — SPECTRAL / PROVENANCE (5%):
    frequency          3%  (demoted — sanity-check only; GAN detector takes
                            conceptual ownership of AI frequency analysis)
    metadata           2%  (existing)
"""

import os
import numpy as np
import json
from datetime import datetime
import hashlib
from .ela_detector import ELADetector
from .shadow_analyzer import ShadowConsistencyAnalyzer
from .copy_move_detector import CopyMoveDetector
from .noise_forensics import NoiseForensicsAnalyzer
from .frequency_analyzer import FrequencyAnalyzer
from .metadata_verifier import MetadataVerifier
from .vit_classifier import SatelliteDeepfakeViT
from .splice_localizer import SpliceLocalizer
from .gan_fingerprint_detector import GANFingerprintDetector
from .object_geometry import ObjectGeometryAnalyzer


class EquinoxVerdictEngine:
    """
    Master aggregation engine that combines all forensic signals
    into a single military-grade authenticity verdict.
    
    Uses weighted scoring with configurable sensitivity levels:
    - PEACETIME: Lower sensitivity, fewer false positives
    - ELEVATED: Moderate sensitivity
    - WARTIME:  Maximum sensitivity, flag everything suspicious
    """
    
    # Module weights — RECALIBRATED per temp.txt v2 engineering analysis
    # 9-module roster with 3 new signals (splice, GAN fingerprint, object geometry)
    #
    # TIER 1 — ML ORACLES (40%)
    # TIER 2 — PHYSICS-BASED SIGNALS (40%)
    # TIER 3 — GEOMETRIC/PHYSICAL CONSISTENCY (15%)
    # TIER 4 — SPECTRAL/PROVENANCE (5%)
    WEIGHTS = {
        # Tier 1
        'vit':              0.25,  # Capped: single-point adversarial risk mitigated
        'splice':           0.10,  # NEW: pixel-level localizer; catches diffusion inpainting
        'gan_fingerprint':  0.05,  # NEW: learned FFT classifier; high-precision on AI patches
        # Tier 2
        'ela':              0.18,  # Strongest physics signal for JPEG satellite imagery
        'copy_move':        0.12,  # Critical for terrain-cloning; was silently 0% (fixed)
        'noise':            0.10,  # PRNU cross-source splice detector
        # Tier 3
        'shadow':           0.08,  # Condition-dependent; reduced from 12%
        'object_geometry':  0.07,  # NEW: perspective/scale consistency for pasted objects
        # Tier 4
        'frequency':        0.03,  # DEMOTED to sanity-check; GAN detector takes ownership
        'metadata':         0.02,  # Low trust (easily stripped)
    }
    # Total = 1.00 ✅

    # Sensitivity thresholds — recalibrated upward slightly since copy_move now contributes,
    # which will shift genuine tamper scores higher.
    # Score < low  → AUTHENTIC
    # Score [low,high] → INCONCLUSIVE (manual review required)
    # Score > high → SPOOFED
    THRESHOLDS = {
        'PEACETIME': {'low': 0.42, 'high': 0.65},  # Lenient — trusted imagery source
        'ELEVATED':  {'low': 0.22, 'high': 0.48},  # Balanced — default, recommended
        'WARTIME':   {'low': 0.15, 'high': 0.35},  # Maximum sensitivity — flag all suspicious
    }
    
    def __init__(self, sensitivity='ELEVATED'):
        """
        Args:
            sensitivity: 'PEACETIME', 'ELEVATED', or 'WARTIME'
        """
        self.sensitivity = sensitivity
        self.low_threshold = self.THRESHOLDS[sensitivity]['low']
        self.high_threshold = self.THRESHOLDS[sensitivity]['high']
        self.threshold = self.low_threshold  # backward compat
        
        # Initialize all modules (ALL FREE)
        self.ela = ELADetector(quality_levels=[90, 75, 50])
        self.shadow = ShadowConsistencyAnalyzer()
        self.copy_move = CopyMoveDetector()
        self.noise = NoiseForensicsAnalyzer()
        self.frequency = FrequencyAnalyzer()
        self.metadata = MetadataVerifier()

        # NEW Tier-1 modules
        self.splice = SpliceLocalizer()
        self.gan_fingerprint = GANFingerprintDetector()

        # NEW Tier-3 module
        self.object_geometry = ObjectGeometryAnalyzer()
        
        # Initialize ViT (Supreme Judge)
        # Search for model in local paths
        model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'equinox_vit_best.pth')
        if os.path.exists(model_path):
            self.vit = SatelliteDeepfakeViT(model_path=model_path)
            self.has_vit = True
        else:
            self.vit = None
            self.has_vit = False
    
    def analyze(self, image_path):
        """
        FULL ANALYSIS PIPELINE

        Run all 9 forensic modules (6 existing + 3 new), aggregate scores,
        and issue the final Zero-Trust stamp.

        Returns:
            verdict: dict with complete analysis + final stamp
        """
        results = {}
        scores = {}
        visualizations = {}
        
        # Generate cryptographic hash of input image
        image_hash = self._compute_hash(image_path)
        
        # ============ MODULE 0: ViT (Supreme Judge) ============
        if self.has_vit:
            try:
                prediction, vit_score = self.vit.predict(image_path)
                attn_map = self.vit.generate_attention_map(image_path)
                
                results['vit'] = {
                    'prediction': 'AI_GENERATED' if prediction == 1 else 'AUTHENTIC',
                    'prob_fake': vit_score,
                    'verdict': f"{'🔴' if prediction == 1 else '✅'} ViT: {vit_score:.1%} AI Probability"
                }
                scores['vit'] = vit_score
                visualizations['vit_attention'] = attn_map
            except Exception as e:
                results['vit'] = {'error': str(e)}
                scores['vit'] = 0.0
        else:
            results['vit'] = {'status': 'MODEL_NOT_LOADED'}
            scores['vit'] = 0.0 # Don't penalize if model is missing during dev
            
        # ============ MODULE 1: ELA ============
        try:
            ela_combined, ela_per_level, ela_stats = self.ela.compute_multi_scale_ela(image_path)
            ela_binary, ela_contours, ela_regions = self.ela.detect_suspicious_regions(ela_combined)
            ela_overlay = self.ela.generate_heatmap_overlay(image_path, ela_combined)
            
            # Score: base ELA score + small penalty for verified critical regions
            # Critical region penalty capped at 0.20 to prevent unbounded inflation
            critical_regions = [r for r in ela_regions if 'CRITICAL' in r.get('suspicion_level', '')]
            ela_score = min(1.0, ela_stats['anomaly_score'] + min(0.20, len(critical_regions) * 0.07))
            
            results['ela'] = {'stats': ela_stats, 'regions': ela_regions}
            scores['ela'] = ela_score
            visualizations['ela_heatmap'] = ela_overlay
            visualizations['ela_binary'] = ela_binary
        except Exception as e:
            results['ela'] = {'error': str(e)}
            scores['ela'] = 0.5  # Unknown = moderate suspicion
        
        # ============ MODULE 2: SHADOW ============
        try:
            shadow_result, shadow_vis = self.shadow.full_shadow_analysis(image_path)
            
            shadow_score = 0.0
            if not shadow_result['overall_consistent']:
                shadow_score = 0.8
                outliers = shadow_result['direction_analysis'].get('outlier_count', 0)
                shadow_score = min(1.0, shadow_score + outliers * 0.1)
            
            results['shadow'] = shadow_result
            scores['shadow'] = shadow_score
            visualizations['shadow_analysis'] = shadow_vis
        except Exception as e:
            results['shadow'] = {'error': str(e)}
            scores['shadow'] = 0.0
        
        # ============ MODULE 3: COPY-MOVE ============
        try:
            clone_regions, clone_mask, clone_vis, clone_stats = self.copy_move.detect(image_path)
            
            # Scoring — recalibrated for RANSAC-validated clusters (v2).
            # Each cluster now survives:
            #   (a) Hamming distance < 35 (tight descriptor match)
            #   (b) Spatial distance > 100 px (not nearby texture)
            #   (c) RANSAC homography with ≥6 inliers (geometrically consistent)
            # This makes each cluster far more meaningful than before.
            # 0 = definitely clean, 1 = borderline, 2+ = suspicious, 3+ = strong
            if len(clone_regions) == 0:
                clone_score = 0.0
            elif len(clone_regions) == 1:
                clone_score = 0.15   # One RANSAC cluster: slightly suspicious
            elif len(clone_regions) == 2:
                clone_score = 0.40   # Two validated clusters: moderately suspicious
            else:
                clone_score = min(1.0, 0.60 + (len(clone_regions) - 3) * 0.15)
            
            results['copy_move'] = clone_stats
            scores['copy_move'] = clone_score
            visualizations['copy_move'] = clone_vis
        except Exception as e:
            results['copy_move'] = {'error': str(e)}
            scores['copy_move'] = 0.0
        
        # ============ MODULE 4: NOISE ============
        try:
            noise_heatmap, noise_anomaly, noise_stats = self.noise.analyze_noise_consistency(image_path)
            
            # Score: anomaly_ratio * 2 (was *5 which caused 20% blocks = max score).
            # Real compressed JPEGs often have 25-35% variance-anomalous blocks naturally.
            # New scale: 50% anomalous blocks = score of 1.0
            noise_score = min(1.0, noise_stats['anomaly_ratio'] * 2.0)
            
            results['noise'] = noise_stats
            scores['noise'] = noise_score
            visualizations['noise_heatmap'] = noise_heatmap
        except Exception as e:
            results['noise'] = {'error': str(e)}
            scores['noise'] = 0.0
        
        # ============ MODULE 5: FREQUENCY (DEMOTED — sanity-check only, 3%) ============
        # The heuristic FFT/DCT module is kept as a lightweight sanity check.
        # Its conceptual role as an AI-frequency detector is now owned by
        # MODULE 7 (GAN fingerprint).  Score formula is deliberately conservative
        # to avoid FPs on man-made structures (runways, buildings).
        try:
            spectrum_vis, spectrum_mag = self.frequency.compute_fft_spectrum(image_path)
            periodic_result = self.frequency.detect_periodic_artifacts(spectrum_mag)
            dct_heatmap, dct_stats = self.frequency.dct_block_analysis(image_path)

            # Conservative scoring: only peaks >5 AND anomalous DCT >25% trigger score
            freq_score = min(1.0,
                max(0.0, periodic_result['num_spectral_peaks'] - 5) * 0.06 +
                max(0.0, (dct_stats['anomalous_block_ratio'] - 0.25)) * 1.5)

            results['frequency'] = {**periodic_result, **dct_stats}
            scores['frequency'] = freq_score
            visualizations['fft_spectrum'] = spectrum_vis
            visualizations['dct_heatmap'] = dct_heatmap
        except Exception as e:
            results['frequency'] = {'error': str(e)}
            scores['frequency'] = 0.0

        # ============ MODULE 7: SPLICE LOCALIZER (NEW — 10%) ============
        try:
            splice_result = self.splice.localize(image_path)

            splice_score = splice_result['score']

            results['splice'] = {
                'tamper_ratio': splice_result['tamper_ratio'],
                'confidence':   splice_result['confidence'],
                'num_regions':  len(splice_result['bbox_list']),
                'method':       splice_result['method'],
                'verdict':      splice_result['verdict'],
            }
            scores['splice'] = splice_score
            visualizations['splice_overlay']  = splice_result.get('overlay')
            visualizations['splice_anomaly']  = splice_result.get('anomaly_map')
            visualizations['splice_mask']     = splice_result.get('tamper_mask')
        except Exception as e:
            results['splice'] = {'error': str(e)}
            scores['splice'] = 0.0

        # ============ MODULE 8: GAN FINGERPRINT DETECTOR (NEW — 5%) ============
        try:
            gan_result = self.gan_fingerprint.analyze(image_path)

            # GAN score is already [0,1]
            gan_score = gan_result['score']

            results['gan_fingerprint'] = {
                'score':          gan_result['score'],
                'num_suspicious': gan_result['num_suspicious'],
                'total_tiles':    gan_result['total_tiles'],
                'method':         gan_result['method'],
                'verdict':        gan_result['verdict'],
            }
            scores['gan_fingerprint'] = gan_score
        except Exception as e:
            results['gan_fingerprint'] = {'error': str(e)}
            scores['gan_fingerprint'] = 0.0

        # ============ MODULE 9: OBJECT GEOMETRY (NEW — 7%) ============
        try:
            geom_result = self.object_geometry.analyze(image_path)

            geom_score = geom_result['score']

            results['object_geometry'] = {
                'vp_found':             geom_result['vp_found'],
                'vanishing_point':      geom_result['vanishing_point'],
                'tilt_angle_deg':       geom_result['tilt_angle_deg'],
                'total_objects':        geom_result['total_objects'],
                'inconsistent_objects': len(geom_result['inconsistent_objects']),
                'verdict':              geom_result['verdict'],
            }
            scores['object_geometry'] = geom_score
            visualizations['geometry_overlay'] = geom_result.get('visualisation')
        except Exception as e:
            results['object_geometry'] = {'error': str(e)}
            scores['object_geometry'] = 0.0
        
        # ============ MODULE 6: METADATA ============
        try:
            meta_result = self.metadata.verify_integrity(image_path)
            
            # Metadata score: only count confirmed red flags (editing software, mismatched format).
            # Missing EXIF and missing timestamps are NOT suspicious for satellite imagery
            # (satellite providers routinely strip EXIF before distribution).
            real_red_flags = meta_result.get('red_flag_count', 0)
            meta_score = min(1.0, real_red_flags * 0.30)
            
            results['metadata'] = {k: v for k, v in meta_result.items() if k != 'metadata_fields'}
            scores['metadata'] = meta_score
        except Exception as e:
            results['metadata'] = {'error': str(e)}
            scores['metadata'] = 0.0
        
        # ============ WEIGHTED AGGREGATION ============
        weighted_score = sum(
            scores.get(module, 0) * weight
            for module, weight in self.WEIGHTS.items()
        )

        # ── Cross-Tier Corroboration Floor ────────────────────────────────────
        # Problem: individually-weighted modules with small weights (shadow=8%,
        # objgeom=7%) cannot push the score past the SPOOFED threshold even
        # when they fire at 1.0, if higher-weight modules (ELA, CopyMove) are
        # correctly silent on sophisticated AI-generated fakes.
        #
        # Fix: when two or more INDEPENDENT forensic domains simultaneously
        # fire with high confidence (>0.65), the probability of simultaneous
        # false-positives across different signal spaces is negligible.
        # Enforce a score floor based on how many tiers corroborate.
        #
        # Signal tiers (completely independent physics):
        #   ML oracle    (ViT, Splice, GAN-FFT)  — learned statistical patterns
        #   Physics      (ELA, CopyMove, Noise)   — compression/sensor artifacts
        #   Geometry     (Shadow, ObjGeometry)    — light/perspective physics
        #   Spectral     (Frequency, Metadata)    — frequency domain / provenance
        CORROBORATION_TIERS = {
            'ml':       ['vit', 'splice', 'gan_fingerprint'],
            'physics':  ['ela', 'copy_move', 'noise'],
            'geometry': ['shadow', 'object_geometry'],
            'spectral': ['frequency', 'metadata'],
        }
        # A tier is considered "firing" if ANY of its modules exceeds 0.60.
        # Using 0.60 avoids background model noise (like ViT~0.51) from triggering
        # corroboration on real images.
        TIER_FIRE_THRESH = 0.60
        tiers_firing = [
            tier
            for tier, modules in CORROBORATION_TIERS.items()
            if any(scores.get(m, 0.0) >= TIER_FIRE_THRESH for m in modules)
        ]

        if len(tiers_firing) >= 3:
            # Universal Tier Corroboration
            weighted_score = max(weighted_score, 0.70)
        elif len(tiers_firing) == 2:
            # 2-Tier Cross-Corroboration (e.g., Geometry + Spectral both fail)
            weighted_score = max(weighted_score, 0.52)
        else:
            # Single-tier special case: Shadow + ObjGeometry are orthogonal physics
            # (light direction analysis vs perspective geometry are fully independent).
            # If BOTH fire simultaneously at high confidence, treat as 2-tier evidence.
            shadow_score  = scores.get('shadow', 0.0)
            objgeom_score = scores.get('object_geometry', 0.0)
            if shadow_score > 0.80 and objgeom_score > 0.80:
                # Both geometry sub-modules highly confident → floor at 0.52
                weighted_score = max(weighted_score, 0.52)

        # Clamp to [0, 1]
        weighted_score = float(min(1.0, max(0.0, weighted_score)))

        # Final 3-tier verdict
        if weighted_score > self.high_threshold:
            verdict_label = '🔴 SPOOFED FEED DETECTED'
        elif weighted_score > self.low_threshold:
            verdict_label = '🟡 INCONCLUSIVE — MANUAL REVIEW REQUIRED'
        else:
            verdict_label = '✅ VERIFIED AUTHENTIC'
        
        verdict = {
            'timestamp': datetime.utcnow().isoformat() + 'Z',
            'image_hash_sha256': image_hash,
            'sensitivity_level': self.sensitivity,
            'threshold': self.threshold,
            
            # === THE STAMP ===
            'VERDICT': verdict_label,
            'tamper_probability': round(float(weighted_score), 4),
            'confidence': self._confidence_label(weighted_score),
            
            # Per-module breakdown
            'module_scores': {k: round(float(v), 4) for k, v in scores.items()},
            'module_details': results,

            # Per-module verdicts (human readable)
            'module_verdicts': {
                # Tier 1 — ML Oracles
                'ViT':           results.get('vit', {}).get('verdict', 'N/A'),
                'Splice':        results.get('splice', {}).get('verdict', 'N/A'),
                'GANFingerprint':results.get('gan_fingerprint', {}).get('verdict', 'N/A'),
                # Tier 2 — Physics
                'ELA':           results.get('ela', {}).get('stats', {}).get('anomaly_score', 'N/A'),
                'CopyMove':      results.get('copy_move', {}).get('verdict', 'N/A'),
                'Noise':         results.get('noise', {}).get('verdict', 'N/A'),
                # Tier 3 — Geometry
                'Shadow':        results.get('shadow', {}).get('overall_verdict', 'N/A'),
                'ObjGeometry':   results.get('object_geometry', {}).get('verdict', 'N/A'),
                # Tier 4 — Spectral/Provenance
                'Frequency':     results.get('frequency', {}).get('verdict', 'N/A'),
                'Metadata':      results.get('metadata', {}).get('verdict', 'N/A'),
            }
        }
        
        return verdict, visualizations
    
    def generate_report_text(self, verdict):
        """
        Generate a military-formatted text BDA authenticity report.
        """
        v = verdict
        report = f"""
╔══════════════════════════════════════════════════════════════╗
║           EQUINOX — ZERO-TRUST AUTHENTICITY ENGINE          ║
║                   CLASSIFICATION: RESTRICTED                 ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  TIMESTAMP:    {v['timestamp']}                              
║  IMAGE HASH:   {v['image_hash_sha256'][:32]}...              
║  SENSITIVITY:  {v['sensitivity_level']}                      
║  THRESHOLD:    {v['threshold']}                              
║                                                              ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  ██████████████████████████████████████████████████████████  ║
║  ██  VERDICT: {v['VERDICT']:^44s}  ██  ║
║  ██████████████████████████████████████████████████████████  ║
║                                                              ║
║  Tamper Probability:  {v['tamper_probability']:.1%}           
║  Confidence Level:    {v['confidence']}                      
║                                                              ║
╠══════════════════════════════════════════════════════════════╣
║  MODULE BREAKDOWN (9 modules):                               ║
║  ┌──────────────────┬──────────┬────────────────────────┐   ║
║  │ Module           │ Score    │ Status                 │   ║
║  │ (Tier/Weight)    │          │                        │   ║
║  ├──────────────────┼──────────┼────────────────────────┤   ║"""
        
        MODULE_LABELS = {
            'vit':             'ViT (T1 25%)',
            'splice':          'Splice (T1 10%)',
            'gan_fingerprint': 'GAN-FFT (T1  5%)',
            'ela':             'ELA (T2 18%)',
            'copy_move':       'CopyMove (T2 12%)',
            'noise':           'Noise/PRNU (T2 10%)',
            'shadow':          'Shadow (T3  8%)',
            'object_geometry': 'ObjGeom (T3  7%)',
            'frequency':       'Freq-DCT (T4  3%)',
            'metadata':        'Metadata (T4  2%)',
        }
        for module, score in v['module_scores'].items():
            label  = MODULE_LABELS.get(module, module.upper())
            status = "🔴 FAIL" if score > 0.5 else "🟡 WARN" if score > 0.25 else "✅ PASS"
            report += f"\n║  │ {label:18s} │ {score:8.4f} │ {status:22s} │   ║"
        
        report += f"""
║  └──────────────────┴──────────┴────────────────────────┘   ║
╠══════════════════════════════════════════════════════════════╣
║  RECOMMENDATION:                                             ║
║  {'USE WITH CAUTION — Verify via secondary ISR source' if v['tamper_probability'] > 0.3 else 'IMAGE CLEARED FOR BDA PROCESSING':56s}  ║
╚══════════════════════════════════════════════════════════════╝
"""
        return report
    
    def _compute_hash(self, image_path):
        """Compute SHA-256 hash of input image for provenance tracking."""
        sha256_hash = hashlib.sha256()
        with open(image_path, 'rb') as f:
            for block in iter(lambda: f.read(4096), b''):
                sha256_hash.update(block)
        return sha256_hash.hexdigest()
    
    def _confidence_label(self, score):
        if score > 0.8 or score < 0.15:
            return "HIGH"
        elif score > 0.6 or score < 0.25:
            return "MODERATE"
        else:
            return "LOW — Recommend manual verification"
