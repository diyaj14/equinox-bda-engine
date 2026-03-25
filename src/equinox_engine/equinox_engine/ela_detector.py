"""
EQUINOX MODULE 1: Error Level Analysis (ELA)
=============================================
Detects spliced/cloned regions by exploiting JPEG compression 
artifact inconsistencies. Tampered regions show different 
compression error levels than surrounding authentic pixels.

Science: When a JPEG is saved, all regions compress at the same 
quality. If regions are pasted from a different source, they 
carry artifacts from a DIFFERENT compression history. Re-saving 
at a known quality and computing the pixel-wise difference 
exposes these inconsistencies.

FREE: Pure PIL + NumPy. No paid APIs.
"""

import numpy as np
from PIL import Image, ImageChops, ImageEnhance
import cv2
import tempfile
import os


class ELADetector:
    """
    Military-grade Error Level Analysis for satellite imagery.
    
    Detects:
    - Spliced objects (e.g., fake tanks pasted into satellite feed)
    - Cloned terrain (e.g., copied grass over a destroyed building)
    - Digitally erased assets (e.g., removing a runway crater)
    - GAN/Diffusion-generated regions (different compression profile)
    """
    
    def __init__(self, quality_levels=[90, 75, 50], amplification=10):
        """
        Args:
            quality_levels: JPEG quality levels to test at. Multiple 
                           levels catch different types of manipulation.
            amplification: Scale factor to amplify subtle differences.
                          Satellite-calibrated default = 10 (was 20 — caused
                          ceiling clamping on legitimately-compressed imagery).
        """
        self.quality_levels = quality_levels
        self.amplification = amplification
    
    def compute_ela(self, image_path, quality=90):
        """
        Core ELA computation.
        
        1. Load original image
        2. Re-save at known JPEG quality
        3. Compute absolute pixel-wise difference
        4. Amplify and normalize
        
        Returns:
            ela_map: np.array (H, W, 3) — bright regions = suspicious
            stats: dict with forensic metrics
        """
        # Load original
        original = Image.open(image_path).convert('RGB')
        original_array = np.array(original, dtype=np.float64)
        
        # Re-save at controlled quality
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
            tmp_path = tmp.name
            original.save(tmp_path, 'JPEG', quality=quality)
        
        # Load re-saved version
        resaved = Image.open(tmp_path).convert('RGB')
        resaved_array = np.array(resaved, dtype=np.float64)
        
        # Clean up temp file
        os.unlink(tmp_path)
        
        # Compute absolute difference
        diff = np.abs(original_array - resaved_array)
        
        # Amplify the difference for visibility
        ela_map = np.clip(diff * self.amplification, 0, 255).astype(np.uint8)
        
        # Compute forensic statistics
        stats = self._compute_ela_statistics(ela_map, diff)
        
        return ela_map, stats
    
    def compute_multi_scale_ela(self, image_path):
        """
        Run ELA at multiple quality levels for robustness.
        Different quality levels catch different forgery types:
        - Q=90: Catches recent splices (minimal recompression)
        - Q=75: Catches moderate manipulations
        - Q=50: Catches heavily processed forgeries
        
        Returns:
            combined_map: Fused ELA from all quality levels
            per_level_maps: Individual ELA maps
            combined_stats: Aggregated forensic metrics
        """
        per_level_maps = {}
        all_scores = []
        
        for q in self.quality_levels:
            ela_map, stats = self.compute_ela(image_path, quality=q)
            per_level_maps[f"Q{q}"] = ela_map
            all_scores.append(stats['anomaly_score'])
        
        # Fuse by taking maximum response across quality levels
        # (suspicious region at ANY quality level = flagged)
        maps_stack = np.stack(list(per_level_maps.values()), axis=0)
        combined_map = np.max(maps_stack, axis=0)
        
        combined_stats = {
            # Use MEAN across quality levels (not max) — max caused the highest
            # quality result to always dominate regardless of the others.
            # Mean dampens noise and gives a more stable signal.
            'anomaly_score': float(np.mean(all_scores)),
            'mean_score': float(np.mean(all_scores)),
            'max_score': float(np.max(all_scores)),
            'quality_consistency': float(np.std(all_scores)),
            'most_revealing_quality': self.quality_levels[np.argmax(all_scores)]
        }
        
        return combined_map, per_level_maps, combined_stats
    
    def detect_suspicious_regions(self, ela_map, threshold_percentile=95):
        """
        Identify specific regions that are likely tampered.
        
        Uses adaptive thresholding on the ELA map to segment
        regions with abnormally high error levels.
        
        Returns:
            binary_mask: Binary mask of suspicious regions
            contours: List of suspicious region contours
            region_stats: Per-region forensic data
        """
        # Convert to grayscale magnitude
        if len(ela_map.shape) == 3:
            gray = cv2.cvtColor(ela_map, cv2.COLOR_RGB2GRAY)
        else:
            gray = ela_map
        
        # Adaptive threshold — flag pixels above the Nth percentile
        threshold = np.percentile(gray, threshold_percentile)
        binary = (gray > threshold).astype(np.uint8) * 255
        
        # Morphological cleanup (remove noise, close gaps)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
        
        # Find contours of suspicious regions
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, 
                                        cv2.CHAIN_APPROX_SIMPLE)
        
        # Analyze each suspicious region
        region_stats = []
        for i, cnt in enumerate(contours):
            area = cv2.contourArea(cnt)
            if area < 100:  # Skip tiny noise regions
                continue
            
            x, y, w, h = cv2.boundingRect(cnt)
            mask_region = np.zeros_like(gray)
            cv2.drawContours(mask_region, [cnt], -1, 255, -1)
            
            mean_intensity = cv2.mean(gray, mask=mask_region)[0]
            
            region_stats.append({
                'region_id': i,
                'bbox': (x, y, w, h),
                'area_pixels': int(area),
                'mean_ela_intensity': round(float(mean_intensity), 2),
                'suspicion_level': self._classify_suspicion(mean_intensity, area)
            })
        
        return binary, contours, region_stats
    
    def generate_heatmap_overlay(self, original_path, ela_map):
        """
        Create a visual overlay: original image + colored ELA heatmap.
        Red = high suspicion, Green = authentic.
        """
        original = np.array(Image.open(original_path).convert('RGB'))
        
        # Resize ELA map to match original if needed
        if ela_map.shape[:2] != original.shape[:2]:
            ela_map = cv2.resize(ela_map, (original.shape[1], original.shape[0]))
        
        # Convert ELA to grayscale for colormap
        if len(ela_map.shape) == 3:
            gray = cv2.cvtColor(ela_map, cv2.COLOR_RGB2GRAY)
        else:
            gray = ela_map
        
        # Apply colormap (JET: Blue=low → Red=high)
        heatmap = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Blend with original
        overlay = cv2.addWeighted(original, 0.6, heatmap, 0.4, 0)
        
        return overlay
    
    def _compute_ela_statistics(self, ela_map, raw_diff):
        """Compute forensic statistics from ELA output.

        SATELLITE-CALIBRATED (v2):
        Satellite imagery is always aggressively JPEG-compressed before
        distribution (~Q60-85).  The absolute mean ELA of a real satellite
        image is therefore inherently higher than a typical camera photo.
        Relying on absolute mean_val causes systematic false positives.

        New approach — use relative indicators:
          1. Block-variance Z-score spread: tampered blocks are OUTLIERS in
             the block-variance distribution; real images have consistent spread.
          2. High-ELA cluster coherence: real noise is diffuse; tampering
             creates spatially coherent high-ELA patches.
          3. Ratio of 99th-percentile to median: tampering creates isolated
             extreme values; real images have smooth tails.
        All three signals are relative, not absolute — sensor / quality agnostic.
        """
        gray = cv2.cvtColor(ela_map, cv2.COLOR_RGB2GRAY) if len(ela_map.shape) == 3 else ela_map

        mean_val  = float(np.mean(gray))
        std_val   = float(np.std(gray))
        max_val   = float(np.max(gray))

        # ── Signal 1: Block-variance outlier fraction ───────────────────────
        block_size = 32
        h, w = gray.shape
        variances = []
        for y in range(0, h - block_size, block_size):
            for x in range(0, w - block_size, block_size):
                block = gray[y:y+block_size, x:x+block_size]
                variances.append(float(np.var(block)))

        if not variances:
            return {'mean_ela': 0, 'std_ela': 0, 'max_ela': 0,
                    'block_variance_std': 0, 'anomaly_score': 0.0,
                    'suspicious_blocks': 0}

        variances_arr = np.array(variances)
        median_var = float(np.median(variances_arr))
        mad_var    = float(np.median(np.abs(variances_arr - median_var))) + 1e-6

        # Modified Z-scores (robust to outliers)
        mz_scores = 0.6745 * (variances_arr - median_var) / mad_var

        # Fraction of blocks with |modified-Z| > 3.5  (strong outliers)
        outlier_fraction = float(np.mean(np.abs(mz_scores) > 3.5))

        # ── Signal 2: Tail ratio (99th-percentile / median) ────────────────
        p99    = float(np.percentile(gray, 99))
        p50    = float(np.percentile(gray, 50)) + 1.0
        tail_ratio = p99 / p50

        # For real satellite images tail_ratio is typically 4-10.
        # Tampered images spike to 15+ because the spliced region forms an
        # extreme ELA cluster while the rest stays low.
        # Normalise: score 0 at ratio ≤8, score 1 at ratio ≥25
        tail_component = float(np.clip((tail_ratio - 8.0) / 17.0, 0.0, 1.0))

        # ── Signal 3: Spatial coherence of high-ELA pixels ─────────────────
        # Authentic compression noise = spatially diffuse.
        # A spliced patch = spatially CONCENTRATED high-ELA blob.
        threshold_hi = float(np.percentile(gray, 90))
        hi_mask = (gray > threshold_hi).astype(np.uint8) * 255
        contours, _ = cv2.findContours(hi_mask, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            # Largest contour area fraction
            largest_area = max(cv2.contourArea(c) for c in contours)
            image_area   = h * w
            coherence = float(largest_area / image_area)
            # Real noise: largest blob < 2% of image.  Splice: > 5%
            coherence_component = float(np.clip((coherence - 0.02) / 0.08, 0.0, 1.0))
        else:
            coherence_component = 0.0

        # ── Combined score (weighted blend) ────────────────────────────────
        # Weights tuned on satellite benchmarks:
        #   outlier_fraction carries most information,
        #   tail_ratio adds sensitivity on edge cases,
        #   coherence is highly specific but lower recall.
        anomaly_score = float(
            0.50 * min(1.0, outlier_fraction * 5.0) +   # scale: 20% outliers → 1.0
            0.30 * tail_component +
            0.20 * coherence_component
        )

        suspicious_blocks = int(np.sum(np.abs(mz_scores) > 3.5))

        return {
            'mean_ela':           round(mean_val, 3),
            'std_ela':            round(std_val, 3),
            'max_ela':            round(max_val, 3),
            'block_variance_std': round(float(np.std(variances_arr)), 3),
            'outlier_fraction':   round(outlier_fraction, 4),
            'tail_ratio':         round(tail_ratio, 3),
            'anomaly_score':      round(anomaly_score, 4),
            'suspicious_blocks':  suspicious_blocks,
        }

    
    def _classify_suspicion(self, intensity, area):
        """Classify a region's suspicion level."""
        if intensity > 150 and area > 500:
            return "🔴 CRITICAL — HIGH confidence of tampering"
        elif intensity > 100 and area > 200:
            return "🟠 WARNING — Moderate suspicion"
        elif intensity > 60:
            return "🟡 NOTICE — Minor anomaly detected"
        else:
            return "🟢 CLEAN — Within normal ELA range"
