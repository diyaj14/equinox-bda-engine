"""
EQUINOX MODULE 4: Sensor Noise Pattern Analysis
=================================================
Every camera sensor has a unique noise pattern (like a fingerprint).
When pixels from a different source are pasted in, the noise 
pattern is disrupted in the tampered region.

Science: Photo-Response Non-Uniformity (PRNU) is inherent to 
each sensor. Spliced regions from a different sensor will have 
a different noise profile, detectable via local noise variance analysis.

FREE: NumPy + OpenCV median filter. No paid dependencies.
"""

import numpy as np
import cv2


class NoiseForensicsAnalyzer:
    """
    Analyzes sensor noise patterns to detect spliced/tampered regions
    from different sources.
    """
    
    def __init__(self, block_size=64, noise_threshold_factor=2.0):
        self.block_size = block_size
        self.noise_threshold_factor = noise_threshold_factor
    
    def extract_noise_residual(self, image_path):
        """
        Extract the noise residual from an image.
        
        Noise = Original - Denoised
        
        The residual captures sensor-specific noise patterns that
        are disrupted by manipulation.
        """
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if len(image.shape) > 2:
            image = np.squeeze(image)
        image = image.astype(np.float64)
        
        # Denoise using median filter (preserves edges, removes noise)
        denoised = cv2.medianBlur(image.astype(np.uint8), 3).astype(np.float64)

        
        # Alternative: Gaussian denoising for different noise types
        denoised_gauss = cv2.GaussianBlur(image, (3, 3), 0.8).astype(np.float64)
        
        # Noise residual
        noise_median = image - denoised
        noise_gauss = image - denoised_gauss
        
        # Combined noise residual (captures more manipulation types)
        noise_combined = (noise_median + noise_gauss) / 2
        
        return noise_combined, noise_median, noise_gauss
    
    def analyze_noise_consistency(self, image_path):
        """
        Analyze block-wise noise variance to detect inconsistencies.
        
        Uniform noise variance across blocks = authentic
        Anomalous blocks with different variance = tampered
        
        Returns:
            noise_map: Block-level variance heatmap
            anomaly_mask: Binary mask of anomalous blocks
            stats: Forensic statistics
        """
        noise, _, _ = self.extract_noise_residual(image_path)
        h, w = noise.shape
        # Dynamically adjust block size for smaller imagery
        bs = min(self.block_size, min(h, w) // 4)
        if bs < 8:
            bs = 8
            
        # Compute variance for each block
        grid_h = max(1, h // bs)
        grid_w = max(1, w // bs)
        variance_map = np.zeros((grid_h, grid_w))
        kurtosis_map = np.zeros((grid_h, grid_w))
        
        for gy in range(grid_h):
            for gx in range(grid_w):
                block = noise[gy*bs:(gy+1)*bs, gx*bs:(gx+1)*bs]
                variance_map[gy, gx] = np.var(block)
                
                # Kurtosis — measures if noise distribution is Gaussian
                # Real sensor noise is approximately Gaussian
                # Tampered noise often has non-Gaussian characteristics
                mean_val = np.mean(block)
                std_val = np.std(block) + 1e-8
                kurtosis_map[gy, gx] = np.mean(((block - mean_val) / std_val) ** 4) - 3
        
        # Detect anomalous blocks
        global_var_mean = np.mean(variance_map)
        global_var_std = np.std(variance_map)
        
        # Blocks with variance significantly different from global mean
        anomaly_mask = np.abs(variance_map - global_var_mean) > (
            self.noise_threshold_factor * global_var_std)
        
        # Kurtosis anomalies (non-Gaussian noise)
        kurtosis_mean = np.mean(kurtosis_map)
        kurtosis_std = np.std(kurtosis_map)
        kurtosis_anomaly = np.abs(kurtosis_map - kurtosis_mean) > (2.0 * kurtosis_std)
        
        # Combined anomaly
        combined_anomaly = np.logical_or(anomaly_mask, kurtosis_anomaly)
        
        # Upscale to image resolution for visualization
        anomaly_visual = cv2.resize(
            combined_anomaly.astype(np.uint8) * 255, 
            (w, h), interpolation=cv2.INTER_NEAREST)
        
        variance_heatmap = cv2.resize(
            ((variance_map / (variance_map.max() + 1e-8)) * 255).astype(np.uint8),
            (w, h), interpolation=cv2.INTER_LINEAR)
        variance_heatmap = cv2.applyColorMap(variance_heatmap, cv2.COLORMAP_JET)
        variance_heatmap = cv2.cvtColor(variance_heatmap, cv2.COLOR_BGR2RGB)
        
        # Stats
        num_anomalous = int(combined_anomaly.sum())
        total_blocks = grid_h * grid_w
        anomaly_ratio = num_anomalous / total_blocks if total_blocks > 0 else 0
        
        stats = {
            'global_noise_variance': round(float(global_var_mean), 4),
            'noise_variance_std': round(float(global_var_std), 4),
            'num_anomalous_blocks': num_anomalous,
            'total_blocks': total_blocks,
            'anomaly_ratio': round(float(anomaly_ratio), 4),
            'variance_consistency_score': round(float(1 - min(anomaly_ratio * 5, 1)), 4),
            'mean_kurtosis': round(float(kurtosis_mean), 4),
            'verdict': self._verdict(anomaly_ratio)
        }
        
        return variance_heatmap, anomaly_visual, stats
    
    def _verdict(self, anomaly_ratio):
        if anomaly_ratio > 0.15:
            return "🔴 CRITICAL — Widespread noise inconsistency (multi-source compositing likely)"
        elif anomaly_ratio > 0.08:
            return "🟠 WARNING — Localized noise anomalies detected"
        elif anomaly_ratio > 0.03:
            return "🟡 NOTICE — Minor noise irregularities"
        else:
            return "✅ CLEAN — Noise pattern consistent with single sensor source"
