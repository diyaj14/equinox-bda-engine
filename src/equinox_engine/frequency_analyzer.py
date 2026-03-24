"""
EQUINOX MODULE 5: Frequency Domain (DCT/FFT) Analysis
======================================================
GAN and Diffusion-generated satellite images leave distinctive 
artifacts in the frequency domain that are invisible to the human eye.

Science: Real camera images have natural frequency distributions 
following 1/f power law. AI-generated images often show:
- Periodic artifacts (GAN grid patterns)
- Unnatural high-frequency falloff
- Spectral peaks at specific frequencies

FREE: NumPy FFT + SciPy DCT. Zero cost.
"""

import numpy as np
import cv2
from scipy.fft import dct


class FrequencyAnalyzer:
    """
    Detects AI-generated or heavily manipulated satellite images
    through frequency domain forensics.
    """
    
    def __init__(self, block_size=8):
        self.block_size = block_size
    
    def compute_fft_spectrum(self, image_path):
        """
        Compute 2D FFT magnitude spectrum.
        
        GAN-generated images often show distinctive spectral peaks
        (periodic artifacts from upsampling layers).
        """
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE).astype(np.float64)
        
        # 2D FFT
        f_transform = np.fft.fft2(image)
        f_shift = np.fft.fftshift(f_transform)
        magnitude = np.log1p(np.abs(f_shift))
        
        # Normalize for visualization
        magnitude_norm = (magnitude / magnitude.max() * 255).astype(np.uint8)
        spectrum_colored = cv2.applyColorMap(magnitude_norm, cv2.COLORMAP_INFERNO)
        spectrum_colored = cv2.cvtColor(spectrum_colored, cv2.COLOR_BGR2RGB)
        
        return spectrum_colored, magnitude
    
    def detect_periodic_artifacts(self, magnitude):
        """
        Detect periodic artifacts (GAN fingerprints) in spectrum.
        
        Real images: smooth, concentric decay from center
        GAN images: bright peaks at specific frequencies
        """
        h, w = magnitude.shape
        center_y, center_x = h // 2, w // 2
        
        # Compute radial profile (average magnitude at each distance from center)
        Y, X = np.ogrid[:h, :w]
        distances = np.sqrt((X - center_x)**2 + (Y - center_y)**2).astype(int)
        max_dist = min(center_x, center_y)
        
        radial_profile = np.zeros(max_dist)
        radial_counts = np.zeros(max_dist)
        
        for d in range(max_dist):
            mask = distances == d
            if mask.any():
                radial_profile[d] = np.mean(magnitude[mask])
                radial_counts[d] = mask.sum()
        
        # Expected: monotonically decreasing (1/f law)
        # Detect peaks (deviations from smooth decay)
        from scipy.signal import find_peaks
        
        # Smooth the profile
        kernel_size = 5
        smoothed = np.convolve(radial_profile, np.ones(kernel_size)/kernel_size, mode='same')
        
        # Find peaks in the residual
        residual = radial_profile - smoothed
        peaks, properties = find_peaks(residual, height=np.std(residual) * 2, distance=5)
        
        return {
            'num_spectral_peaks': len(peaks),
            'peak_frequencies': peaks.tolist(),
            'peak_magnitudes': [round(float(residual[p]), 3) for p in peaks],
            'spectral_smoothness': round(float(np.std(residual)), 4),
            'verdict': (
                f"🔴 SUSPICIOUS — {len(peaks)} periodic artifacts detected (possible AI generation)"
                if len(peaks) > 3 else
                "✅ CLEAN — Natural frequency distribution"
            )
        }
    
    def dct_block_analysis(self, image_path):
        """
        Analyze DCT coefficients in 8x8 blocks.
        
        JPEG re-compression and manipulation leave traces in the 
        distribution of DCT coefficients. Double-compressed blocks 
        (from splicing) show different DCT statistics.
        """
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE).astype(np.float64)
        h, w = image.shape
        bs = self.block_size
        
        # Compute DCT energy per block
        grid_h = h // bs
        grid_w = w // bs
        energy_map = np.zeros((grid_h, grid_w))
        ac_energy_map = np.zeros((grid_h, grid_w))
        
        for gy in range(grid_h):
            for gx in range(grid_w):
                block = image[gy*bs:(gy+1)*bs, gx*bs:(gx+1)*bs]
                
                # 2D DCT
                dct_block = dct(dct(block.T, norm='ortho').T, norm='ortho')
                
                # Total energy
                energy_map[gy, gx] = np.sum(dct_block ** 2)
                
                # AC energy (exclude DC component — captures texture/detail)
                ac_block = dct_block.copy()
                ac_block[0, 0] = 0  # Remove DC
                ac_energy_map[gy, gx] = np.sum(ac_block ** 2)
        
        # Analyze consistency
        ac_mean = np.mean(ac_energy_map)
        ac_std = np.std(ac_energy_map)
        
        # Flag blocks with anomalous DCT energy (double compression signature)
        anomaly_mask = np.abs(ac_energy_map - ac_mean) > (2.5 * ac_std)
        
        # Upscale for visualization
        heatmap = cv2.resize(
            ((ac_energy_map / (ac_energy_map.max() + 1e-8)) * 255).astype(np.uint8),
            (w, h), interpolation=cv2.INTER_LINEAR)
        heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_MAGMA)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        anomaly_ratio = anomaly_mask.sum() / anomaly_mask.size
        
        return heatmap_colored, {
            'mean_ac_energy': round(float(ac_mean), 2),
            'ac_energy_std': round(float(ac_std), 2),
            'anomalous_block_ratio': round(float(anomaly_ratio), 4),
            'verdict': (
                "🔴 SUSPICIOUS — DCT energy inconsistency (double compression / splicing)"
                if anomaly_ratio > 0.12 else
                "✅ CLEAN — Consistent DCT characteristics"
            )
        }
