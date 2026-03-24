"""
EQUINOX MODULE 2: Shadow Consistency Analyzer
==============================================
Detects tampering by checking if all shadows in a satellite 
image are physically consistent with a single light source (the sun).

Science: The sun is effectively a point light source at infinity.
All shadows in a real satellite image MUST:
1. Point in the same direction
2. Have consistent length ratios (proportional to object height)
3. Have consistent penumbra characteristics

If an object is digitally pasted into the scene, its shadow will
likely have an inconsistent direction or characteristics.

FREE: Pure OpenCV + NumPy + SciPy. No paid APIs.
"""

import numpy as np
import cv2
from scipy import stats as scipy_stats


class ShadowConsistencyAnalyzer:
    """
    Checks physical consistency of shadows in satellite imagery.
    Inconsistent shadows = strong evidence of manipulation.
    """
    
    def __init__(self):
        self.min_shadow_area = 200  # Minimum pixels to consider a shadow region
    
    def detect_shadows(self, image):
        """
        Detect shadow regions in satellite image using HSV color space.
        Shadows have: Low Value (dark), High Saturation (color preserved), 
        and specific Hue characteristics.
        
        Returns:
            shadow_mask: Binary mask of shadow regions
            shadow_regions: List of individual shadow contours
        """
        if isinstance(image, str):
            image = cv2.imread(image)
        
        # Convert to multiple color spaces for robust detection
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        
        h, s, v = cv2.split(hsv)
        l_chan, a_chan, b_chan = cv2.split(lab)
        
        # Shadow detection criteria (tuned for satellite imagery):
        # 1. Low luminance (L channel in LAB)
        # 2. Relatively preserved chromaticity
        l_threshold = np.mean(l_chan) - 1.2 * np.std(l_chan)
        shadow_mask_lab = (l_chan < l_threshold).astype(np.uint8) * 255
        
        # 3. Low value in HSV  
        v_threshold = np.mean(v) - 1.0 * np.std(v)
        shadow_mask_hsv = (v < v_threshold).astype(np.uint8) * 255
        
        # Combine both detections (intersection for precision)
        shadow_mask = cv2.bitwise_and(shadow_mask_lab, shadow_mask_hsv)
        
        # Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        shadow_mask = cv2.morphologyEx(shadow_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        shadow_mask = cv2.morphologyEx(shadow_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        
        # Find individual shadow contours
        contours, _ = cv2.findContours(shadow_mask, cv2.RETR_EXTERNAL, 
                                        cv2.CHAIN_APPROX_SIMPLE)
        shadow_regions = [c for c in contours if cv2.contourArea(c) > self.min_shadow_area]
        
        return shadow_mask, shadow_regions
    
    def estimate_shadow_directions(self, shadow_regions):
        """
        For each shadow region, estimate its principal direction 
        using PCA on the contour points.
        
        In a consistent image, all shadow directions should be 
        approximately the same (±15° tolerance for satellite perspective).
        
        Returns:
            directions: List of (angle_degrees, region_info) tuples
        """
        directions = []
        
        for i, contour in enumerate(shadow_regions):
            if len(contour) < 10:  # Need enough points for PCA
                continue
            
            # Flatten contour points
            pts = contour.reshape(-1, 2).astype(np.float64)
            
            # PCA to find principal axis (shadow direction)
            mean = np.mean(pts, axis=0)
            centered = pts - mean
            cov_matrix = np.cov(centered.T)
            
            eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
            
            # Principal axis = eigenvector with largest eigenvalue
            principal_axis = eigenvectors[:, np.argmax(eigenvalues)]
            
            # Angle of the principal axis (0-180 degrees)
            angle = np.degrees(np.arctan2(principal_axis[1], principal_axis[0]))
            if angle < 0:
                angle += 180  # Normalize to 0-180 range
            
            # Elongation ratio (how elongated is the shadow?)
            elongation = max(eigenvalues) / (min(eigenvalues) + 1e-8)
            
            # Bounding box for location reference
            x, y, w, h = cv2.boundingRect(contour)
            
            directions.append({
                'region_id': i,
                'angle_degrees': round(float(angle), 2),
                'elongation': round(float(elongation), 2),
                'centroid': (round(float(mean[0])), round(float(mean[1]))),
                'bbox': (x, y, w, h),
                'area': int(cv2.contourArea(contour))
            })
        
        return directions
    
    def check_direction_consistency(self, directions):
        """
        The key forensic test: Are all shadow directions consistent?
        
        Uses circular statistics for angle consistency analysis.
        
        Returns:
            consistent: bool — Are shadows physically consistent?
            metrics: dict with detailed consistency data
        """
        if len(directions) < 2:
            return True, {
                'verdict': 'INSUFFICIENT_DATA',
                'message': 'Need ≥2 shadow regions for consistency check',
                'num_shadows': len(directions)
            }
        
        angles = np.array([d['angle_degrees'] for d in directions])
        
        # Circular mean and circular standard deviation
        # (angles wrap around, so regular stats don't work)
        angles_rad = np.radians(angles * 2)  # *2 for 0-180 range → 0-360
        
        sin_mean = np.mean(np.sin(angles_rad))
        cos_mean = np.mean(np.cos(angles_rad))
        
        circular_mean_rad = np.arctan2(sin_mean, cos_mean)
        circular_mean_deg = np.degrees(circular_mean_rad) / 2  # Back to 0-180
        if circular_mean_deg < 0:
            circular_mean_deg += 180
        
        # Circular variance (R = resultant length, 0 = no consistency, 1 = perfect)
        R = np.sqrt(sin_mean**2 + cos_mean**2)
        circular_variance = 1 - R  # 0 = all same direction, 1 = random
        
        # Circular standard deviation
        circular_std = np.degrees(np.sqrt(-2 * np.log(R + 1e-8))) / 2
        
        # Identify outlier shadows (potential tampered objects)
        outliers = []
        for d in directions:
            # Angular difference from the mean (accounting for wrap-around)
            diff = abs(d['angle_degrees'] - circular_mean_deg)
            diff = min(diff, 180 - diff)  # Handle wrap-around
            
            if diff > 35:  # >35° deviation = suspicious
                outliers.append({
                    'region_id': d['region_id'],
                    'angle': d['angle_degrees'],
                    'deviation': round(float(diff), 2),
                    'location': d['centroid'],
                    'bbox': d['bbox']
                })
        
        # Verdict
        consistent = circular_std < 35 and len(outliers) == 0
        
        return consistent, {
            'consistent': consistent,
            'circular_mean_angle': round(float(circular_mean_deg), 2),
            'circular_std': round(float(circular_std), 2),
            'circular_variance': round(float(circular_variance), 4),
            'resultant_length_R': round(float(R), 4),
            'num_shadows_analyzed': len(directions),
            'outlier_count': len(outliers),
            'outlier_regions': outliers,
            'verdict': self._shadow_verdict(circular_std, len(outliers))
        }
    
    def analyze_shadow_intensity_consistency(self, image, shadow_mask, shadow_regions):
        """
        Check if all shadows have consistent darkness levels.
        
        In a real satellite image, shadows from the SAME light source
        should have similar intensity ratios relative to their surroundings.
        
        A pasted object with a fake shadow will often have a different
        shadow-to-background intensity ratio.
        """
        if isinstance(image, str):
            image = cv2.imread(image)
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float64)
        
        ratios = []
        for i, contour in enumerate(shadow_regions):
            # Create mask for this shadow
            region_mask = np.zeros_like(shadow_mask)
            cv2.drawContours(region_mask, [contour], -1, 255, -1)
            
            # Shadow pixel intensities
            shadow_pixels = gray[region_mask > 0]
            
            # Create a dilated mask to get surrounding non-shadow pixels
            dilated = cv2.dilate(region_mask, np.ones((15, 15)), iterations=2)
            surround_mask = cv2.bitwise_and(dilated, cv2.bitwise_not(region_mask))
            surround_mask = cv2.bitwise_and(surround_mask, cv2.bitwise_not(shadow_mask))
            
            surround_pixels = gray[surround_mask > 0]
            
            if len(shadow_pixels) > 10 and len(surround_pixels) > 10:
                ratio = np.mean(shadow_pixels) / (np.mean(surround_pixels) + 1e-8)
                ratios.append({
                    'region_id': i,
                    'shadow_mean': round(float(np.mean(shadow_pixels)), 2),
                    'surround_mean': round(float(np.mean(surround_pixels)), 2),
                    'intensity_ratio': round(float(ratio), 4)
                })
        
        if len(ratios) < 2:
            return {
                'consistent': True,
                'verdict': 'INSUFFICIENT_DATA',
                'num_ratios': len(ratios)
            }
        
        ratio_values = [r['intensity_ratio'] for r in ratios]
        ratio_std = np.std(ratio_values)
        ratio_mean = np.mean(ratio_values)
        
        # Outlier detection using IQR
        Q1 = np.percentile(ratio_values, 25)
        Q3 = np.percentile(ratio_values, 75)
        IQR = Q3 - Q1
        
        outlier_regions = []
        for r in ratios:
            if r['intensity_ratio'] < Q1 - 2.5 * IQR or r['intensity_ratio'] > Q3 + 2.5 * IQR:
                outlier_regions.append(r)
        
        consistent = ratio_std < 0.25 and len(outlier_regions) == 0
        
        return {
            'consistent': consistent,
            'ratio_mean': round(float(ratio_mean), 4),
            'ratio_std': round(float(ratio_std), 4),
            'per_region_ratios': ratios,
            'outlier_regions': outlier_regions,
            'verdict': '✅ CONSISTENT' if consistent else '⚠️ INCONSISTENT shadow intensities'
        }
    
    def full_shadow_analysis(self, image_path):
        """
        Complete shadow consistency pipeline.
        
        Returns:
            result: dict with all shadow forensic findings
            annotated_image: Image with shadow directions drawn
        """
        image = cv2.imread(image_path)
        
        # Step 1: Detect shadows
        shadow_mask, shadow_regions = self.detect_shadows(image)
        
        # Step 2: Estimate directions
        directions = self.estimate_shadow_directions(shadow_regions)
        
        # Step 3: Check direction consistency
        dir_consistent, dir_metrics = self.check_direction_consistency(directions)
        
        # Step 4: Check intensity consistency
        intensity_metrics = self.analyze_shadow_intensity_consistency(
            image, shadow_mask, shadow_regions)
        
        # Step 5: Create annotated visualization
        annotated = self._draw_shadow_analysis(image, shadow_regions, directions, dir_metrics)
        
        # Combined verdict
        overall_consistent = dir_consistent and intensity_metrics.get('consistent', True)
        
        return {
            'overall_consistent': overall_consistent,
            'direction_analysis': dir_metrics,
            'intensity_analysis': intensity_metrics,
            'num_shadows_detected': len(shadow_regions),
            'shadow_directions': directions,
            'overall_verdict': (
                '✅ SHADOWS CONSISTENT — No evidence of digital object insertion'
                if overall_consistent else
                '🔴 SHADOW INCONSISTENCY DETECTED — Possible object insertion/manipulation'
            )
        }, annotated
    
    def _draw_shadow_analysis(self, image, shadow_regions, directions, metrics):
        """Draw shadow direction arrows on the image for visualization."""
        vis = image.copy()
        
        # Draw shadow regions in semi-transparent blue
        shadow_overlay = image.copy()
        cv2.drawContours(shadow_overlay, shadow_regions, -1, (255, 100, 0), -1)
        vis = cv2.addWeighted(vis, 0.7, shadow_overlay, 0.3, 0)
        
        # Draw direction arrows for each shadow
        for d in directions:
            cx, cy = d['centroid']
            angle_rad = np.radians(d['angle_degrees'])
            arrow_len = 40
            
            # Draw direction arrow
            end_x = int(cx + arrow_len * np.cos(angle_rad))
            end_y = int(cy + arrow_len * np.sin(angle_rad))
            
            # Color: green if consistent, red if outlier
            is_outlier = any(o['region_id'] == d['region_id'] 
                          for o in metrics.get('outlier_regions', []))
            color = (0, 0, 255) if is_outlier else (0, 255, 0)
            
            cv2.arrowedLine(vis, (cx, cy), (end_x, end_y), color, 2, tipLength=0.3)
            cv2.putText(vis, f"{d['angle_degrees']:.0f}°", (cx+5, cy-5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
    
    def _shadow_verdict(self, circular_std, num_outliers):
        """Generate human-readable shadow verdict."""
        if circular_std < 20 and num_outliers == 0:
            return "✅ VERIFIED — All shadows point in consistent direction"
        elif circular_std < 40 and num_outliers == 0:
            return "🟡 ACCEPTABLE — Minor shadow variation (within tolerance)"
        elif num_outliers > 0:
            return f"🔴 SUSPICIOUS — {num_outliers} shadow(s) inconsistent with sun direction"
        else:
            return "🟠 WARNING — Shadow directions show high variance"
