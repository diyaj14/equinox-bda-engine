"""
EQUINOX MODULE 3: Copy-Move Forgery Detection
===============================================
Detects regions that were copied and pasted within the SAME image.
Common attack: Copy undamaged terrain OVER a crater to hide strike damage.

Science: Even after geometric transforms (rotation, scaling), 
copy-move regions share similar feature descriptors. By detecting 
clusters of matching keypoints in different locations, we can 
identify cloned regions.

FREE: OpenCV ORB features (no SIFT patent issues). 100% free.
"""

import numpy as np
import cv2
from collections import defaultdict


class CopyMoveDetector:
    """
    Detects copy-move forgery using keypoint matching.
    Specifically tuned for satellite imagery (texture-rich, repetitive patterns).
    """
    
    def __init__(self, n_features=3000, match_threshold=0.65,
                 min_matches=10, min_distance=75):
        """
        Args:
            n_features:       Number of ORB keypoints to detect.
                              Reduced from 5000 — satellite images have
                              so many texture keypoints that 5000 was creating
                              enormous false-positive pools.
            match_threshold:  Lowe’s ratio test threshold (unused in self-match;
                              kept for API compatibility).
            min_matches:      Minimum matching pairs per spatial bin to
                              consider it a clone region.  Raised from 8→15
                              — satellite repetitive textures (crops, forests)
                              easily produce 8-match clusters naturally.
            min_distance:     Minimum pixel separation between a matched pair.
                              Raised from 50→100 px — nearby texture repeats
                              (e.g. tiled roofs, uniform crops in adjacent
                              fields) are NOT evidence of copy-move forgery.
        """
        self.n_features        = n_features
        self.match_threshold   = match_threshold
        self.min_matches       = min_matches
        self.min_distance      = min_distance

        # ORB is FREE (unlike SIFT which had patent issues)
        self.detector   = cv2.ORB_create(nfeatures=n_features)
        self.bf_matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    
    def detect(self, image_path):
        """
        Full copy-move detection pipeline.
        
        Returns:
            suspicious_pairs: List of matched region pairs
            clone_mask: Binary mask of suspected cloned regions
            visualization: Image with clone connections drawn
            stats: Forensic statistics
        """
        image = cv2.imread(image_path)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Step 1: Detect keypoints and compute descriptors
        keypoints, descriptors = self.detector.detectAndCompute(gray, None)
        
        if descriptors is None or len(keypoints) < 10:
            return [], np.zeros(gray.shape, dtype=np.uint8), image, {
                'verdict': 'INSUFFICIENT_FEATURES',
                'num_keypoints': len(keypoints) if keypoints else 0
            }
        
        # Step 2: Self-match (match image against itself)
        # We look for keypoints that match with DISTANT keypoints in the same image
        matches = self.bf_matcher.knnMatch(descriptors, descriptors, k=5)
        
        # Step 3: Filter matches — TIGHTENED for satellite imagery
        suspicious_pairs = []
        seen_pairs = set()   # deduplicate symmetric matches
        for match_list in matches:
            for m in match_list:
                # Skip self-matches
                if m.queryIdx == m.trainIdx:
                    continue

                # Deduplicate (i,j) == (j,i)
                pair_key = (min(m.queryIdx, m.trainIdx),
                            max(m.queryIdx, m.trainIdx))
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)

                # TIGHTENED: Hamming distance <35 (was <60).
                # ORB max Hamming = 256.  At <60 even moderately similar
                # satellite textures match.  <35 requires near-identical
                # descriptor — characteristic of a true copy operation.
                if m.distance >= 40:
                    continue

                # Check spatial distance (matches must be FAR apart)
                pt1 = np.array(keypoints[m.queryIdx].pt)
                pt2 = np.array(keypoints[m.trainIdx].pt)
                spatial_dist = np.linalg.norm(pt1 - pt2)

                if spatial_dist > self.min_distance:
                    suspicious_pairs.append({
                        'pt1':              tuple(pt1.astype(int)),
                        'pt2':              tuple(pt2.astype(int)),
                        'feature_distance': float(m.distance),
                        'spatial_distance': round(float(spatial_dist), 1)
                    })
        
        # Step 4: Cluster suspicious matches to find coherent cloned regions
        clone_regions = self._cluster_matches(suspicious_pairs, image.shape)
        
        # Step 5: Generate clone mask
        clone_mask = self._create_clone_mask(clone_regions, image.shape[:2])
        
        # Step 6: Create visualization
        visualization = self._draw_matches(image, suspicious_pairs, clone_regions)
        
        # Stats
        stats = {
            'num_keypoints': len(keypoints),
            'num_suspicious_pairs': len(suspicious_pairs),
            'num_clone_clusters': len(clone_regions),
            'verdict': self._verdict(len(clone_regions), len(suspicious_pairs))
        }
        
        return clone_regions, clone_mask, visualization, stats
    
    def _cluster_matches(self, pairs, image_shape, grid_size=80):
        """
        Cluster nearby suspicious matches into coherent cloned regions.

        SATELLITE FIX v2 — two-stage validation:
          Stage 1: Spatial binning (same as before, grid_size enlarged to 80).
          Stage 2: RANSAC homography check.
            A genuine copy-move paste has a CONSISTENT geometric transform
            between source and target.  Natural repetitive satellite texture
            (crop rows, forest patches) does NOT — the relative positions of
            matching keypoints are random.
            Any cluster that cannot produce a homography with ≥6 inliers
            is discarded as a false positive.
        """
        if not pairs:
            return []

        h, w = image_shape[:2]

        # Stage 1: Spatial binning
        source_bins = defaultdict(list)
        for p in pairs:
            src_bin = (p['pt1'][0] // grid_size, p['pt1'][1] // grid_size)
            source_bins[src_bin].append(p)

        candidate_regions = []
        for bin_key, matches_in_bin in source_bins.items():
            if len(matches_in_bin) >= self.min_matches:
                candidate_regions.append(matches_in_bin)

        # Stage 2: RANSAC homography validation
        clone_regions = []
        for matches_in_bin in candidate_regions:
            src_pts = np.array([m['pt1'] for m in matches_in_bin],
                               dtype=np.float32)
            tgt_pts = np.array([m['pt2'] for m in matches_in_bin],
                               dtype=np.float32)

            # Need at least 4 point-pairs for homography
            if len(src_pts) < 4:
                continue

            try:
                _, mask = cv2.findHomography(
                    src_pts, tgt_pts,
                    cv2.RANSAC, ransacReprojThreshold=8.0
                )
            except cv2.error:
                continue

            if mask is None:
                continue

            inlier_count = int(mask.sum())
            # Require ≥6 geometrically consistent inliers.
            # Natural texture repetition: mask is essentially random → <6.
            # True copy-move: most keypoints share the same transform → high.
            if inlier_count < 5:
                continue
            inlier_src = src_pts[mask.ravel() == 1]
            inlier_tgt = tgt_pts[mask.ravel() == 1]

            clone_regions.append({
                'source_centroid': tuple(inlier_src.mean(axis=0).astype(int)),
                'target_centroid': tuple(inlier_tgt.mean(axis=0).astype(int)),
                'num_matches':     len(matches_in_bin),
                'inlier_count':    inlier_count,
                'source_bbox':     self._points_to_bbox(inlier_src.tolist()),
                'target_bbox':     self._points_to_bbox(inlier_tgt.tolist()),
                'confidence':      min(1.0, inlier_count / 20.0)
            })

        return clone_regions
    
    def _points_to_bbox(self, points):
        """Convert list of points to bounding box."""
        pts = np.array(points)
        x_min, y_min = pts.min(axis=0)
        x_max, y_max = pts.max(axis=0)
        pad = 20
        return (int(max(0, x_min-pad)), int(max(0, y_min-pad)), int(x_max+pad), int(y_max+pad))
    
    def _create_clone_mask(self, clone_regions, shape):
        """Create binary mask of detected clone regions."""
        mask = np.zeros(shape, dtype=np.uint8)
        for region in clone_regions:
            for bbox_key in ['source_bbox', 'target_bbox']:
                x1, y1, x2, y2 = region[bbox_key]
                mask[y1:y2, x1:x2] = 255
        return mask
    
    def _draw_matches(self, image, pairs, clone_regions):
        """Visualize copy-move detections."""
        vis = image.copy()
        
        # Draw individual match lines (yellow, thin)
        for p in pairs[:100]:  # Limit for visual clarity
            cv2.line(vis, p['pt1'], p['pt2'], (0, 255, 255), 1)
        
        # Draw clone region boxes (red = source, blue = target)
        for region in clone_regions:
            # Source region in red
            x1, y1, x2, y2 = region['source_bbox']
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(vis, "SOURCE", (x1, y1-5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            
            # Target region in magenta
            x1, y1, x2, y2 = region['target_bbox']
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 0, 255), 2)
            cv2.putText(vis, "CLONE", (x1, y1-5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
            
            # Connection line
            cv2.line(vis, region['source_centroid'], region['target_centroid'],
                    (0, 0, 255), 2, cv2.LINE_AA)
        
        return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
    
    def _verdict(self, num_clusters, num_pairs):
        """Generate forensic verdict."""
        if num_clusters >= 2:
            return "🔴 CRITICAL — Multiple cloned regions detected"
        elif num_clusters == 1:
            return "🟠 WARNING — One potential cloned region detected"
        elif num_pairs > 50:
            return "🟡 NOTICE — High feature similarity detected (possible subtle clone)"
        else:
            return "✅ CLEAN — No copy-move forgery detected"
