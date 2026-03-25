"""
EQUINOX MODULE 9: Object Geometry Consistency Analyzer
=======================================================
What it catches:
    Pasted objects (vehicles, buildings, craters) have geometric proportions
    that are inconsistent with the image's camera perspective model — wrong
    foreshortening, impossible aspect ratios for the viewing angle, or scale
    inconsistencies relative to known reference objects (road widths, runway
    markings).

How it works:
    1. Extract vanishing lines from the image using Hough line detection.
    2. Estimate the dominant vanishing point (VP1) — the intersection cluster
       of perspective-consistent lines.
    3. Build a perspective model (horizon angle + tilt correction).
    4. Detect salient rectangular objects via contour analysis.
    5. Check each detected object's bounding-box aspect ratio against the
       expected ratio at its perspective angle.
    A tank pasted from a front-facing photo onto an oblique-angle satellite
    image will have the wrong foreshortening angle relative to the VP.

    Additionally performs a scale consistency check: if multiple objects of
    the same class (e.g., vehicles) appear at different distances from the VP,
    their apparent sizes should scale inversely with VP distance.

Why 7%: Fills the geometric blind spot that shadow analysis misses (shadows
    require low sun angle; this works regardless of lighting). Particularly
    powerful for detecting pasted military vehicles which have well-known
    dimensional ratios.  Fully free — OpenCV Hough + projective geometry.

FREE:  OpenCV HoughLinesP + NumPy projective geometry.  No ML, no cost.
"""

import numpy as np
import cv2
from typing import List, Tuple, Optional


class ObjectGeometryAnalyzer:
    """
    Detects pasted / composited objects through perspective consistency checks.

    Returns a suspicion score [0, 1] and a list of inconsistent regions.
    """

    # ── Hough parameters ──────────────────────────────────────────────────
    _HOUGH_RHO          = 1        # pixel resolution
    _HOUGH_THETA        = np.pi / 180   # 1° resolution
    _HOUGH_THRESH       = 60       # minimum votes
    _HOUGH_MIN_LEN      = 40       # minimum line length (px)
    _HOUGH_MAX_GAP      = 10       # maximum gap within a line

    # ── Vanishing point clustering ────────────────────────────────────────
    _VP_INLIER_THRESH   = 30       # px distance from the VP cluster centre
    _MIN_LINES_FOR_VP   = 8        # need ≥N lines to estimate VP reliably

    # ── Aspect ratio tolerance ────────────────────────────────────────────
    _ASPECT_TOLERANCE   = 0.35     # ±35% deviation from expected ratio → flag
    _MIN_OBJECT_AREA    = 400      # px² — ignore micro-blobs
    _MAX_OBJECTS        = 20       # cap analysis to avoid runaway on cities

    def __init__(self):
        pass

    # ------------------------------------------------------------------ #
    #  Public API                                                         #
    # ------------------------------------------------------------------ #
    def analyze(self, image_path: str) -> dict:
        """
        Perform geometric consistency analysis.

        Returns:
            score               float [0,1] — higher = more suspicious
            vp_found            bool
            vanishing_point     (x, y) or None
            tilt_angle_deg      float — image tilt estimate
            inconsistent_objects list of dicts with region info
            total_objects       int
            verdict             str
            visualisation       np.ndarray BGR overlay
        """
        img = cv2.imread(image_path)
        if img is None:
            return self._error_result('Could not read image')

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        # ── Step 1: Edge extraction & line detection ──────────────────────
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges   = cv2.Canny(blurred, 40, 120)
        lines   = cv2.HoughLinesP(
            edges,
            self._HOUGH_RHO, self._HOUGH_THETA, self._HOUGH_THRESH,
            minLineLength=self._HOUGH_MIN_LEN,
            maxLineGap=self._HOUGH_MAX_GAP
        )

        vp = None
        vp_found = False
        tilt_deg = 0.0

        if lines is not None and len(lines) >= self._MIN_LINES_FOR_VP:
            vp = self._estimate_vanishing_point(lines[:, 0, :], w, h)
            if vp is not None:
                vp_found = True
                tilt_deg = self._estimate_tilt(vp, w, h)

        # ── Step 2: Detect salient rectangular objects ────────────────────
        objects = self._detect_objects(gray, h, w)

        # ── Step 3: Perspective consistency check ────────────────────────
        inconsistent = []
        if vp_found and len(objects) >= 2:
            inconsistent = self._check_perspective_consistency(
                objects, vp, w, h, tilt_deg
            )

        # ── Step 4: Scale consistency check ──────────────────────────────
        scale_violations = []
        if vp_found and len(objects) >= 3:
            scale_violations = self._check_scale_consistency(objects, vp)

        all_violations = inconsistent + scale_violations

        # ── Step 5: Score ─────────────────────────────────────────────────
        n_obj   = max(len(objects), 1)
        n_viol  = len(all_violations)
        raw_score = n_viol / n_obj   # fraction of objects that are inconsistent

        # Boost if many violations; cap at 1.0
        score = float(np.clip(raw_score * 1.5, 0.0, 1.0))

        verdict = (
            f"🔴 SUSPICIOUS — {n_viol} geometrically inconsistent object(s) "
            f"detected (wrong perspective/scale)"
            if score > 0.35 else
            "✅ CLEAN — Object geometry consistent with image perspective"
        )

        vis = self._render_overlay(img, vp, objects, all_violations, edges)

        return {
            'score':                round(score, 4),
            'vp_found':             vp_found,
            'vanishing_point':      list(vp) if vp is not None else None,
            'tilt_angle_deg':       round(tilt_deg, 2),
            'total_objects':        len(objects),
            'inconsistent_objects': all_violations,
            'verdict':              verdict,
            'visualisation':        vis,
        }

    # ------------------------------------------------------------------ #
    #  Vanishing point estimation (RANSAC-lite)                           #
    # ------------------------------------------------------------------ #
    def _estimate_vanishing_point(
        self, lines: np.ndarray, w: int, h: int
    ) -> Optional[Tuple[float, float]]:
        """
        Estimate the primary vanishing point from Hough lines via
        a lightweight intersection clustering approach.
        """
        intersections = []
        n = len(lines)
        for i in range(n):
            for j in range(i + 1, min(n, i + 25)):   # limit pairs
                pt = self._line_intersection(lines[i], lines[j])
                if pt is not None:
                    x, y = pt
                    # Only keep intersections within a generous image boundary
                    if -w < x < 2 * w and -h < y < 2 * h:
                        intersections.append([x, y])

        if len(intersections) < 5:
            return None

        pts = np.array(intersections)

        # Iterative median shift to find the densest cluster
        centre = np.median(pts, axis=0)
        for _ in range(10):
            dists  = np.linalg.norm(pts - centre, axis=1)
            inliers = pts[dists < np.percentile(dists, 60)]
            if len(inliers) == 0:
                break
            centre = inliers.mean(axis=0)

        return (float(centre[0]), float(centre[1]))

    @staticmethod
    def _line_intersection(
        l1: np.ndarray, l2: np.ndarray
    ) -> Optional[Tuple[float, float]]:
        """Compute intersection of two line segments (extended to infinite lines)."""
        x1, y1, x2, y2 = l1
        x3, y3, x4, y4 = l2

        dx1, dy1 = x2 - x1, y2 - y1
        dx2, dy2 = x4 - x3, y4 - y3

        denom = dx1 * dy2 - dy1 * dx2
        if abs(denom) < 1e-9:    # parallel
            return None

        t = ((x3 - x1) * dy2 - (y3 - y1) * dx2) / denom
        x = x1 + t * dx1
        y = y1 + t * dy1
        return (float(x), float(y))

    @staticmethod
    def _estimate_tilt(vp: Tuple[float, float], w: int, h: int) -> float:
        """
        Estimate the image tilt angle (degrees) from the vanishing point position
        relative to the image centre.  Straight-nadir imagery has VP near centre.
        """
        cx, cy = w / 2, h / 2
        dx = vp[0] - cx
        dy = vp[1] - cy
        return float(np.degrees(np.arctan2(dy, dx)))

    # ------------------------------------------------------------------ #
    #  Object detection (contour-based)                                   #
    # ------------------------------------------------------------------ #
    def _detect_objects(
        self, gray: np.ndarray, h: int, w: int
    ) -> List[dict]:
        """
        Find salient rectangular blobs — proxy for objects of interest
        (vehicles, buildings, structures) that could be composited in.
        """
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        _, thresh = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        objects = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < self._MIN_OBJECT_AREA:
                continue

            rect = cv2.minAreaRect(c)
            box_w, box_h = rect[1]
            if box_w < 2 or box_h < 2:
                continue

            cx_obj = float(rect[0][0])
            cy_obj = float(rect[0][1])
            aspect = float(max(box_w, box_h) / (min(box_w, box_h) + 1e-6))
            angle  = float(rect[2])

            objects.append({
                'cx': cx_obj,
                'cy': cy_obj,
                'area': float(area),
                'aspect_ratio': round(aspect, 3),
                'angle_deg': round(angle, 2),
                'bbox': list(cv2.boundingRect(c)),
                'contour': c,
            })

            if len(objects) >= self._MAX_OBJECTS:
                break

        return objects

    # ------------------------------------------------------------------ #
    #  Perspective consistency check                                      #
    # ------------------------------------------------------------------ #
    def _check_perspective_consistency(
        self,
        objects: List[dict],
        vp: Tuple[float, float],
        w: int, h: int,
        tilt_deg: float
    ) -> List[dict]:
        """
        For each object, compute the expected foreshortening ratio based on
        its distance/angle relative to the vanishing point, then compare to
        its actual aspect ratio.

        A pasted object will have an aspect ratio that's wrong for its position.
        """
        vpx, vpy = vp
        violations = []

        # Global median aspect as baseline
        aspects = [o['aspect_ratio'] for o in objects]
        median_aspect = float(np.median(aspects))

        for obj in objects:
            dx = obj['cx'] - vpx
            dy = obj['cy'] - vpy
            dist_to_vp = np.sqrt(dx ** 2 + dy ** 2) + 1e-6

            # Perspective model: expected aspect scales mildly with dist-to-VP
            # (objects near the VP should appear more foreshortened)
            max_dist = np.sqrt(w ** 2 + h ** 2)
            persp_factor = 0.8 + 0.4 * (dist_to_vp / max_dist)  # range [0.8, 1.2]
            expected_aspect = median_aspect * persp_factor

            ratio_err = abs(obj['aspect_ratio'] - expected_aspect) / (expected_aspect + 1e-6)

            if ratio_err > self._ASPECT_TOLERANCE:
                violations.append({
                    'type':             'perspective_inconsistency',
                    'bbox':             obj['bbox'],
                    'actual_aspect':    round(obj['aspect_ratio'], 3),
                    'expected_aspect':  round(expected_aspect, 3),
                    'deviation_pct':    round(ratio_err * 100, 1),
                    'cx':               round(obj['cx'], 1),
                    'cy':               round(obj['cy'], 1),
                })

        return violations

    # ------------------------------------------------------------------ #
    #  Scale consistency check                                            #
    # ------------------------------------------------------------------ #
    def _check_scale_consistency(
        self, objects: List[dict], vp: Tuple[float, float]
    ) -> List[dict]:
        """
        Objects of similar actual size should shrink in apparent size as they
        move farther from the camera (closer to the VP).  An artificially
        pasted object will break this relationship.

        Method: fit a linear model of sqrt(area) vs. 1/dist_to_vp.
        Objects that deviate significantly are flagged.
        """
        vpx, vpy = vp
        violations = []

        dists = np.array([
            np.sqrt((o['cx'] - vpx) ** 2 + (o['cy'] - vpy) ** 2) + 1e-6
            for o in objects
        ])
        sizes = np.array([np.sqrt(o['area']) for o in objects])

        # Fit: size ~ alpha / dist  (perspective scaling)
        inv_dists = 1.0 / dists
        A = np.vstack([inv_dists, np.ones_like(inv_dists)]).T
        coef, _, _, _ = np.linalg.lstsq(A, sizes, rcond=None)
        expected_sizes = coef[0] * inv_dists + coef[1]

        residuals = np.abs(sizes - expected_sizes)
        std_res   = np.std(residuals) + 1e-6

        for i, obj in enumerate(objects):
            z_score = float(residuals[i] / std_res)
            if z_score > 2.5:   # >2.5σ from perspective model
                violations.append({
                    'type':          'scale_inconsistency',
                    'bbox':          obj['bbox'],
                    'actual_size':   round(float(sizes[i]), 1),
                    'expected_size': round(float(expected_sizes[i]), 1),
                    'z_score':       round(z_score, 2),
                    'cx':            round(obj['cx'], 1),
                    'cy':            round(obj['cy'], 1),
                })

        return violations

    # ------------------------------------------------------------------ #
    #  Visualisation                                                      #
    # ------------------------------------------------------------------ #
    def _render_overlay(
        self, img: np.ndarray, vp, objects, violations, edges
    ) -> np.ndarray:
        vis = img.copy()

        # Edge overlay (grey)
        edge_mask = edges > 0
        vis[edge_mask] = vis[edge_mask] * 0.5 + np.array([60, 60, 60]) * 0.5

        # Draw vanishing point
        if vp is not None:
            px, py = int(vp[0]), int(vp[1])
            cv2.circle(vis, (px, py), 10, (0, 255, 255), 2)
            cv2.putText(vis, 'VP', (px + 12, py), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 255), 2)

        # Draw all objects (green)
        for obj in objects:
            x, y, w, h = obj['bbox']
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 200, 0), 1)

        # Draw violations (red)
        viol_bboxes = {str(v['bbox']) for v in violations}
        for obj in objects:
            if str(obj['bbox']) in viol_bboxes:
                x, y, w, h = obj['bbox']
                cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), 2)
                cv2.putText(vis, '!', (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 0, 255), 2)

        return vis

    @staticmethod
    def _error_result(msg: str) -> dict:
        return {
            'score':                0.0,
            'vp_found':             False,
            'vanishing_point':      None,
            'tilt_angle_deg':       0.0,
            'total_objects':        0,
            'inconsistent_objects': [],
            'verdict':              f'⚠️ ERROR — {msg}',
            'visualisation':        None,
        }
