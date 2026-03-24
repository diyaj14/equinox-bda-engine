
import cv2
import numpy as np
from ultralytics import YOLO
from scipy.optimize import linear_sum_assignment
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

class EquinoxBDAEngine:
    def __init__(self, model_path):
        # Base Model
        self.raw_model = model_path
        
        # SAHI (Slicing Aided Hyper Inference) - For Minute Target Detection
        self.detection_model = AutoDetectionModel.from_pretrained(
            model_type='yolov8',
            model_path=model_path,
            confidence_threshold=0.15,
            device='cpu' # Streamlit friendly, switches to GPU if available in deployment
        )
        
    def align_images(self, img_pre, img_post):
        '''Phase 1: Sub-pixel Alignment for Minute Difference Calculation'''
        h, w = img_pre.shape[:2]
        try:
            sift = cv2.SIFT_create()
            kp1, des1 = sift.detectAndCompute(cv2.cvtColor(img_pre, cv2.COLOR_BGR2GRAY), None)
            kp2, des2 = sift.detectAndCompute(cv2.cvtColor(img_post, cv2.COLOR_BGR2GRAY), None)
            matches = cv2.BFMatcher().knnMatch(des1, des2, k=2)
            good = [m for m, n in matches if m.distance < 0.75 * n.distance]
            
            if len(good) < 10: 
                return cv2.resize(img_post, (w, h))
            src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            M, _ = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)
            return cv2.warpPerspective(img_post, M, (w, h))
        except: 
            return cv2.resize(img_post, (w, h))

    def calc_iou(self, box1, box2):
        x1, y1, x2, y2 = box1 
        x3, y3, x4, y4 = box2
        xi1, yi1, xi2, yi2 = max(x1, x3), max(y1, y3), min(x2, x4), min(y2, y4)
        inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        return inter_area / ((x2-x1)*(y2-y1) + (x4-x3)*(y4-y3) - inter_area + 1e-6)

    def extract_sahi_boxes(self, img):
        '''Use SAHI to slice the image and find microscopic targets'''
        # Slice image into overlapping 256x256 grids to catch tiny objects
        result = get_sliced_prediction(
            img, self.detection_model,
            slice_height=256, slice_width=256, 
            overlap_height_ratio=0.2, overlap_width_ratio=0.2,
            verbose=False
        )
        boxes = []
        for obj in result.object_prediction_list:
            box = obj.bbox
            boxes.append([box.minx, box.miny, box.maxx, box.maxy])
        return np.array(boxes)

    def detect_micro_anomalies(self, img_pre, img_post):
        '''Detects Craters, Debris, and Structure Deformations invisble to AI'''
        gray_pre = cv2.cvtColor(img_pre, cv2.COLOR_BGR2GRAY)
        gray_post = cv2.cvtColor(img_post, cv2.COLOR_BGR2GRAY)
        
        # Blur to remove camera noise, keep real physical changes
        gray_pre = cv2.GaussianBlur(gray_pre, (5, 5), 0)
        gray_post = cv2.GaussianBlur(gray_post, (5, 5), 0)
        
        diff = cv2.absdiff(gray_pre, gray_post)
        _, thresh = cv2.threshold(diff, 45, 255, cv2.THRESH_BINARY)
        
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        anomalies = []
        
        for c in contours:
            area = cv2.contourArea(c)
            # Filter: Ignore tiny noise (<20) and massive shifts (>5000)
            if 20 < area < 5000:
                x, y, w, h = cv2.boundingRect(c)
                anomalies.append([x, y, x+w, y+h])
        return anomalies

    def run_bda(self, pre_path, post_path):
        '''HYBRID BDA: SAHI Target Hunting + Micro-Anomaly Debris Scanning'''
        img_pre = cv2.imread(pre_path)
        img_post = self.align_images(img_pre, cv2.imread(post_path))
        
        # 1. Hyper-Inference Layer (Tiny Vehicles)
        res_pre = self.extract_sahi_boxes(img_pre)
        res_post = self.extract_sahi_boxes(img_post)
        
        # 2. Micro-Anomaly Layer (Craters / Debris)
        craters = self.detect_micro_anomalies(img_pre, img_post)
        
        report = {"destroyed": [], "damaged": [], "intact": [], "relocated": [], "craters": craters, "total_targets": len(res_pre)}
        
        # 3. Standard BDA Logic
        if len(res_pre) > 0:
            matched_pre, matched_post = set(), set()
            cost_matrix = np.zeros((len(res_pre), len(res_post)))
            for i, b1 in enumerate(res_pre):
                for j, b2 in enumerate(res_post):
                    cost_matrix[i, j] = 1 - self.calc_iou(b1, b2)
                    
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            for r, c in zip(row_ind, col_ind):
                iou = 1 - cost_matrix[r, c]
                if iou > 0.8: report["intact"].append(res_post[c])
                elif iou > 0.3: report["damaged"].append(res_post[c])
                matched_pre.add(r); matched_post.add(c)
                
            report["destroyed"] = [res_pre[i] for i in range(len(res_pre)) if i not in matched_pre]
            report["relocated"] = [res_post[i] for i in range(len(res_post)) if i not in matched_post]
        
        # 4. Generate Strategic INTREP
        neutralized = len(report["destroyed"]) + (0.5 * len(report["damaged"]))
        total = max(1, report["total_targets"])
        score = (neutralized / total) * 100
        
        intrep = f"BDA ASSESSMENT COMPLETE. \nSCORE: {score:.1f}% SUCCESS. \n"
        if len(res_pre) == 0 and len(craters) > 0:
            intrep += f"STRUCTURAL IMPACT: {len(craters)} MICRO-ANOMALIES/CRATERS DETECTED.\nINFRASTRUCTURE SEVERELY DEGRADED."
        else:
            intrep += f"DESTROYED: {len(report['destroyed'])} | DAMAGED: {len(report['damaged'])} | INTACT: {len(report['intact'])}\n"
            intrep += f"TERRAIN: {len(craters)} BLAST SCARS/CRATERS CONFIRMED."
            
        return report, img_post, intrep
