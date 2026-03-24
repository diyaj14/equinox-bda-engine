import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import tempfile
import os
import sys
from fpdf import FPDF

# Add local src to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from bda_engine import EquinoxBDAEngine
from equinox_engine.verdict_engine import EquinoxVerdictEngine
from sentinel_officer import SentinelStaffOfficer

# Page Config
st.set_page_config(page_title="EQUINOX | Advanced Vision", page_icon="🌑", layout="wide")

# Custom CSS - Dark Neomorphism (Sleek & Premium)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@300;700;900&display=swap');

    /* Global Settings */
    .stApp {
        background-color: var(--bg-dark);
        font-family: 'Inter', sans-serif;
    }
    
    /* Animated Background Effect */
    .stApp::before {
        content: "";
        position: fixed;
        top: 0; left: 0; width: 100%; height: 100%;
        background: radial-gradient(circle at 50% 50%, rgba(0, 201, 255, 0.03) 0%, transparent 70%);
        pointer-events: none;
        z-index: -1;
    }

    /* Standard Containers */
    .neo-card {
        background: var(--card-bg);
        border: 1px solid var(--border-glass);
        padding: 30px;
        border-radius: 20px;
        backdrop-filter: blur(15px);
        margin-bottom: 25px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.4);
    }
    
    h1, h2, h3, h4 {
        font-family: 'Inter', sans-serif;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #fff !important;
    }

    p { color: #8892b0 !important; font-size: 1rem; line-height: 1.6; }
    
    /* Header Styling */
    .equinox-header {
        text-align: center;
        padding: 40px 0;
        margin-bottom: 30px;
        background: #1e1e24;
        border-radius: 30px;
        box-shadow:  15px 15px 30px #151519, 
                     -15px -15px 30px #27272f;
    }
    
    .equinox-title {
        font-size: 4.5rem;
        font-weight: 900;
        letter-spacing: 8px;
        background: linear-gradient(135deg, #00C9FF 0%, #92FE9D 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-shadow: 0px 10px 20px rgba(0, 201, 255, 0.2);
    }
    
    .equinox-subtitle {
        font-size: 1.2rem;
        color: #8892b0;
        letter-spacing: 3px;
        margin-top: 10px;
        font-weight: 300;
    }
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #1e1e24;
        border-right: none;
        box-shadow: 5px 0 15px rgba(0,0,0,0.2);
    }
    
    /* Input Fields & Sliders */
    .stTextInput>div>div>input {
        background-color: #1e1e24;
        color: #fff;
        border-radius: 10px;
        border: none;
        box-shadow: inset 4px 4px 8px #151519, 
                    inset -4px -4px 8px #27272f;
    }
    
    /* Buttons */
    .stButton>button {
        background: linear-gradient(145deg, #202026, #1b1b20);
        color: #00C9FF;
        border: none;
        border-radius: 15px;
        padding: 15px 30px;
        font-weight: 700;
        letter-spacing: 1px;
        box-shadow:  6px 6px 12px #151519, 
                     -6px -6px 12px #27272f;
        transition: all 0.3s ease;
        width: 100%;
    }
    
    .stButton>button:hover {
        color: #92FE9D;
        box-shadow: inset 6px 6px 12px #151519, 
                    inset -6px -6px 12px #27272f;
        transform: translateY(2px);
    }
    
    /* Metric/Result Items - Upgraded to sleek glassmorphism */
    .result-item {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 12px 20px;
        margin: 8px 0;
        background: rgba(255, 255, 255, 0.03);
        border-radius: 10px;
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-left: 3px solid var(--primary);
        transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
    }
    .result-item:hover {
        transform: translateX(5px);
        background: rgba(255, 255, 255, 0.06);
        border-color: rgba(0, 201, 255, 0.3);
    }
    .result-label { font-weight: 600; font-size: 0.85rem; color: #a0a0b0; text-transform: uppercase; letter-spacing: 1.5px; }
    .result-conf { color: var(--accent); font-family: 'JetBrains Mono', monospace; font-weight: 700; font-size: 1.1rem; }

    /* Expanders Styling */
    .streamlit-expanderHeader {
        background-color: transparent !important;
        border: 1px solid var(--border-glass) !important;
        border-radius: 10px !important;
        color: #e0e0e0 !important;
        font-weight: 600 !important;
    }

    /* --- NEW MILITARY ELEMENTS --- */
    
    /* Blinking Status Light */
    @keyframes blink {
        0% { opacity: 1; }
        50% { opacity: 0.4; }
        100% { opacity: 1; }
    }
    .status-light {
        width: 12px;
        height: 12px;
        background-color: #00ff41;
        border-radius: 50%;
        box-shadow: 0 0 10px #00ff41;
        animation: blink 2s infinite;
        display: inline-block;
        margin-right: 8px;
    }
    
    /* Telemetry Panel */
    .telemetry-box {
        font-family: 'Courier New', monospace;
        font-size: 0.8rem;
        color: #00C9FF;
        border: 1px solid #00C9FF;
        padding: 10px;
        margin-top: 20px;
        background: rgba(0, 201, 255, 0.05);
    }
    
    /* Scanline Animation */
    .scan-container {
        position: relative;
        overflow: hidden;
    }
    .scan-container::after {
        content: " ";
        display: block;
        position: absolute;
        top: 0;
        left: 0;
        height: 100%;
        width: 100%;
        background: linear-gradient(to bottom, transparent 50%, rgba(0, 255, 65, 0.1) 51%, transparent 51%);
        background-size: 100% 4px;
        pointer-events: none;
        z-index: 10;
    }
    
</style>
""", unsafe_allow_html=True)

# Helper: Robust Path Resolver
def resolve_path(filename, local_fallback=None):
    # 1. Check Root (Cloud/Deployment standard)
    if os.path.exists(filename):
        return filename
    
    # 2. Check web_deployment folder (Local test)
    if os.path.exists(os.path.join("web_deployment", filename)):
        return os.path.join("web_deployment", filename)

    # 3. Check final_submission folder (Local test)
    if os.path.exists(os.path.join("final_submission", filename)):
        return os.path.join("final_submission", filename)
        
    # 4. Check specific local paths (Dev environment)
    if local_fallback and os.path.exists(local_fallback):
        return local_fallback
        
    return filename # Return original to fail gracefully later

# Header Section
st.markdown("""
<div class="equinox-header">
    <div class="equinox-title">EQUINOX</div>
    <div class="equinox-subtitle">NEXT-GEN MILITARY INTELLIGENCE</div>
    <div style="margin-top:10px;">
        <span class="status-light"></span> SYSTEM ONLINE // ENCRYPTED UPLINK ESTABLISHED
    </div>
</div>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.markdown("### 🎛️ CONTROL PANEL")
st.sidebar.markdown("<br>", unsafe_allow_html=True)
conf_thresh = st.sidebar.slider("SENSITIVITY", 0.1, 1.0, 0.25, 0.05)

# Model Selector (Streamlit Cloud Ready)
model_choice = st.sidebar.selectbox(
    "NEURAL CORE",
    ("Gold Model (Precision)", "Nuclear Model (Power)", "Dual-Core Ensemble (Max Accuracy)")
)

if model_choice == "Gold Model (Precision)":
    model_path = resolve_path("best.pt", r"runs/train/yolov8l_gold/weights/best.pt")
elif model_choice == "Nuclear Model (Power)":
    model_path = resolve_path("nuclear.pt", r"runs/train/yolov8x_nuclear/weights/best.pt")
else:
    # Ensemble mode doesn't need single model_path, handled in logic
    model_path = None

# Load Model
@st.cache_resource
def load_model(path):
    return YOLO(path)

try:
    if model_choice == "Dual-Core Ensemble (Max Accuracy)":
        # Check both models for existing
        p1 = resolve_path("best.pt", r"runs/train/yolov8l_gold/weights/best.pt")
        p2 = resolve_path("nuclear.pt", r"runs/train/yolov8x_nuclear/weights/best.pt")
        
        if os.path.exists(p1) and os.path.exists(p2):
             model = load_model(p1) # Load purely for metadata/readiness
             st.sidebar.markdown("""
            <div style="padding:10px; border-radius:10px; background:rgba(0,255,65,0.1); color:#00ff41; text-align:center; margin-top:20px; border: 1px solid #00ff41;">
                ● DUAL-CORE ONLINE
            </div>
            """, unsafe_allow_html=True)
        else:
             st.sidebar.error("⚠️ CORE FILES MISSING")
             model = None
             
    elif model_path and os.path.exists(model_path):
        model = load_model(model_path)
        
        # Dynamic Status Message
        if "Gold" in model_choice:
            status_msg = "● GOLD-CORE ONLINE"
            color = "#00ff41" # Green
            bg = "rgba(0,255,65,0.1)"
        elif "Nuclear" in model_choice:
            status_msg = "● NUCLEAR-CORE ONLINE"
            color = "#00ff41" # Green
            bg = "rgba(0,255,65,0.1)"
        else:
            status_msg = "● NEURAL CORE ACTIVE"
            color = "#00C9FF" # Blue
            bg = "rgba(0,201,255,0.1)"

        st.sidebar.markdown(f"""
        <div style="padding:10px; border-radius:10px; background:{bg}; color:{color}; text-align:center; margin-top:20px; border: 1px solid {color};">
            {status_msg}
        </div>
        """, unsafe_allow_html=True)
    else:
        st.sidebar.error("⚠️ CORE OFFLINE")
        model = None
except Exception as e:
    st.sidebar.error(f"SYSTEM FAILURE: {e}")
    model = None

# Real Telemetry (Moved AFTER model loading)
import time
import torch
from torchvision.ops import nms  # Added for Ensemble

# --- CUSTOM WEIGHTED BOX FUSION (Synced with Submission) ---
def custom_wbf(boxes_list, scores_list, labels_list, iou_thr=0.6, skip_box_thr=0.0001):
    if len(boxes_list) == 0:
        return np.array([]), np.array([]), np.array([])
        
    all_boxes = []
    all_scores = []
    all_labels = []
    
    for i in range(len(boxes_list)):
        if len(boxes_list[i]) == 0: continue
        all_boxes.extend(boxes_list[i])
        all_scores.extend(scores_list[i])
        all_labels.extend(labels_list[i])

    if not all_boxes:
        return np.array([]), np.array([]), np.array([])
        
    all_boxes = np.array(all_boxes)
    all_scores = np.array(all_scores)
    all_labels = np.array(all_labels)

    order = all_scores.argsort()[::-1]
    all_boxes = all_boxes[order]
    all_scores = all_scores[order]
    all_labels = all_labels[order]

    keep_boxes = []
    keep_scores = []
    keep_labels = []

    used = np.zeros(len(all_boxes), dtype=bool)
    
    for i in range(len(all_boxes)):
        if used[i]: continue
        
        cluster_boxes = [all_boxes[i]]
        cluster_scores = [all_scores[i]]
        label = all_labels[i]
        used[i] = True
        
        for j in range(i + 1, len(all_boxes)):
            if used[j] or all_labels[j] != label: continue
            
            b1 = all_boxes[i]
            b2 = all_boxes[j]
            xx1 = max(b1[0], b2[0]); yy1 = max(b1[1], b2[1])
            xx2 = min(b1[2], b2[2]); yy2 = min(b1[3], b2[3])
            w = max(0, xx2 - xx1); h = max(0, yy2 - yy1)
            inter = w * h
            area1 = (b1[2]-b1[0])*(b1[3]-b1[1])
            area2 = (b2[2]-b2[0])*(b2[3]-b2[1])
            iou = inter / (area1 + area2 - inter + 1e-6)
            
            if iou > iou_thr:
                cluster_boxes.append(all_boxes[j])
                cluster_scores.append(all_scores[j])
                used[j] = True

        cluster_boxes = np.array(cluster_boxes)
        cluster_scores = np.array(cluster_scores)
        
        total_score = np.sum(cluster_scores)
        weighted_box = np.sum(cluster_boxes * cluster_scores[:, None], axis=0) / total_score
        
        n_models = 2
        boost_factor =  min(len(cluster_scores) / n_models, 1.2) 
        final_score = (total_score / len(cluster_scores)) * boost_factor
        final_score = min(final_score, 1.0)

        keep_boxes.append(weighted_box)
        keep_scores.append(final_score)
        keep_labels.append(label)

    return np.array(keep_boxes), np.array(keep_scores), np.array(keep_labels)


# Initialize session state for latency tracking
if 'inference_time' not in st.session_state:
    st.session_state.inference_time = 0

# System Stats
device_name = "GPU (CUDA)" if torch.cuda.is_available() else "CPU (INTEL)"
active_classes = len(model.names) if model else 0
latency_display = f"{st.session_state.inference_time:.1f} ms" if st.session_state.inference_time > 0 else "STANDBY"

st.sidebar.markdown(f"""
<div class="telemetry-box">
    <b>📡 SYSTEM TELEMETRY</b><br>
    MODE: {model_choice}<br>
    UNIT: {device_name}<br>
    CLASSES: {active_classes}<br>
    LATENCY: {latency_display}<br>
    STATUS: OPERATIONAL
</div>
""", unsafe_allow_html=True)

# --- NAVIGATION TABS ---
tab1, tab2 = st.tabs(["🎯 SINGLE TARGET ACQUISITION", "💥 ZERO-TRUST BDA ENGINE"])

with tab1:
    # Main Interface (Existing System)
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        st.markdown('<div class="neo-card scan-container"><h3>📡 UPLINK FEED</h3>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader("Drop Satellite Imagery", type=['jpg', 'jpeg', 'png'], key="single_uplink")

        if uploaded_file is not None:
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            image = cv2.imdecode(file_bytes, 1)
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            st.image(image_rgb, width="stretch", channels="RGB")
        st.markdown('</div>', unsafe_allow_html=True)
        
    # Moving results_container inside tab1 if needed, or keeping global. 
    # Let's keep it global or scoped. I'll scope it to Tab 1 for now.
    results_container = st.container()

    with col2:
        st.markdown('<div class="neo-card"><h3>🎯 TARGET ACQUISITION</h3>', unsafe_allow_html=True)
        if uploaded_file is not None:
            if st.button("ENGAGE ANALYSIS", key="engage_single"):
                # HUD Display (Active) with Extra Margin
                st.markdown("""
                <div style="font-family:'Courier New'; font-size:12px; margin:5px 0 40px 0; border:1px solid #00C9FF; padding:8px; background:rgba(0,201,255,0.05);">
                    <div style="display:flex; justify-content:space-between; margin-bottom:5px;">
                        <span>TARGETING ARRAY: <span style="color:#00ff41; text-shadow:0 0 5px #00ff41;">ONLINE</span></span>
                        <span>OPTICS: <span style="color:#00ff41">CALIBRATED</span></span>
                    </div>
                    <div style="display:flex; justify-content:space-between;">
                        <span>LOCK STATUS: <span style="color:#ff003c; text-shadow:0 0 5px #ff003c; animation: blink 0.5s infinite;">ENGAGED</span></span>
                        <span>ZOOM: <span style="color:#00C9FF">1.0x</span></span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                with st.spinner('PROCESSING NEURAL LAYERS...'):
                    start_time = time.time()
                    processed_boxes = [] 

                    if model_choice == "Dual-Core Ensemble (Max Accuracy)":
                        p1 = resolve_path("best.pt", r"runs/train/yolov8l_gold/weights/best.pt")
                        p2 = resolve_path("nuclear.pt", r"runs/train/yolov8x_nuclear/weights/best.pt")
                        
                        if not os.path.exists(p1) or not os.path.exists(p2):
                            st.error(f"MISSING MODEL FILES.")
                        else:
                            m1 = YOLO(p1); m2 = YOLO(p2)
                            candidates_boxes, candidates_scores, candidates_labels = [], [], []
                            img_flipped = cv2.flip(image, 1)
                            for m in [m1, m2]:
                                r = m.predict(image, conf=0.10, verbose=False)[0]
                                if len(r.boxes) > 0:
                                    candidates_boxes.append(r.boxes.xyxy.cpu().numpy())
                                    candidates_scores.append(r.boxes.conf.cpu().numpy())
                                    candidates_labels.append(r.boxes.cls.cpu().numpy())
                                r_flip = m.predict(img_flipped, conf=0.10, verbose=False)[0]
                                if len(r_flip.boxes) > 0:
                                    boxes_f = r_flip.boxes.xyxy.cpu().numpy()
                                    candidates_scores.append(r_flip.boxes.conf.cpu().numpy())
                                    candidates_labels.append(r_flip.boxes.cls.cpu().numpy())
                                    fixed_boxes = [[image.shape[1]-b[2], b[1], image.shape[1]-b[0], b[3]] for b in boxes_f]
                                    candidates_boxes.append(np.array(fixed_boxes))

                            final_boxes, final_scores, final_cls = custom_wbf(candidates_boxes, candidates_scores, candidates_labels)
                            res_plotted = image.copy()
                            for box, score, cls_id in zip(final_boxes, final_scores, final_cls):
                                if score < conf_thresh: continue
                                x1, y1, x2, y2 = map(int, box)
                                label = f"{m1.names[int(cls_id)]} {score:.2f}"
                                cv2.rectangle(res_plotted, (x1, y1), (x2, y2), (0, 255, 65), 2)
                                processed_boxes.append((m1.names[int(cls_id)], score))
                            st.image(cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB), width="stretch")
                    else:
                        if model is not None:
                            results = model.predict(image, conf=conf_thresh)
                            st.image(cv2.cvtColor(results[0].plot(), cv2.COLOR_BGR2RGB), width="stretch")
                            for box in results[0].boxes:
                                processed_boxes.append((model.names[int(box.cls[0])].upper(), float(box.conf[0])))

                    st.session_state.inference_time = (time.time() - start_time) * 1000
                    with results_container:
                        st.markdown("<h4 style='color:var(--primary); margin-bottom:15px;'>🎯 MISSION INTELLIGENCE</h4>", unsafe_allow_html=True)
                        # Render results in a more structured grid if many, or single list
                        for name, score in processed_boxes:
                            st.markdown(f"<div class='result-item'><span class='result-label'>{name}</span><span class='result-conf'>{score:.1%}</span></div>", unsafe_allow_html=True)
                        
                        st.markdown(f"<p style='color:#444; font-size:0.8rem; margin-top:20px;'>SIGNAL PROCESSING LATENCY: {st.session_state.inference_time:.1f}ms</p>", unsafe_allow_html=True)

        else:
            st.markdown("<div style='text-align:center; padding:40px; color:#444;'>AWAITING DATA STREAM...</div>", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

with tab2:
    st.markdown('<div class="neo-card"><h3>🛡️ ZERO-TRUST BATTLE DAMAGE ASSESSMENT</h3>', unsafe_allow_html=True)
    st.markdown("<p style='color:#8892b0;'>Authenticates the post-strike satellite feed against adversarial AI manipulation before performing Battle Damage Assessment.</p>", unsafe_allow_html=True)
    
    # Init BDA Engine
    bda_weights = resolve_path("bda_weights.pt", "bda_weights.pt")
    if os.path.exists(bda_weights):
        bda_engine = EquinoxBDAEngine(bda_weights)
        st.success("● MISSION-CRITICAL BDA CORE ONLINE")
    else:
        st.error("⚠️ BDA CORE OFFLINE - MISSING WEIGHTS")
        bda_engine = None

    bc1, bc2 = st.columns(2)
    with bc1:
        pre_file = st.file_uploader("PRE-STRIKE SATELLITE FEED", type=['jpg','jpeg','png'], key="bda_pre")
    with bc2:
        post_file = st.file_uploader("POST-STRIKE SATELLITE FEED (TO BE VERIFIED)", type=['jpg','jpeg','png'], key="bda_post")
        sensitivity = st.radio("🎚️ AUTHENTICATION SENSITIVITY", ["PEACETIME", "ELEVATED"], index=1, help="Elevated mode forces stricter multi-tier signal corroboration.", horizontal=True)

    if pre_file and post_file and bda_engine:
        if st.button("ENGAGE SECURE BDA ANALYSIS", key="engage_bda"):
            
            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as f_pre, \
                 tempfile.NamedTemporaryFile(delete=False, suffix=".png") as f_post:
                f_pre.write(pre_file.getvalue()); f_post.write(post_file.getvalue())
                path_pre, path_post = f_pre.name, f_post.name

            # ---------------------------------------------------------
            # PHASE 1: ZERO-TRUST VERIFICATION OF POST-STRIKE FEED
            # ---------------------------------------------------------
            with st.spinner("PHASE 1: RUNNING 9-LAYER SPECTRAL FORENSICS ON POST-STRIKE FEED..."):
                try:
                    v_engine = EquinoxVerdictEngine(sensitivity=sensitivity)
                    verdict, visualizations = v_engine.analyze(path_post)
                    report_text = v_engine.generate_report_text(verdict)
                    
                    is_spoofed = '🔴' in verdict['VERDICT']
                    is_warn = '🟡' in verdict['VERDICT']
                    
                    if is_spoofed:
                        box_color = "rgba(255, 0, 60, 0.1)"
                        border_color = "#ff003c"
                    elif is_warn:
                        box_color = "rgba(255, 230, 0, 0.1)"
                        border_color = "#ffe600"
                    else:
                        box_color = "rgba(0, 255, 65, 0.1)"
                        border_color = "#00ff41"
                    
                    with st.expander("🛡️ PHASE 1: ZERO-TRUST AUTHENTICITY REPORT", expanded=False):
                        st.markdown(f"""
                        <div style="padding: 20px; border: 2px solid {border_color}; background-color: {box_color}; border-radius: 10px; text-align: center; margin-bottom: 20px;">
                            <h2 style="color: {border_color}; margin: 0; font-family: 'JetBrains Mono', monospace;">{verdict['VERDICT']}</h2>
                            <p style="margin: 10px 0 0 0; color: #fff;">Post-Strike Tamper Probability: <b>{verdict['tamper_probability']:.1%}</b> | Confidence: <b>{verdict['confidence']}</b></p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Tabs for visual output
                        ft0, ft1, ft2, ft3, ft4, ft5 = st.tabs(["🎯 ViT RADAR", "📄 FORENSIC LOG", "🔍 ELA HEATMAP", "🌑 SHADOW PHYSICS", "📋 CLONE DETECT", "📡 NOISE FORENSICS"])
                        
                        with ft0:
                            if visualizations.get('vit_attention') is not None:
                                attn_map = visualizations['vit_attention']
                                attn_map_uint8 = (attn_map * 255).astype(np.uint8)
                                heatmap = cv2.applyColorMap(attn_map_uint8, cv2.COLORMAP_JET)
                                heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
                                st.image(heatmap, width="stretch", caption="AI RADAR SIGNATURE")
                            else:
                                st.warning("Radar failed.")
                        with ft1:
                            st.markdown(f"<div class='telemetry-box' style='border-color:{border_color}; color:#e0e0e0; font-family:\"JetBrains Mono\", monospace; white-space: pre-wrap;'>{report_text}</div>", unsafe_allow_html=True)
                        with ft2:
                            if visualizations.get('ela_heatmap') is not None:
                                st.image(visualizations['ela_heatmap'], use_container_width=True)
                            else:
                                st.warning("ELA visualization unavailable.")
                        with ft3:
                            if visualizations.get('shadow_analysis') is not None:
                                st.image(visualizations['shadow_analysis'], use_container_width=True)
                            else:
                                st.warning("Shadow visualization unavailable.")
                        with ft4:
                            if visualizations.get('copy_move') is not None:
                                st.image(visualizations['copy_move'], use_container_width=True)
                            elif 'copy_move' in verdict['module_details'] and 'error' in verdict['module_details']['copy_move']:
                                st.error("Clone detection failed: " + verdict['module_details']['copy_move']['error'])
                            else:
                                st.warning("Clone detection maps unavailable.")
                        with ft5:
                            if visualizations.get('noise_heatmap') is not None:
                                st.image(visualizations['noise_heatmap'], use_container_width=True)
                            elif 'noise' in verdict['module_details'] and 'error' in verdict['module_details']['noise']:
                                st.error("Noise forensics failed: " + verdict['module_details']['noise']['error'])
                            else:
                                st.warning("Noise trace visualization unavailable.")

                except Exception as e:
                    st.error(f"VERIFICATION FAILURE: {str(e)}")
                    is_spoofed = False

            # ---------------------------------------------------------
            # PHASE 2: BATTLE DAMAGE ASSESSMENT
            # ---------------------------------------------------------
            if is_spoofed:
                st.warning("🚨 ADVISORY: Intelligence feed authenticity check FAILED. BDA results may be adversarial.")
            
            with st.spinner("PHASE 2: ANALYZING KINETIC IMPACT..."):
                report, aligned_img, intrep = bda_engine.run_bda(path_pre, path_post)
                
                with st.expander("💥 PHASE 2: BATTLE DAMAGE ASSESSMENT", expanded=False):
                    # Visual Overlay logic
                    overlay = aligned_img.copy()
                    for box in report["destroyed"]:
                        cv2.rectangle(overlay, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 0, 255), 3)
                        cv2.putText(overlay, "DESTROYED", (int(box[0]), int(box[1])-10), 0, 0.6, (0, 0, 255), 2)
                    for box in report["damaged"]:
                        cv2.rectangle(overlay, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 165, 255), 3)
                        cv2.putText(overlay, "DAMAGED", (int(box[0]), int(box[1])-10), 0, 0.6, (0, 165, 255), 2)
                    for box in report["intact"]:
                        cv2.rectangle(overlay, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 255, 0), 2)
                    if "craters" in report:
                        for box in report["craters"]:
                            cv2.rectangle(overlay, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (255, 255, 0), 2)
                            cv2.putText(overlay, "ANOMALY", (int(box[0]), int(box[1])-5), 0, 0.4, (255, 255, 0), 1)

                    st.markdown("#### 🛰️ TACTICAL BDA COMPARISON")
                    img_pre_cv = cv2.imdecode(np.frombuffer(pre_file.getvalue(), np.uint8), 1)

                    comp_c1, comp_c2 = st.columns(2)
                    with comp_c1:
                        st.markdown("<p style='text-align:center; color:#8892b0;'>PRE-STRIKE (ORIGINAL MESH)</p>", unsafe_allow_html=True)
                        st.image(cv2.cvtColor(img_pre_cv, cv2.COLOR_BGR2RGB), width="stretch")
                    with comp_c2:
                        st.markdown("<p style='text-align:center; color:#ff003c;'>POST-STRIKE (BDA OVERLAY)</p>", unsafe_allow_html=True)
                        st.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), width="stretch")

                    final_border = "#ff003c" if not is_spoofed else "#27272f"
                    final_color  = "#ff003c" if not is_spoofed else "#8892b0"
                    
                    intrep_prefix = "⚠️ INVALIDATED INTREP" if is_spoofed else "🚩 STRATEGIC INTREP"

                    st.markdown(f"""
                    <div class="telemetry-box" style="border-color:{final_border}; color:{final_color}; font-size:1.1rem; line-height:1.5;">
                        <b style="letter-spacing:2px;">{intrep_prefix} (INTELLIGENCE REPORT)</b><br><br>
                        {intrep.replace(chr(10), '<br>')}
                    </div>
                    """, unsafe_allow_html=True)

                    # STORE STATE FOR CHAT PERSISTENCE
                    st.session_state.last_bda_report = report
                    st.session_state.last_path_post = path_post
                    st.session_state.last_bda_intrep = intrep
                    st.session_state.bda_complete = True

            # DO NOT cleanup immediately - the VLM needs path_post for the chat
    
    # ---------------------------------------------------------
    # PHASE 3: PERSISTENT COMMANDER'S CHAT (SENTINEL VLM)
    # ---------------------------------------------------------
    if st.session_state.get("bda_complete"):
        st.markdown("---")
        st.markdown("<div class='neo-card'>", unsafe_allow_html=True)
        st.markdown("#### 💬 SENTINEL — AI STAFF OFFICER")
        
        if "messages" not in st.session_state:
            st.session_state.messages = []

        # Display chat history
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # Chat interaction
        if prompt := st.chat_input("Task SENTINEL for specific battlefield assessment..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("SENTINEL ANALYZING FEED..."):
                    try:
                        officer = SentinelStaffOfficer(model="llava")
                        report = st.session_state.last_bda_report
                        path_post = st.session_state.last_path_post
                        
                        bda_summary = f"Craters: {len(report.get('craters', []))}, Destroyed: {len(report['destroyed'])}, Damaged: {len(report['damaged'])}"
                        response = officer.analyze_strike(path_post, prompt, bda_stats=bda_summary)
                        st.markdown(response)
                        st.session_state.messages.append({"role": "assistant", "content": response})
                    except Exception as e:
                        st.error(f"SENTINEL OFFLINE: {str(e)}")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown("<br><br><center style='color:#444; letter-spacing:2px;'>EQUINOX DEFENSE SYSTEMS © 2025</center>", unsafe_allow_html=True)
