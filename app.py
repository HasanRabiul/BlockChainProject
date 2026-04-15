import os
import io
import time
import hashlib
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input

from blockchain_client import load_config, InsuranceAuditClient

# =========================================================
# CONFIG
# =========================================================
MODEL_PATH = "best_resnet50_finetuned.keras"
AUDIT_LOG_PATH = "audit_log.csv"
CLASS_NAMES = ["01-minor", "02-moderate", "03-severe"]
IMAGE_SIZE = (320, 320)

# =========================================================
# PAGE CONFIG & GLOBAL STYLES
# =========================================================
st.set_page_config(
    page_title="Vehicle Damage Severity Detection",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

/* ── Root palette ── */
:root {
    --bg:        #0d0f14;
    --surface:   #13161e;
    --card:      #1a1e2a;
    --border:    #252a38;
    --accent:    #4f8ef7;
    --accent2:   #7c5cfc;
    --minor:     #22c55e;
    --moderate:  #f59e0b;
    --severe:    #ef4444;
    --text:      #e8eaf0;
    --muted:     #7b82a0;
    --radius:    14px;
}

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--bg);
    color: var(--text);
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 2.5rem 4rem; max-width: 1280px; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: var(--surface);
    border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] .block-container { padding: 2rem 1.4rem; }

/* ── App title banner ── */
.app-hero {
    background: linear-gradient(135deg, #1a2340 0%, #0d1428 50%, #161030 100%);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 2.2rem 2.4rem 2rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.app-hero::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 220px; height: 220px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(79,142,247,.18) 0%, transparent 70%);
}
.app-hero::after {
    content: '';
    position: absolute;
    bottom: -40px; left: 40px;
    width: 160px; height: 160px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(124,92,252,.14) 0%, transparent 70%);
}
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 2rem;
    font-weight: 800;
    letter-spacing: -0.5px;
    margin: 0 0 .4rem;
    background: linear-gradient(90deg, #e8eaf0, #4f8ef7);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.hero-sub {
    color: var(--muted);
    font-size: .93rem;
    font-weight: 300;
    margin: 0;
    max-width: 560px;
    line-height: 1.6;
}

/* ── Section headers ── */
.section-header {
    font-family: 'Syne', sans-serif;
    font-size: 1.1rem;
    font-weight: 700;
    color: var(--text);
    letter-spacing: .3px;
    margin: 1.8rem 0 .9rem;
    display: flex;
    align-items: center;
    gap: .5rem;
}
.section-header::after {
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
    margin-left: .6rem;
}

/* ── Stat cards ── */
.stat-row { display: flex; gap: 1rem; margin-bottom: 1.4rem; }
.stat-card {
    flex: 1;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.1rem 1.3rem;
}
.stat-label { font-size: .75rem; color: var(--muted); letter-spacing: .6px; text-transform: uppercase; margin-bottom: .4rem; }
.stat-value { font-family: 'Syne', sans-serif; font-size: 1.4rem; font-weight: 700; color: var(--text); }
.stat-value.minor  { color: var(--minor); }
.stat-value.moderate { color: var(--moderate); }
.stat-value.severe { color: var(--severe); }

/* ── Severity badge ── */
.badge {
    display: inline-block;
    padding: .35rem .9rem;
    border-radius: 99px;
    font-size: .82rem;
    font-weight: 600;
    letter-spacing: .3px;
    font-family: 'Syne', sans-serif;
}
.badge-minor    { background: rgba(34,197,94,.15);  color: var(--minor);    border: 1px solid rgba(34,197,94,.3); }
.badge-moderate { background: rgba(245,158,11,.15); color: var(--moderate); border: 1px solid rgba(245,158,11,.3); }
.badge-severe   { background: rgba(239,68,68,.15);  color: var(--severe);   border: 1px solid rgba(239,68,68,.3); }

/* ── Upload zone ── */
[data-testid="stFileUploader"] {
    border: 2px dashed var(--border) !important;
    border-radius: var(--radius) !important;
    background: var(--card) !important;
    transition: border-color .2s;
}
[data-testid="stFileUploader"]:hover { border-color: var(--accent) !important; }

/* ── Inputs & selects ── */
input, textarea, select,
[data-baseweb="input"] input,
[data-baseweb="textarea"] textarea {
    background: var(--card) !important;
    border-color: var(--border) !important;
    color: var(--text) !important;
    border-radius: 8px !important;
}
input:focus, textarea:focus { border-color: var(--accent) !important; box-shadow: 0 0 0 3px rgba(79,142,247,.15) !important; }
label { color: var(--muted) !important; font-size: .82rem !important; letter-spacing: .4px; }

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
    font-size: .9rem !important;
    padding: .55rem 1.4rem !important;
    transition: opacity .2s, transform .15s !important;
    cursor: pointer !important;
}
.stButton > button:hover { opacity: .88 !important; transform: translateY(-1px) !important; }
.stButton > button:active { transform: translateY(0) !important; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: var(--surface) !important;
    border-bottom: 1px solid var(--border) !important;
    gap: .3rem;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--muted) !important;
    border-radius: 8px 8px 0 0 !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
    font-size: .88rem !important;
    padding: .6rem 1.2rem !important;
}
.stTabs [aria-selected="true"] {
    background: var(--card) !important;
    color: var(--accent) !important;
    border-bottom: 2px solid var(--accent) !important;
}

/* ── Radio mode selector ── */
[data-testid="stRadio"] > div {
    display: flex;
    gap: .8rem;
    flex-wrap: wrap;
}
[data-testid="stRadio"] label {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    padding: .6rem 1.4rem !important;
    cursor: pointer !important;
    transition: border-color .2s !important;
    color: var(--text) !important;
    font-size: .9rem !important;
}
[data-testid="stRadio"] label:has(input:checked) {
    border-color: var(--accent) !important;
    background: rgba(79,142,247,.12) !important;
}

/* ── Dataframe ── */
[data-testid="stDataFrame"] { border-radius: var(--radius); overflow: hidden; }

/* ── Alerts ── */
.stSuccess, .stInfo, .stWarning, .stError {
    border-radius: 8px !important;
    font-size: .88rem !important;
}

/* ── Code block ── */
code, pre { background: var(--surface) !important; border-radius: 6px !important; }

/* ── Hash display card ── */
.hash-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1rem 1.2rem;
    font-family: 'DM Mono', monospace;
    font-size: .78rem;
    color: var(--accent);
    word-break: break-all;
    line-height: 1.7;
}

/* ── Sidebar info ── */
.sidebar-info {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.1rem 1.2rem;
    margin-bottom: 1rem;
}
.sidebar-info .si-label { font-size: .72rem; color: var(--muted); text-transform: uppercase; letter-spacing: .6px; margin-bottom: .2rem; }
.sidebar-info .si-value { font-family: 'Syne', sans-serif; font-size: .92rem; font-weight: 600; color: var(--text); }

/* ── Divider ── */
hr { border-color: var(--border) !important; margin: 2rem 0 !important; }

/* ── Probability bars ── */
.prob-row { display: flex; align-items: center; gap: .8rem; margin-bottom: .6rem; }
.prob-label { font-size: .8rem; width: 120px; color: var(--muted); flex-shrink: 0; }
.prob-bar-bg { flex: 1; height: 8px; background: var(--surface); border-radius: 99px; overflow: hidden; }
.prob-bar { height: 100%; border-radius: 99px; transition: width .5s ease; }
.prob-pct { font-size: .8rem; color: var(--text); width: 46px; text-align: right; flex-shrink: 0; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--surface); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--accent); }

/* ── Sidebar status pill ── */
.status-pill {
    display: inline-block;
    padding: .25rem .8rem;
    border-radius: 99px;
    font-size: .76rem;
    font-weight: 600;
    font-family: 'Syne', sans-serif;
}
.status-connected    { background: rgba(34,197,94,.18); color: var(--minor); border: 1px solid rgba(34,197,94,.3); }
.status-disconnected { background: rgba(239,68,68,.15); color: var(--severe); border: 1px solid rgba(239,68,68,.25); }
</style>
""", unsafe_allow_html=True)

# =========================================================
# SESSION STATE INIT
# =========================================================
_state_defaults = {
    "prediction_done": False, "pred_class": None, "confidence": None,
    "probs": None, "image_bytes": None, "display_image": None,
    "current_file_name": None, "image_hash": None,
    "batch_done": False, "batch_results": [], "batch_individual_hashes": [],
    "batch_parent_hash": None, "batch_parent_claim_id": None,
    "independent_read_claim": None,
}
for k, v in _state_defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# =========================================================
# LOAD MODEL & BLOCKCHAIN CLIENT
# =========================================================
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_resource
def load_blockchain_client():
    config = load_config()
    return InsuranceAuditClient(config)

# =========================================================
# HELPERS
# =========================================================
@st.cache_data
def preprocess_image_cached(image_bytes: bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    display_image = image.copy()
    image = image.resize(IMAGE_SIZE)
    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)
    image_array = preprocess_input(image_array)
    return display_image, image_array

def predict_damage(model, image_array):
    probs = model(image_array, training=False).numpy()[0]
    pred_index = int(np.argmax(probs))
    pred_class = CLASS_NAMES[pred_index]
    confidence = float(probs[pred_index])
    return pred_class, confidence, probs

def generate_sha256(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()

def generate_parent_hash(individual_hashes: list) -> str:
    combined = "".join(individual_hashes)
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()

def save_record(claim_id, pred_class, confidence, image_hash):
    record = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "claim_id": claim_id,
        "predicted_class": pred_class,
        "confidence": round(confidence, 4),
        "image_hash": image_hash
    }
    if os.path.exists(AUDIT_LOG_PATH):
        df = pd.read_csv(AUDIT_LOG_PATH)
        df = pd.concat([df, pd.DataFrame([record])], ignore_index=True)
    else:
        df = pd.DataFrame([record])
    df.to_csv(AUDIT_LOG_PATH, index=False)
    return record

def save_batch_records(batch_records: list):
    new_df = pd.DataFrame(batch_records)
    if os.path.exists(AUDIT_LOG_PATH):
        existing_df = pd.read_csv(AUDIT_LOG_PATH)
        df = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        df = new_df
    df.to_csv(AUDIT_LOG_PATH, index=False)

def severity_explanation(pred_class):
    explanations = {
        "01-minor":   "Low visible damage such as small dents or light scratches.",
        "02-moderate":"Noticeable damage that may affect multiple body parts.",
        "03-severe":  "Heavy visible damage likely requiring major repair.",
    }
    return explanations.get(pred_class, "Unknown severity.")

def severity_css_class(pred_class):
    return {"01-minor": "minor", "02-moderate": "moderate", "03-severe": "severe"}.get(pred_class, "")

def prob_bar_color(class_name):
    return {"01-minor": "#22c55e", "02-moderate": "#f59e0b", "03-severe": "#ef4444"}.get(class_name, "#4f8ef7")

def reset_prediction_state():
    for k in ["prediction_done","pred_class","confidence","probs",
              "image_bytes","display_image","current_file_name","image_hash"]:
        st.session_state[k] = _state_defaults[k]

def reset_batch_state():
    for k in ["batch_done","batch_results","batch_individual_hashes",
              "batch_parent_hash","batch_parent_claim_id"]:
        st.session_state[k] = _state_defaults[k]

def format_claim_data(claim_data):
    try:
        created_at = datetime.fromtimestamp(int(claim_data[6])).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        created_at = str(claim_data[6])
    try:
        updated_at = datetime.fromtimestamp(int(claim_data[7])).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        updated_at = str(claim_data[7])

    status_map = {0: "Submitted", 1: "Assessed", 2: "Approved", 3: "Rejected"}
    status_value = int(claim_data[5]) if claim_data[5] is not None else -1

    return {
        "exists": bool(claim_data[0]),
        "claimId": claim_data[1],
        "imageHash": claim_data[2],
        "predictedClass": claim_data[3],
        "confidenceBps": int(claim_data[4]),
        "confidencePercent": round(int(claim_data[4]) / 100, 2),
        "statusValue": status_value,
        "statusLabel": status_map.get(status_value, f"Unknown ({status_value})"),
        "createdAt": created_at,
        "updatedAt": updated_at,
        "submittedBy": claim_data[8],
        "updatedBy": claim_data[9],
    }

def render_claim_card(claim):
    col1, col2 = st.columns(2)
    with col1:
        st.text_input("Claim ID",          value=claim["claimId"],          disabled=True, key="claim_card_1")
        st.text_input("Predicted Class",   value=claim["predictedClass"],   disabled=True, key="claim_card_2")
        st.text_input("Confidence",
            value=f'{claim["confidenceBps"]} bps ({claim["confidencePercent"]:.2f}%)',
            disabled=True, key="claim_card_3")
        st.text_input("Status",            value=claim["statusLabel"],      disabled=True, key="claim_card_4")
        st.text_input("Created At",        value=claim["createdAt"],        disabled=True, key="claim_card_5")
    with col2:
        st.text_input("Updated At",        value=claim["updatedAt"],        disabled=True, key="claim_card_6")
        st.text_input("Submitted By",      value=claim["submittedBy"],      disabled=True, key="claim_card_7")
        st.text_input("Updated By",        value=claim["updatedBy"],        disabled=True, key="claim_card_8")
        st.text_area("Image Hash",         value=claim["imageHash"],        height=120, disabled=True, key="claim_card_9")

# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown("""
    <p style="font-family:'Syne',sans-serif;font-size:1.15rem;font-weight:800;
    color:#e8eaf0;margin:0 0 1.2rem;letter-spacing:-.3px;">
    ⚙️ System Info
    </p>""", unsafe_allow_html=True)

    for label, val in [
        ("Model",       "Fine-tuned ResNet50"),
        ("Input Size",  "320 × 320 px"),
        ("Classes",     "Minor · Moderate · Severe"),
        ("Course",      "Practical Deep Learning – Winter 2026"),
        ("Extension",   "Blockchain Audit Trail"),
    ]:
        st.markdown(f"""
        <div class="sidebar-info">
            <div class="si-label">{label}</div>
            <div class="si-value">{val}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

# =========================================================
# HERO BANNER
# =========================================================
st.markdown("""
<div class="app-hero">
    <div class="hero-title">🚗 Vehicle Damage Severity Detection</div>
    <p class="hero-sub">
        Single-image and batch prediction using a fine-tuned ResNet50 model,
        with SHA-256 hashing and a Sepolia blockchain audit trail for tamper-evident insurance claims.
    </p>
</div>""", unsafe_allow_html=True)

# =========================================================
# LOAD MODEL
# =========================================================
try:
    model = load_model()
    st.success("✅ Model loaded successfully.")
except Exception as e:
    st.error(f"❌ Error loading model: {e}")
    st.stop()

# =========================================================
# LOAD BLOCKCHAIN CLIENT
# =========================================================
blockchain_enabled = True
try:
    bc_client = load_blockchain_client()
    st.sidebar.markdown("""<span class="status-pill status-connected">🔗 Blockchain Connected</span>""",
                        unsafe_allow_html=True)
except Exception as e:
    blockchain_enabled = False
    bc_client = None
    st.sidebar.markdown("""<span class="status-pill status-disconnected">⚠️ Blockchain Offline</span>""",
                        unsafe_allow_html=True)
    st.sidebar.caption(str(e))

# =========================================================
# MODE SELECTOR
# =========================================================
st.markdown('<div class="section-header">📋 Prediction Mode</div>', unsafe_allow_html=True)
mode = st.radio(
    "Select Mode",
    ["Single Image Prediction", "Batch Prediction"],
    horizontal=True,
    label_visibility="collapsed"
)

st.markdown("<br>", unsafe_allow_html=True)

# =========================================================
# 1) SINGLE IMAGE PREDICTION
# =========================================================
if mode == "Single Image Prediction":
    st.markdown('<div class="section-header">🖼️ Single Image Analysis</div>', unsafe_allow_html=True)

    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        claim_id = st.text_input(
            "Claim ID",
            placeholder="e.g. CLM-2026-001",
            help="Unique identifier for this insurance claim"
        )
        uploaded_file = st.file_uploader(
            "Upload vehicle image",
            type=["jpg", "jpeg", "png"],
            key="single",
            help="Supported formats: JPG, JPEG, PNG"
        )

        if uploaded_file is not None:
            if st.session_state.current_file_name != uploaded_file.name:
                reset_prediction_state()
                st.session_state.current_file_name = uploaded_file.name

            image_bytes = uploaded_file.getvalue()
            display_image, image_array = preprocess_image_cached(image_bytes)

            st.session_state.image_bytes = image_bytes
            st.session_state.display_image = display_image

            st.image(display_image, caption=f"📎 {uploaded_file.name}", use_container_width=True)

            if st.button("🔍 Analyse Damage Severity", key="predict_single"):
                progress_text = st.empty()
                progress_bar = st.progress(0)

                progress_text.markdown("*Starting prediction…* `0%`")
                time.sleep(0.1); progress_bar.progress(20)
                progress_text.markdown("*Preprocessing image…* `20%`")
                time.sleep(0.1); progress_bar.progress(50)
                progress_text.markdown("*Running model inference…* `50%`")

                pred_class, confidence, probs = predict_damage(model, image_array)
                image_hash = generate_sha256(image_bytes)
                progress_bar.progress(80)
                progress_text.markdown("*Finalising result…* `80%`")
                time.sleep(0.1)

                st.session_state.prediction_done = True
                st.session_state.pred_class      = pred_class
                st.session_state.confidence      = confidence
                st.session_state.probs           = probs
                st.session_state.image_hash      = image_hash

                progress_bar.progress(100)
                progress_text.markdown("*Complete!* ✅ `100%`")
                time.sleep(0.3)
                progress_bar.empty(); progress_text.empty()

    # ── Results panel ──
    with col_right:
        if st.session_state.prediction_done:
            pred_class = st.session_state.pred_class
            confidence = st.session_state.confidence
            probs      = st.session_state.probs
            image_hash = st.session_state.image_hash
            css_cls    = severity_css_class(pred_class)

            st.markdown(f"""
            <div class="stat-row">
                <div class="stat-card">
                    <div class="stat-label">Severity</div>
                    <div class="stat-value {css_cls}">{pred_class.split('-',1)[1].capitalize()}</div>
                </div>
                <div class="stat-card">
                    <div class="stat-label">Confidence</div>
                    <div class="stat-value">{confidence * 100:.1f}%</div>
                </div>
            </div>
            <span class="badge badge-{css_cls}">{pred_class}</span>
            """, unsafe_allow_html=True)

            st.caption(severity_explanation(pred_class))

            # ── Probability bars ──
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("**Class Probabilities**")
            for cls, prob in zip(CLASS_NAMES, probs):
                color = prob_bar_color(cls)
                pct   = prob * 100
                st.markdown(f"""
                <div class="prob-row">
                    <span class="prob-label">{cls}</span>
                    <div class="prob-bar-bg">
                        <div class="prob-bar" style="width:{pct:.1f}%;background:{color};"></div>
                    </div>
                    <span class="prob-pct">{pct:.1f}%</span>
                </div>""", unsafe_allow_html=True)

            # ── Image hash ──
            with st.expander("🔑 SHA-256 Image Hash"):
                st.markdown(f'<div class="hash-card">{image_hash}</div>', unsafe_allow_html=True)

            # ── Save record ──
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("💾 Save Prediction Record", key="save_single"):
                if not claim_id.strip():
                    st.warning("⚠️ Please enter a Claim ID before saving.")
                else:
                    saved_record = save_record(
                        claim_id=claim_id.strip(),
                        pred_class=pred_class,
                        confidence=confidence,
                        image_hash=image_hash
                    )
                    st.success("✅ Prediction record saved successfully.")
                    st.json(saved_record)

            # ── Blockchain ──
            st.markdown('<div class="section-header">🔗 Blockchain Actions</div>', unsafe_allow_html=True)

            if not claim_id.strip():
                st.info("ℹ️ Enter a Claim ID above to enable blockchain actions.")
            elif not blockchain_enabled:
                st.warning("⚠️ Blockchain client is not connected. Check your `.env` settings.")
            else:
                bc1, bc2 = st.columns(2)
                with bc1:
                    if st.button("📤 Store on Sepolia", key="single_store"):
                        try:
                            confidence_bps = int(round(confidence * 10000))
                            tx_hash, receipt = bc_client.submit_claim(
                                claim_id=claim_id.strip(),
                                image_hash=image_hash,
                                predicted_class=pred_class,
                                confidence_bps=confidence_bps
                            )
                            st.success("✅ Claim stored on Sepolia.")
                            st.caption(f"TX Status: {receipt.get('status')}")
                            st.code(tx_hash)
                        except Exception as e:
                            st.error(f"❌ {e}")

                with bc2:
                    if st.button("✔️ Verify Hash", key="single_verify"):
                        try:
                            verified = bc_client.verify_image_hash(
                                claim_id=claim_id.strip(),
                                image_hash=image_hash
                            )
                            if verified:
                                st.success("✅ Hash verified on blockchain.")
                            else:
                                st.error("❌ Hash mismatch — possible tampering.")
                        except Exception as e:
                            st.error(f"❌ {e}")

                if st.button("📖 Read Claim from Blockchain", key="single_read"):
                    try:
                        claim_data = bc_client.get_claim(claim_id.strip())
                        formatted_claim = format_claim_data(claim_data)
                        st.success("✅ Claim retrieved.")
                        st.json(formatted_claim)
                    except Exception as e:
                        st.error(f"❌ {e}")
        else:
            st.markdown("""
            <div style="
                border:1px dashed #252a38;
                border-radius:14px;
                padding:3rem 2rem;
                text-align:center;
                color:#7b82a0;
                margin-top:1rem;
            ">
                <div style="font-size:2.5rem;margin-bottom:.8rem;">🔍</div>
                <div style="font-family:'Syne',sans-serif;font-weight:700;font-size:1rem;margin-bottom:.4rem;color:#b0b8d0;">
                    Awaiting Analysis
                </div>
                <div style="font-size:.85rem;">Upload an image and click <em>Analyse</em> to see results here.</div>
            </div>""", unsafe_allow_html=True)


# =========================================================
# 2) BATCH PREDICTION
# =========================================================
elif mode == "Batch Prediction":
    st.markdown('<div class="section-header">📦 Batch Analysis</div>', unsafe_allow_html=True)

    st.info(
        "Upload multiple vehicle images with a **parent Claim ID**. "
        "Each image receives a sub-claim ID (`CLM-001-1`, `-2`, …), "
        "an individual SHA-256 hash, and a **parent hash** (hash of all hashes) "
        "for tamper-evident audit. All can be stored on the Sepolia blockchain."
    )

    parent_claim_id = st.text_input(
        "Parent Claim ID",
        placeholder="e.g. CLM-2026-001",
        help="A single claim ID that groups all uploaded images"
    )

    uploaded_files = st.file_uploader(
        "Upload vehicle images (multiple)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="batch_predict"
    )

    if uploaded_files:
        st.caption(f"**{len(uploaded_files)} image(s) ready for processing.**")

        if st.button("🚀 Run Batch Prediction", key="run_batch_prediction"):
            if not parent_claim_id.strip():
                st.error("❌ Please enter a Parent Claim ID before running batch prediction.")
                st.stop()

            reset_batch_state()

            results, audit_records, individual_hashes = [], [], []
            progress_bar  = st.progress(0)
            progress_text = st.empty()
            total = len(uploaded_files)

            for i, uploaded_file in enumerate(uploaded_files, start=1):
                image_bytes = uploaded_file.getvalue()
                _, image_array = preprocess_image_cached(image_bytes)

                pred_class, confidence, probs = predict_damage(model, image_array)
                image_hash = generate_sha256(image_bytes)
                individual_hashes.append(image_hash)

                sub_claim_id = f"{parent_claim_id.strip()}-{i}"
                results.append({
                    "sub_claim_id": sub_claim_id,
                    "filename": uploaded_file.name,
                    "predicted_class": pred_class,
                    "confidence": round(confidence, 4),
                    "prob_01_minor":    round(float(probs[0]), 4),
                    "prob_02_moderate": round(float(probs[1]), 4),
                    "prob_03_severe":   round(float(probs[2]), 4),
                    "image_hash": image_hash
                })
                audit_records.append({
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "claim_id": sub_claim_id,
                    "predicted_class": pred_class,
                    "confidence": round(confidence, 4),
                    "image_hash": image_hash
                })

                pct = int((i / total) * 100)
                progress_bar.progress(pct)
                progress_text.markdown(f"Processing `{uploaded_file.name}` — image **{i}/{total}** … `{pct}%`")

            parent_hash = generate_parent_hash(individual_hashes)
            save_batch_records(audit_records)

            st.session_state.batch_done              = True
            st.session_state.batch_results           = results
            st.session_state.batch_individual_hashes = individual_hashes
            st.session_state.batch_parent_hash       = parent_hash
            st.session_state.batch_parent_claim_id   = parent_claim_id.strip()

            progress_bar.empty(); progress_text.empty()

    # ── Batch results ──
    if st.session_state.batch_done:
        results              = st.session_state.batch_results
        individual_hashes    = st.session_state.batch_individual_hashes
        parent_hash          = st.session_state.batch_parent_hash
        stored_parent_claim_id = st.session_state.batch_parent_claim_id

        st.success(f"✅ Batch complete — **{len(results)} images** processed.")

        # Summary stats
        counts = {cls: sum(1 for r in results if r["predicted_class"] == cls) for cls in CLASS_NAMES}
        c1, c2, c3 = st.columns(3)
        for col, cls, label in zip([c1, c2, c3], CLASS_NAMES, ["Minor", "Moderate", "Severe"]):
            css = severity_css_class(cls)
            col.markdown(f"""
            <div class="stat-card">
                <div class="stat-label">{label}</div>
                <div class="stat-value {css}">{counts[cls]}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-header">📊 Prediction Results</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(results), use_container_width=True)

        st.markdown('<div class="section-header">🔐 Hash Summary</div>', unsafe_allow_html=True)
        hash_summary = pd.DataFrame({
            "sub_claim_id": [r["sub_claim_id"] for r in results],
            "filename":     [r["filename"]      for r in results],
            "image_hash":   individual_hashes
        })
        st.dataframe(hash_summary, use_container_width=True)

        st.markdown("**Parent Hash** *(SHA-256 of all individual hashes combined)*")
        st.markdown(f'<div class="hash-card">{parent_hash}</div>', unsafe_allow_html=True)

        # Download CSV
        parent_row = pd.DataFrame([{
            "sub_claim_id": f"{stored_parent_claim_id} [PARENT]",
            "filename": "— ALL IMAGES —",
            "predicted_class": "", "confidence": "",
            "prob_01_minor": "", "prob_02_moderate": "", "prob_03_severe": "",
            "image_hash": parent_hash
        }])
        export_df = pd.concat([pd.DataFrame(results), parent_row], ignore_index=True)
        csv = export_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Predictions CSV (with Parent Hash)",
            data=csv,
            file_name=f"batch_predictions_{stored_parent_claim_id}.csv",
            mime="text/csv"
        )

        # ── Blockchain (batch) ──
        st.markdown('<div class="section-header">🔗 Blockchain Actions</div>', unsafe_allow_html=True)

        if not blockchain_enabled:
            st.warning("⚠️ Blockchain client is not connected. Check your `.env` settings.")
        else:
            st.caption(
                "Store each sub-claim hash individually on Sepolia, then store the "
                "parent hash as a single top-level record that links the whole batch."
            )

            bca, bcb = st.columns(2)
            with bca:
                if st.button("📤 Store All Sub-Claim Hashes", key="batch_store_all"):
                    bc_progress = st.progress(0)
                    bc_text     = st.empty()
                    total_sub   = len(results)
                    all_success = True

                    for idx, result in enumerate(results, start=1):
                        sub_claim_id   = result["sub_claim_id"]
                        image_hash     = result["image_hash"]
                        pred_class     = result["predicted_class"]
                        confidence_bps = int(round(float(result["confidence"]) * 10000))
                        bc_text.markdown(f"Submitting `{sub_claim_id}` ({idx}/{total_sub})…")
                        try:
                            tx_hash, receipt = bc_client.submit_claim(
                                claim_id=sub_claim_id,
                                image_hash=image_hash,
                                predicted_class=pred_class,
                                confidence_bps=confidence_bps
                            )
                            st.write(f"✅ **{sub_claim_id}** — TX: `{tx_hash}` | Status: {receipt.get('status')}")
                        except Exception as e:
                            st.error(f"❌ Failed for {sub_claim_id}: {e}")
                            all_success = False
                        bc_progress.progress(int((idx / total_sub) * 100))

                    bc_progress.empty(); bc_text.empty()
                    if all_success:
                        st.success("✅ All sub-claim hashes stored on Sepolia.")
                    else:
                        st.warning("⚠️ Some sub-claims failed. See errors above.")

            with bcb:
                if st.button("📤 Store Parent Hash", key="batch_store_parent"):
                    try:
                        tx_hash, receipt = bc_client.submit_claim(
                            claim_id=stored_parent_claim_id,
                            image_hash=parent_hash,
                            predicted_class="parent",
                            confidence_bps=0
                        )
                        st.success("✅ Parent hash stored on Sepolia.")
                        st.caption(f"TX Status: {receipt.get('status')}")
                        st.code(tx_hash)
                    except Exception as e:
                        st.error(f"❌ {e}")

            bcc, bcd = st.columns(2)
            with bcc:
                if st.button("✔️ Verify All Sub-Claim Hashes", key="batch_verify_all"):
                    all_verified = True
                    for result in results:
                        sub_claim_id = result["sub_claim_id"]
                        image_hash   = result["image_hash"]
                        try:
                            verified = bc_client.verify_image_hash(
                                claim_id=sub_claim_id,
                                image_hash=image_hash
                            )
                            icon = "✅" if verified else "❌"
                            status = "verified" if verified else "mismatch — check tampering"
                            st.write(f"{icon} **{sub_claim_id}** — {status}")
                            if not verified:
                                all_verified = False
                        except Exception as e:
                            st.error(f"Verification error for {sub_claim_id}: {e}")
                            all_verified = False
                    if all_verified:
                        st.success("✅ All sub-claim hashes verified on Sepolia.")
                    else:
                        st.warning("⚠️ One or more sub-claims failed verification.")

            with bcd:
                if st.button("✔️ Verify Parent Hash", key="batch_verify_parent"):
                    try:
                        verified = bc_client.verify_image_hash(
                            claim_id=stored_parent_claim_id,
                            image_hash=parent_hash
                        )
                        if verified:
                            st.success("✅ Parent hash verified on Sepolia.")
                        else:
                            st.error("❌ Parent hash mismatch — possible tampering.")
                    except Exception as e:
                        st.error(f"❌ {e}")

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("**Read a specific claim record from the blockchain:**")
            read_claim_id = st.text_input(
                "Claim ID to read",
                placeholder=f"{stored_parent_claim_id} or {stored_parent_claim_id}-1",
                key="batch_read_input"
            )
            if st.button("📖 Read Claim", key="batch_read"):
                if not read_claim_id.strip():
                    st.warning("⚠️ Enter a Claim ID to read.")
                else:
                    try:
                        claim_data     = bc_client.get_claim(read_claim_id.strip())
                        formatted_claim = format_claim_data(claim_data)
                        st.success(f"✅ Claim `{read_claim_id.strip()}` retrieved.")
                        st.json(formatted_claim)
                    except Exception as e:
                        st.error(f"❌ {e}")


# =========================================================
# INDEPENDENT BLOCKCHAIN CLAIM MANAGER
# =========================================================
st.markdown("---")
st.markdown('<div class="section-header">🔗 Independent Blockchain Claim Manager</div>', unsafe_allow_html=True)
st.caption(
    "Read, verify, and update blockchain claim records independently — "
    "no image upload required."
)

if not blockchain_enabled:
    st.warning("⚠️ Blockchain client is not connected. Check your `.env` settings.")
else:
    bc_tab1, bc_tab2, bc_tab3 = st.tabs(["📖 Read Claim", "✔️ Verify Hash", "✏️ Update Status"])

    # ── Read ──
    with bc_tab1:
        read_claim_id_ind = st.text_input(
            "Claim ID",
            placeholder="e.g. CLM-2026-001",
            key="independent_read_claim_id"
        )
        if st.button("📖 Read Claim from Blockchain", key="independent_read_btn"):
            if not read_claim_id_ind.strip():
                st.warning("⚠️ Please enter a Claim ID.")
            else:
                try:
                    claim_data = bc_client.get_claim(read_claim_id_ind.strip())
                    st.session_state.independent_read_claim = format_claim_data(claim_data)
                    st.success("✅ Claim retrieved successfully.")
                except Exception as e:
                    st.error(f"❌ {e}")

        if st.session_state.independent_read_claim:
            render_claim_card(st.session_state.independent_read_claim)

    # ── Verify ──
    with bc_tab2:
        verify_claim_id_ind = st.text_input(
            "Claim ID",
            placeholder="e.g. CLM-2026-001",
            key="independent_verify_claim_id"
        )
        verify_hash_ind = st.text_area(
            "Image Hash",
            value="",
            height=100,
            placeholder="Paste the SHA-256 hash here…",
            key="independent_verify_hash"
        )
        if st.button("✔️ Verify Hash on Blockchain", key="independent_verify_btn"):
            if not verify_claim_id_ind.strip():
                st.warning("⚠️ Please enter a Claim ID.")
            elif not verify_hash_ind.strip():
                st.warning("⚠️ Please enter an image hash.")
            else:
                try:
                    verified = bc_client.verify_image_hash(
                        claim_id=verify_claim_id_ind.strip(),
                        image_hash=verify_hash_ind.strip()
                    )
                    if verified:
                        st.success("✅ Hash verified successfully — record is intact.")
                    else:
                        st.error("❌ Hash mismatch — possible tampering detected.")
                except Exception as e:
                    st.error(f"❌ {e}")

    # ── Update Status ──
    with bc_tab3:
        update_claim_id_ind = st.text_input(
            "Claim ID",
            placeholder="e.g. CLM-2026-001",
            key="independent_update_claim_id"
        )
        new_status_label_ind = st.selectbox(
            "New Status",
            ["Submitted", "Assessed", "Approved", "Rejected"],
            key="independent_status_select"
        )
        status_value_map = {"Submitted": 0, "Assessed": 1, "Approved": 2, "Rejected": 3}

        if st.button("✏️ Update Claim Status", key="independent_update_btn"):
            if not update_claim_id_ind.strip():
                st.warning("⚠️ Please enter a Claim ID.")
            else:
                try:
                    tx_hash, receipt = bc_client.update_claim_status(
                        claim_id=update_claim_id_ind.strip(),
                        new_status=status_value_map[new_status_label_ind]
                    )
                    st.success(f"✅ Status updated to **{new_status_label_ind}**.")
                    st.caption(f"TX Status: {receipt.get('status')}")
                    st.code(tx_hash)
                except Exception as e:
                    st.error(f"❌ {e}")


# =========================================================
# AUDIT LOG
# =========================================================
st.markdown("---")
st.markdown('<div class="section-header">🗂️ Audit Log</div>', unsafe_allow_html=True)
if st.checkbox("Show saved prediction records"):
    if os.path.exists(AUDIT_LOG_PATH):
        log_df = pd.read_csv(AUDIT_LOG_PATH)
        st.dataframe(log_df, use_container_width=True)
    else:
        st.info("ℹ️ No records saved yet.")
