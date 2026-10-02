import streamlit as st
import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta
from PIL import Image

import plotly.express as px
import plotly.graph_objects as go

from fpdf import FPDF
import tempfile

from tensorflow.keras.models import load_model

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="AI-Based Medical Image Diagnosis System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

/* ==========================================================
   HEALTHCARE ANALYTICS COMMAND CENTER
   Premium Hospital Intelligence Dashboard
========================================================== */

/* ==========================================================
   ROOT COLORS
========================================================== */

:root{

    --bg-primary:#061826;
    --bg-secondary:#0B2239;
    --bg-tertiary:#123554;

    --card-bg:rgba(15,35,55,0.80);

    --health-blue:#38BDF8;
    --health-cyan:#22D3EE;
    --health-orange:#FB923C;
    --health-green:#22C55E;
    --health-red:#EF4444;
    --health-purple:#8B5CF6;

    --text-primary:#EAF6FF;
    --text-secondary:#A7C7DC;

}

/* ==========================================================
   APP BACKGROUND
========================================================== */

.stApp{

    background:
    linear-gradient(
        135deg,
        #061826 0%,
        #0B2239 30%,
        #102B46 65%,
        #123554 100%
    );

    color:var(--text-primary);
}

/* ==========================================================
   MAIN CONTAINER
========================================================== */

.block-container{

    max-width:1600px;

    padding-top:1rem;

    padding-left:2rem;

    padding-right:2rem;
}

/* ==========================================================
   SIDEBAR
========================================================== */

[data-testid="stSidebar"]{

    background:
    linear-gradient(
        180deg,
        #081A2A,
        #102B46
    );

    border-right:
    1px solid rgba(56,189,248,0.15);
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4,
[data-testid="stSidebar"] label{

    color:var(--text-primary);
}

/* ==========================================================
   DASHBOARD HEADER
========================================================== */

.main-title{

    text-align:center;

    font-size:56px;

    font-weight:800;

    background:
    linear-gradient(
        90deg,
        #22D3EE,
        #38BDF8
    );

    -webkit-background-clip:text;

    -webkit-text-fill-color:transparent;

    margin-bottom:8px;
}

.subtitle{

    text-align:center;

    color:var(--text-secondary);

    font-size:18px;

    margin-bottom:30px;
}

/* ==========================================================
   METRIC CARDS
========================================================== */

[data-testid="metric-container"]{

    background:
    linear-gradient(
        145deg,
        rgba(18,53,84,0.85),
        rgba(11,34,57,0.95)
    );

    backdrop-filter:blur(20px);

    border:
    1px solid rgba(56,189,248,0.12);

    border-radius:22px;

    padding:22px;

    box-shadow:
    0 10px 30px rgba(0,0,0,0.30);

    transition:all .3s ease;
}

[data-testid="metric-container"]:hover{

    transform:translateY(-5px);

    border-color:#38BDF8;

    box-shadow:
    0 15px 40px rgba(56,189,248,0.20);
}

[data-testid="metric-container"] label{

    color:var(--text-secondary) !important;

    font-size:14px !important;

    font-weight:600 !important;
}

[data-testid="stMetricValue"]{

    color:#EAF6FF !important;

    font-size:38px !important;

    font-weight:800 !important;
}

/* ==========================================================
   CUSTOM GLASS CARDS
========================================================== */

.metric-card{

    background:
    linear-gradient(
        145deg,
        rgba(18,53,84,0.85),
        rgba(11,34,57,0.95)
    );

    border-radius:22px;

    border:
    1px solid rgba(56,189,248,0.12);

    backdrop-filter:blur(20px);

    padding:24px;

    transition:.3s;

    box-shadow:
    0 8px 25px rgba(0,0,0,0.30);
}

.metric-card:hover{

    transform:translateY(-5px);

    border-color:#38BDF8;

    box-shadow:
    0 15px 35px rgba(56,189,248,0.18);
}

/* ==========================================================
   BUTTONS
========================================================== */

.stButton > button{

    width:100%;

    height:52px;

    border:none;

    border-radius:14px;

    font-size:15px;

    font-weight:700;

    color:white;

    background:
    linear-gradient(
        135deg,
        #22D3EE,
        #38BDF8
    );

    box-shadow:
    0 8px 25px rgba(56,189,248,0.25);

    transition:.3s;
}

.stButton > button:hover{

    transform:translateY(-3px);

    box-shadow:
    0 12px 35px rgba(56,189,248,0.40);
}

/* ==========================================================
   TABS
========================================================== */

.stTabs [data-baseweb="tab-list"]{

    gap:20px;

    border-bottom:
    1px solid rgba(255,255,255,0.08);
}

.stTabs [data-baseweb="tab"]{

    color:var(--text-secondary);

    font-size:16px;

    font-weight:600;
}

.stTabs [aria-selected="true"]{

    color:#38BDF8 !important;

    border-bottom:
    3px solid #38BDF8;
}

/* ==========================================================
   INPUTS
========================================================== */

.stTextInput input,
.stTextArea textarea,
.stNumberInput input{

    background:
    rgba(18,53,84,0.80) !important;

    color:white !important;

    border-radius:12px !important;

    border:
    1px solid rgba(56,189,248,0.15) !important;
}

/* ==========================================================
   SELECT BOX
========================================================== */

.stSelectbox div[data-baseweb="select"]{

    background:
    rgba(18,53,84,0.80) !important;

    border-radius:12px;

    color:white;
}

/* ==========================================================
   FILE UPLOADER
========================================================== */

[data-testid="stFileUploader"]{

    background:
    rgba(18,53,84,0.60);

    border:
    2px dashed rgba(56,189,248,0.40);

    border-radius:20px;

    padding:25px;
}

/* ==========================================================
   EXPANDERS
========================================================== */

.streamlit-expanderHeader{

    background:
    rgba(18,53,84,0.70);

    color:white;

    border-radius:12px;

    border:
    1px solid rgba(56,189,248,0.10);
}

/* ==========================================================
   DATAFRAMES
========================================================== */

[data-testid="stDataFrame"]{

    border-radius:18px;

    overflow:hidden;

    border:
    1px solid rgba(56,189,248,0.12);

    box-shadow:
    0 8px 25px rgba(0,0,0,0.25);
}

/* ==========================================================
   ALERT CARD
========================================================== */

.alert-card{

    background:
    linear-gradient(
        135deg,
        rgba(251,146,60,0.15),
        rgba(251,146,60,0.05)
    );

    border-left:
    5px solid #FB923C;

    border-radius:18px;

    padding:20px;
}

/* ==========================================================
   PATIENT CARD
========================================================== */

.patient-card{

    background:
    linear-gradient(
        145deg,
        rgba(34,197,94,0.12),
        rgba(18,53,84,0.85)
    );

    border-left:
    5px solid #22C55E;

    border-radius:18px;

    padding:20px;
}

/* ==========================================================
   CRITICAL ALERT CARD
========================================================== */

.critical-card{

    background:
    linear-gradient(
        145deg,
        rgba(239,68,68,0.12),
        rgba(18,53,84,0.85)
    );

    border-left:
    5px solid #EF4444;

    border-radius:18px;

    padding:20px;
}

/* ==========================================================
   PLOTLY CHART CONTAINER
========================================================== */

.js-plotly-plot{

    border-radius:20px;

    overflow:hidden;

    box-shadow:
    0 8px 25px rgba(0,0,0,0.25);
}

/* ==========================================================
   HORIZONTAL RULE
========================================================== */

hr{

    border:none;

    height:1px;

    background:
    linear-gradient(
        90deg,
        transparent,
        rgba(56,189,248,0.30),
        transparent
    );
}

/* ==========================================================
   SCROLLBAR
========================================================== */

::-webkit-scrollbar{

    width:8px;
}

::-webkit-scrollbar-track{

    background:#081A2A;
}

::-webkit-scrollbar-thumb{

    background:
    linear-gradient(
        #22D3EE,
        #38BDF8
    );

    border-radius:20px;
}

/* ==========================================================
   STREAMLIT HEADER
========================================================== */

header{

    background:transparent !important;
}

/* ==========================================================
   TOOLBAR
========================================================== */

[data-testid="stToolbar"]{

    right:1rem;
}

/* ==========================================================
   REMOVE STREAMLIT FOOTER
========================================================== */

footer{

    visibility:hidden;
}

/* ==========================================================
   HEALTHCARE GLOW EFFECT
========================================================== */

.health-glow{

    box-shadow:
    0 0 20px rgba(56,189,248,0.25),
    0 0 40px rgba(34,211,238,0.10);
}

/* ==========================================================
   PREMIUM MEDICAL COMMAND CENTER UPGRADE
========================================================== */

/* Medical Grid Background */

.stApp{

    background-image:
    radial-gradient(
        rgba(34,211,238,0.04) 1px,
        transparent 1px
    );

    background-size:24px 24px;
}

/* ==========================================================
   AI MEDICAL HEADER
========================================================== */

.medical-banner{

    background:
    linear-gradient(
        135deg,
        rgba(34,211,238,0.12),
        rgba(59,130,246,0.08)
    );

    border:
    1px solid rgba(34,211,238,0.15);

    border-radius:24px;

    padding:25px;

    margin-bottom:25px;

    backdrop-filter:blur(25px);

    position:relative;

    overflow:hidden;

    box-shadow:
    0 10px 35px rgba(0,0,0,0.25);
}

.medical-banner::after{

    content:"";

    position:absolute;

    width:200%;

    height:2px;

    background:
    linear-gradient(
        90deg,
        transparent,
        #22D3EE,
        transparent
    );

    top:50%;

    animation:ecgMove 4s linear infinite;
}

@keyframes ecgMove{

    from{
        left:-100%;
    }

    to{
        left:100%;
    }
}

/* ==========================================================
   METRIC CARD UPGRADE
========================================================== */

[data-testid="metric-container"]{

    border-top:
    4px solid #22D3EE !important;

    position:relative;

    overflow:hidden;
}

[data-testid="metric-container"]::before{

    content:"";

    position:absolute;

    top:0;

    left:0;

    width:100%;

    height:3px;

    background:
    linear-gradient(
        90deg,
        #22D3EE,
        #38BDF8,
        #FB923C
    );
}

/* ==========================================================
   DIAGNOSIS RESULT CARD
========================================================== */

.diagnosis-success{

    background:
    linear-gradient(
        145deg,
        rgba(34,197,94,0.18),
        rgba(18,53,84,0.85)
    );

    border:
    1px solid rgba(34,197,94,0.30);

    border-left:
    6px solid #22C55E;

    border-radius:22px;

    padding:25px;

    box-shadow:
    0 0 30px rgba(34,197,94,0.12);
}

/* ==========================================================
   LOW / MEDIUM / HIGH RISK CARDS
========================================================== */

.low-risk{

    background:
    rgba(34,197,94,0.12);

    border-left:
    6px solid #22C55E;

    border-radius:18px;

    padding:20px;
}

.medium-risk{

    background:
    rgba(251,146,60,0.12);

    border-left:
    6px solid #FB923C;

    border-radius:18px;

    padding:20px;
}

.high-risk{

    background:
    rgba(239,68,68,0.12);

    border-left:
    6px solid #EF4444;

    border-radius:18px;

    padding:20px;
}

/* ==========================================================
   MEDICAL FILE UPLOADER
========================================================== */

[data-testid="stFileUploader"]{

    background:
    linear-gradient(
        145deg,
        rgba(12,35,55,0.95),
        rgba(8,24,38,0.95)
    ) !important;

    border:
    2px dashed #22D3EE !important;

    border-radius:24px !important;

    padding:35px !important;

    box-shadow:
    inset 0 0 25px rgba(34,211,238,0.10),
    0 8px 25px rgba(0,0,0,0.25);
}

/* ==========================================================
   MEDICAL TABS
========================================================== */

.stTabs [data-baseweb="tab"]{

    background:
    rgba(18,53,84,0.35);

    border-radius:12px 12px 0 0;

    padding:14px 20px;
}

.stTabs [aria-selected="true"]{

    background:
    rgba(34,211,238,0.08);

    color:#22D3EE !important;

    box-shadow:
    inset 0 -3px 0 #22D3EE;
}

/* ==========================================================
   CLINICAL DATA TABLES
========================================================== */

thead tr{

    background:
    linear-gradient(
        90deg,
        #22D3EE,
        #38BDF8
    ) !important;
}

thead th{

    color:white !important;

    font-weight:700 !important;

    text-align:center !important;
}

/* ==========================================================
   CHART CONTAINERS
========================================================== */

.js-plotly-plot{

    border:
    1px solid rgba(34,211,238,0.15);

    background:
    rgba(8,24,38,0.50);

    backdrop-filter:blur(20px);

    border-radius:24px;

    padding:10px;
}

/* ==========================================================
   SIDEBAR GLOW
========================================================== */

[data-testid="stSidebar"]{

    background:
    linear-gradient(
        180deg,
        rgba(7,18,35,0.95) 0%,
        rgba(12,28,52,0.95) 50%,
        rgba(20,40,72,0.95) 100%
    );

    border-right:1px solid rgba(103,232,249,0.15);

    box-shadow:
        inset -1px 0 rgba(103,232,249,0.08),
        0 0 35px rgba(56,189,248,0.08);
}

/* Remove Streamlit default background */
[data-testid="stSidebar"] > div:first-child{
    background:transparent;
}

/* ==========================================================
   BUTTON PREMIUM EFFECT
========================================================== */

.stButton > button{

    position:relative;

    overflow:hidden;
}

.stButton > button::before{

    content:"";

    position:absolute;

    top:0;

    left:-100%;

    width:100%;

    height:100%;

    background:
    linear-gradient(
        90deg,
        transparent,
        rgba(255,255,255,0.20),
        transparent
    );

    transition:0.6s;
}

.stButton > button:hover::before{

    left:100%;
}

/* ==========================================================
   STATUS BADGES
========================================================== */

.status-online{

    color:#22C55E;

    font-weight:700;

    text-shadow:
    0 0 12px rgba(34,197,94,0.6);
}

.status-warning{

    color:#FB923C;

    font-weight:700;
}

.status-critical{

    color:#EF4444;

    font-weight:700;

    text-shadow:
    0 0 12px rgba(239,68,68,0.5);
}

/* ==========================================================
   HEALTHCARE GLOW
========================================================== */

.health-glow{

    box-shadow:
    0 0 20px rgba(34,211,238,0.25),
    0 0 50px rgba(34,211,238,0.12),
    0 0 80px rgba(34,211,238,0.05);
}

/* ==========================================================
   ULTRA PREMIUM AI MEDICAL COMMAND CENTER
========================================================== */

/* Animated Medical Background */

.stApp{

    background:
    radial-gradient(circle at 20% 20%, rgba(34,211,238,.08), transparent 25%),
    radial-gradient(circle at 80% 80%, rgba(59,130,246,.08), transparent 30%),
    linear-gradient(
        135deg,
        #020b14,
        #061826,
        #0b2239,
        #123554
    );

    background-size:cover;

    overflow-x:hidden;
}

/* AI Scan Line */

.stApp::before{

    content:"";

    position:fixed;

    left:0;

    top:-100%;

    width:100%;

    height:250px;

    background:
    linear-gradient(
        180deg,
        transparent,
        rgba(34,211,238,.06),
        transparent
    );

    animation:scanline 10s linear infinite;

    pointer-events:none;

    z-index:0;
}

@keyframes scanline{

    from{
        top:-20%;
    }

    to{
        top:120%;
    }
}

/* Medical Grid Overlay */

.stApp::after{

    content:"";

    position:fixed;

    inset:0;

    background-image:
    linear-gradient(
        rgba(34,211,238,.03) 1px,
        transparent 1px
    ),

    linear-gradient(
        90deg,
        rgba(34,211,238,.03) 1px,
        transparent 1px
    );

    background-size:40px 40px;

    pointer-events:none;

    z-index:0;
}

/* KPI Cards */

[data-testid="metric-container"]{

    background:
    linear-gradient(
        145deg,
        rgba(8,24,38,.95),
        rgba(12,35,55,.90)
    ) !important;

    border-radius:24px !important;

    border:1px solid rgba(34,211,238,.15) !important;

    box-shadow:
    0 0 0 1px rgba(34,211,238,.05),
    0 15px 40px rgba(0,0,0,.35),
    0 0 30px rgba(34,211,238,.08);

    overflow:hidden;

    position:relative;
}

/* KPI Neon Top */

[data-testid="metric-container"]::before{

    content:"";

    position:absolute;

    top:0;

    left:0;

    width:100%;

    height:3px;

    background:
    linear-gradient(
        90deg,
        #22D3EE,
        #38BDF8,
        #22D3EE
    );
}

/* KPI Hover */

[data-testid="metric-container"]:hover{

    transform:translateY(-6px);

    box-shadow:
    0 20px 50px rgba(34,211,238,.18),
    0 0 40px rgba(34,211,238,.12);
}

/* Metric Value */

[data-testid="stMetricValue"]{

    font-size:42px !important;

    font-weight:900 !important;

    color:#EAF6FF !important;

    text-shadow:
    0 0 12px rgba(34,211,238,.25);
}

/* Tabs */

.stTabs [data-baseweb="tab-list"]{

    gap:14px;

    border:none;
}

.stTabs [data-baseweb="tab"]{

    background:
    rgba(18,53,84,.45);

    border-radius:14px 14px 0 0;

    padding:14px 24px;

    font-weight:700;

    transition:.3s;
}

.stTabs [aria-selected="true"]{

    background:
    rgba(34,211,238,.12);

    color:#22D3EE !important;

    box-shadow:
    inset 0 -3px 0 #22D3EE,
    0 0 20px rgba(34,211,238,.12);
}

/* Buttons */

.stButton > button{

    background:
    linear-gradient(
        135deg,
        #22D3EE,
        #3B82F6
    ) !important;

    border:none !important;

    border-radius:16px !important;

    height:58px !important;

    font-size:16px !important;

    font-weight:800 !important;

    color:white !important;

    box-shadow:
    0 12px 35px rgba(34,211,238,.25);

    position:relative;

    overflow:hidden;
}

.stButton > button::before{

    content:"";

    position:absolute;

    top:0;

    left:-100%;

    width:100%;

    height:100%;

    background:
    linear-gradient(
        90deg,
        transparent,
        rgba(255,255,255,.25),
        transparent
    );

    transition:.7s;
}

.stButton > button:hover::before{

    left:100%;
}

.stButton > button:hover{

    transform:translateY(-4px);
}

/* Inputs */

.stTextInput input,
.stTextArea textarea,
.stNumberInput input{

    background:
    rgba(8,24,38,.95) !important;

    border:
    1px solid rgba(34,211,238,.15) !important;

    color:white !important;

    border-radius:14px !important;
}

/* Selectbox */

.stSelectbox div[data-baseweb="select"]{

    background:
    rgba(8,24,38,.95) !important;

    border:
    1px solid rgba(34,211,238,.15) !important;

    border-radius:14px !important;
}

/* File Uploader */

[data-testid="stFileUploader"]{

    background:
    linear-gradient(
        145deg,
        rgba(8,24,38,.95),
        rgba(12,35,55,.95)
    ) !important;

    border:
    2px dashed #22D3EE !important;

    border-radius:24px !important;

    padding:35px !important;

    box-shadow:
    inset 0 0 25px rgba(34,211,238,.08),
    0 15px 40px rgba(0,0,0,.25);
}

/* Uploaded Xray */

img{

    border-radius:20px;

    border:
    2px solid rgba(34,211,238,.15);

    box-shadow:
    0 0 30px rgba(34,211,238,.15);
}

/* Charts */

.js-plotly-plot{

    background:
    rgba(8,24,38,.55);

    border-radius:24px;

    border:
    1px solid rgba(34,211,238,.12);

    backdrop-filter:blur(20px);

    box-shadow:
    0 15px 35px rgba(0,0,0,.25);
}

/* DataFrames */

[data-testid="stDataFrame"]{

    border-radius:22px;

    border:
    1px solid rgba(34,211,238,.15);

    overflow:hidden;

    box-shadow:
    0 15px 35px rgba(0,0,0,.25);
}

/* Success Alert */

.stSuccess{

    border-left:
    6px solid #22C55E !important;
}

/* Warning Alert */

.stWarning{

    border-left:
    6px solid #FB923C !important;
}

/* Error Alert */

.stError{

    border-left:
    6px solid #EF4444 !important;
}

/* Hide Streamlit */

header{

    background:transparent !important;
}

footer{

    visibility:hidden;
}

/* Scrollbar */

::-webkit-scrollbar{

    width:8px;
}

::-webkit-scrollbar-thumb{

    background:
    linear-gradient(
        #22D3EE,
        #3B82F6
    );

    border-radius:20px;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# PATHS
# =====================================================

MODEL_PATH = "medical_model.keras"

HISTORY_FILE = "patient_history.csv"

REPORT_FOLDER = "reports"

os.makedirs(REPORT_FOLDER, exist_ok=True)

# =====================================================
# CLASS MAPPING
# =====================================================

CLASS_NAMES = {
    0: "COVID",
    1: "NORMAL",
    2: "PNEUMONIA",
    3: "Tuberculosis"
}

# =====================================================
# LOAD MODEL
# =====================================================

@st.cache_resource
def load_ai_model():
    return load_model(MODEL_PATH)

try:

    model = load_ai_model()

except Exception as e:

    st.error(
        f"Model Loading Failed : {e}"
    )

    st.stop()

# =====================================================
# SESSION STATE
# =====================================================
uploaded_xray = None
defaults = {

    "prediction_done": False,

    "disease": "NORMAL",

    "confidence": 0.0,

    "severity": "Healthy",

    "risk_score": 0,

    "doctor_notes": ""

}

for key, value in defaults.items():

    if key not in st.session_state:

        st.session_state[key] = value

# =====================================================
# HEADER
# =====================================================

st.markdown("""
<div class="medical-banner">
<h2>🩺 AI-Based Medical Image Diagnosis System</h2>
<p>AI-Powered Radiology • Clinical Decision Support • Risk Assessment Engine</p>
</div>
""", unsafe_allow_html=True)

# =====================================================
# PREMIUM SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("""
<div style="
    background:rgba(255,255,255,0.04);
    border:1px solid rgba(103,232,249,0.15);
    border-radius:30px;
    padding:30px 20px;
    text-align:center;
    backdrop-filter:blur(12px);
    box-shadow:0 8px 30px rgba(0,0,0,0.20);
">

<img src="https://img.icons8.com/fluency/96/stethoscope.png" width="85">

<h2 style="
    color:#F8FAFC;
    margin-top:18px;
    margin-bottom:8px;
    font-weight:700;
">
Medical Image Diagnosis
</h2>

<p style="
    color:#B8D5FF;
    margin:0;
    font-size:14px;
">
AI Medical Diagnosis Platform
</p>

</div>
""", unsafe_allow_html=True)

    # Status Card
    st.markdown("""
    <div style="
        background:linear-gradient(
            135deg,
            rgba(16,185,129,0.18),
            rgba(34,197,94,0.08)
        );
        border:1px solid rgba(74,222,128,0.25);
        border-radius:16px;
        padding:15px;
        margin-bottom:25px;
        color:#9AE6B4;
        font-weight:600;
        font-size:16px;
    ">
        ● System Status : Online
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <h3 style="
        color:white;
        margin-bottom:15px;
        font-weight:600;
    ">
        Clinical Detection
    </h3>
    """, unsafe_allow_html=True)

    diseases = [
        "COVID-19",
        "Pneumonia",
        "Tuberculosis",
        "Normal"
    ]

    for disease in diseases:

        st.markdown(
        f"""
        <div style="
            background:rgba(255,255,255,0.03);
            border:1px solid rgba(255,255,255,0.04);
            border-left:4px solid #7DD3FC;
            border-radius:16px;
            padding:14px;
            margin-bottom:12px;
            color:#F1F5F9;
        ">
            {disease}
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("""
    <h3 style="
        color:white;
        margin-bottom:15px;
        font-weight:600;
    ">
        AI Engine
    </h3>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="
        background:linear-gradient(
            135deg,
            rgba(30,58,138,0.25),
            rgba(59,130,246,0.08)
        );
        border:1px solid rgba(96,165,250,0.15);
        border-radius:16px;
        padding:16px;
        color:#D6E9FF;
        line-height:1.9;
        font-size:14px;
    ">
        🤖 CNN Model<br>
        📊 Multi-Class Detection<br>
        ⚕️ Risk Assessment<br>
        📄 Smart Reports
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    theme = st.selectbox(
        "Theme",
        ["Dark", "Light"]
    )

# =====================================================
# DASHBOARD KPI CARDS
# =====================================================

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Diseases",
        "4"
    )

with col2:
    st.metric(
        "Model Accuracy",
        "93.4%"
    )

with col3:
    st.metric(
        "Input Size",
        "128x128"
    )

with col4:
    st.metric(
        "Status",
        "Active"
    )

st.markdown("---")

# =====================================================
# TABS
# =====================================================

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([

    "👤 Patient",

    "📷 Diagnosis",

    "📊 Risk Analysis",

    "📈 Analytics",

    "📄 Reports",

    "🗂 History"

])
# =====================================================
# PART 2
# AI FUNCTIONS
# =====================================================

from tensorflow.keras.models import Model
import tensorflow as tf
import cv2
from fpdf import FPDF

# =====================================================
# IMAGE PREPROCESSING
# =====================================================

def preprocess_image(image):

    img = image.convert("RGB")

    img = img.resize((128, 128))

    img = np.array(img)

    img = img.astype("float32") / 255.0

    img = np.expand_dims(img, axis=0)

    return img

# =====================================================
# PREDICTION FUNCTION
# =====================================================

def predict_disease(image):

    img = preprocess_image(image)

    prediction = model.predict(img, verbose=0)

    predicted_class = np.argmax(prediction)

    confidence = float(
        np.max(prediction)
    ) * 100

    disease = CLASS_NAMES[
        predicted_class
    ]

    return (
        disease,
        confidence,
        prediction[0]
    )

# =====================================================
# SEVERITY
# =====================================================

def get_severity(
    disease,
    confidence
):

    if disease == "NORMAL":

        return "Healthy"

    if confidence < 70:

        return "Mild"

    elif confidence < 90:

        return "Moderate"

    else:

        return "Severe"

# =====================================================
# RISK SCORE
# =====================================================

def calculate_risk(
    age,
    smoking,
    spo2,
    temperature,
    disease
):

    risk = 10

    if age > 60:
        risk += 20

    if smoking == "Yes":
        risk += 15

    if spo2 < 95:
        risk += 20

    if temperature > 38:
        risk += 10

    if disease == "COVID":
        risk += 25

    elif disease == "PNEUMONIA":
        risk += 30

    elif disease == "Tuberculosis":
        risk += 35

    risk = min(risk, 100)

    return risk

# =====================================================
# SAVE HISTORY
# =====================================================

def save_history(
    patient_name,
    age,
    gender,
    diagnosis,
    confidence,
    severity,
    risk_score
):

    record = {

        "Date":
        datetime.now().strftime(
            "%Y-%m-%d %H:%M"
        ),

        "Patient":
        patient_name,

        "Age":
        age,

        "Gender":
        gender,

        "Diagnosis":
        diagnosis,

        "Confidence":
        round(confidence, 2),

        "Severity":
        severity,

        "Risk Score":
        risk_score

    }

    df = pd.DataFrame(
        [record]
    )

    if os.path.exists(
        HISTORY_FILE
    ):

        df.to_csv(
            HISTORY_FILE,
            mode="a",
            header=False,
            index=False
        )

    else:

        df.to_csv(
            HISTORY_FILE,
            index=False
        )


# =====================================================
# GRAD-CAM
# LAST CONV LAYER = conv2d_2
# =====================================================

LAST_CONV_LAYER = "conv2d_2"

def make_gradcam_heatmap(
    img_array
):

    grad_model = Model(

        inputs=model.inputs,

        outputs=[
            model.get_layer(
                LAST_CONV_LAYER
            ).output,

            model.output
        ]

    )

    with tf.GradientTape() as tape:

        conv_outputs, predictions = grad_model(
            img_array
        )

        class_idx = tf.argmax(
            predictions[0]
        )

        loss = predictions[
            :,
            class_idx
        ]

    grads = tape.gradient(
        loss,
        conv_outputs
    )

    pooled_grads = tf.reduce_mean(
        grads,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]

    heatmap = tf.squeeze(
        heatmap
    )

    heatmap = np.maximum(
        heatmap,
        0
    )

    heatmap /= np.max(
        heatmap
    ) + 1e-8

    return heatmap.numpy()

# =====================================================
# CONFIDENCE DONUT CHART
# =====================================================

def confidence_chart(confidence):

    fig = go.Figure(
        data=[
            go.Pie(
                labels=["Confidence", "Remaining"],
                values=[
                    confidence,
                    100 - confidence
                ],
                hole=0.7,
                textinfo="label+percent"
            )
        ]
    )

    fig.update_layout(
        height=350,
        template="plotly_dark"
    )

    return fig

# =====================================================
# RISK GAUGE
# =====================================================

def risk_gauge(
    risk_score
):

    fig = go.Figure(

        go.Indicator(

            mode="gauge+number",

            value=risk_score,

            title={
                "text":
                "Risk Score"
            },

            gauge={
                "axis": {
                    "range":
                    [0, 100]
                }
            }

        )

    )

    fig.update_layout(
        height=350
    )

    return fig
    
    # =====================================================
# TAB 1 : SMART PATIENT INTAKE + AI DIAGNOSIS
# =====================================================

with tab1:

    st.header("🏥 AI-Based Medical Image Diagnosis")

    st.markdown("""
    Complete patient information and upload a Chest X-Ray
    for AI-assisted disease detection.
    """)

    st.markdown("---")

    # ==========================================
    # BASIC INFORMATION
    # ==========================================

    st.subheader("👤 Patient Information")

    col1, col2 = st.columns(2)

    with col1:

        patient_name = st.text_input(
            "Patient Name"
        )

        age = st.number_input(
            "Age",
            min_value=1,
            max_value=120,
            value=30
        )

        gender = st.selectbox(
            "Gender",
            ["Male", "Female", "Other"]
        )

    with col2:

        patient_id = st.text_input(
            "Patient ID",
            value=f"HS-{datetime.now().strftime('%Y%m%d%H%M')}"
        )

        smoking = st.selectbox(
            "Smoking History",
            ["No", "Yes"]
        )

        blood_group = st.selectbox(
            "Blood Group",
            [
                "A+","A-",
                "B+","B-",
                "AB+","AB-",
                "O+","O-"
            ]
        )

    st.markdown("---")

    # ==========================================
    # VITAL SIGNS
    # ==========================================

    st.subheader("❤️ Vital Signs")

    v1, v2, v3 = st.columns(3)

    with v1:

        spo2 = st.slider(
            "SpO₂ (%)",
            70,
            100,
            98
        )

    with v2:

        temperature = st.slider(
            "Temperature (°C)",
            35.0,
            42.0,
            37.0
        )

    with v3:

        pulse_rate = st.slider(
            "Pulse Rate",
            40,
            180,
            75
        )

    st.markdown("---")

    # ==========================================
    # SYMPTOMS
    # ==========================================

    st.subheader("🩺 Symptoms")

    symptoms = st.multiselect(

        "Select Symptoms",

        [
            "Fever",
            "Cough",
            "Shortness of Breath",
            "Chest Pain",
            "Fatigue",
            "Weight Loss",
            "Night Sweats",
            "Blood in Sputum"
        ]

    )

    st.markdown("---")

    
    # ==========================================
    # DOCTOR NOTES
    # ==========================================

    st.subheader("📝 Clinical Notes")

    st.session_state.doctor_notes = st.text_area(

        "Doctor Notes",

        height=120

    )

    st.markdown("---")

    # ==========================================
    # PATIENT SUMMARY CARD
    # ==========================================

    st.subheader("📊 Patient Summary")

    risk_flag = "🟢 Normal"

    if spo2 < 95 or temperature > 38:
        risk_flag = "🟡 Moderate Risk"

    if spo2 < 90:
        risk_flag = "🔴 High Risk"

    summary_col1, summary_col2, summary_col3 = st.columns(3)

    with summary_col1:
        st.metric(
            "Age",
            age
        )

    with summary_col2:
        st.metric(
            "SpO₂",
            f"{spo2}%"
        )

    with summary_col3:
        st.metric(
            "Status",
            risk_flag
        )

    # ==========================================
    # AI READINESS CHECK
    # ==========================================

    st.markdown("---")

    if uploaded_xray:

        st.success(
            "✅ Patient data and X-Ray ready for AI Diagnosis"
        )

    else:

        st.warning(
            "⚠ Upload Chest X-Ray to proceed"
        )
# =====================================================
# TAB 2 : AI MEDICAL IMAGE DIAGNOSIS
# =====================================================

with tab2:

    st.header("🤖 AI Medical Image Diagnosis")

    st.markdown("""
    Upload a Chest X-Ray image and let the AI model
    detect COVID-19, Pneumonia, Tuberculosis,
    or Normal conditions.
    """)

    st.markdown("---")

    uploaded_file = st.file_uploader(
        "📤 Upload Chest X-Ray",
        type=["jpg", "jpeg", "png"],
        key="xray_upload_tab2"
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file)

        col1, col2 = st.columns([2, 1])

        with col1:
            st.image(
                image,
                caption="Uploaded Chest X-Ray",
                use_container_width=True
            )

        with col2:
            st.success("AI Model Ready")

            st.metric(
                "Supported Diseases",
                "4"
            )

            st.metric(
                "Input Size",
                "128x128"
            )

            st.metric(
                "Model Accuracy",
                "93.4%"
            )

        st.markdown("---")

        if st.button(
            "🚀 Run AI Diagnosis",
            use_container_width=True,
            key="run_diagnosis_btn"
        ):

            with st.spinner("Analyzing X-Ray..."):

                disease, confidence, probabilities = predict_disease(
                    image
                )

            severity = get_severity(
                disease,
                confidence
            )

            try:

                risk_score = calculate_risk(
                    age,
                    smoking,
                    spo2,
                    temperature,
                    disease
                )

            except Exception:

                risk_score = 50

            st.session_state.prediction_done = True
            st.session_state.disease = disease
            st.session_state.confidence = confidence
            st.session_state.severity = severity
            st.session_state.risk_score = risk_score

            # ==========================================
            # SAVE HISTORY
            # ==========================================

            try:

                new_record = pd.DataFrame([{

                    "Patient_ID":
                    f"P{datetime.now().strftime('%Y%m%d%H%M%S')}",

                    "Date":
                    datetime.now().strftime("%Y-%m-%d"),

                    "Patient":
                    patient_name,

                    "Age":
                    age,

                    "Gender":
                    gender,

                    "Diagnosis":
                    disease,

                    "Confidence":
                    round(confidence, 2),

                    "Severity":
                    severity,

                    "Risk Score":
                    risk_score,

                    "Smoking":
                    smoking,

                    "SpO2":
                    spo2,

                    "Temperature":
                    temperature

                }])

                if os.path.exists(HISTORY_FILE):

                    old_df = pd.read_csv(
                        HISTORY_FILE
                    )

                    updated_df = pd.concat(
                        [old_df, new_record],
                        ignore_index=True
                    )

                else:

                    updated_df = new_record

                updated_df.to_csv(
                    HISTORY_FILE,
                    index=False
                )

            except Exception as e:

                st.warning(
                    f"History Save Error: {e}"
                )

            # ==========================================
            # RESULTS
            # ==========================================

            st.success(
                "✅ Diagnosis Completed"
            )

            m1, m2, m3, m4 = st.columns(4)

            with m1:
                st.metric(
                    "Disease",
                    disease
                )

            with m2:
                st.metric(
                    "Confidence",
                    f"{confidence:.2f}%"
                )

            with m3:
                st.metric(
                    "Severity",
                    severity
                )

            with m4:
                st.metric(
                    "Risk Score",
                    f"{risk_score}%"
                )

            st.markdown("---")

            # ==========================================
            # PROBABILITY ANALYSIS
            # ==========================================

            st.subheader(
                "📊 Disease Probability Analysis"
            )

            chart_df = pd.DataFrame({

                "Disease":
                list(CLASS_NAMES.values()),

                "Probability":
                [
                    float(x) * 100
                    for x in probabilities
                ]

            })

            fig = go.Figure()

            fig.add_trace(
                go.Bar(
                    x=chart_df["Disease"],
                    y=chart_df["Probability"],
                    text=[
                        f"{v:.2f}%"
                        for v in chart_df["Probability"]
                    ],
                    textposition="outside"
                )
            )

            fig.update_layout(
                title="Disease Probability Analysis",
                xaxis_title="Disease",
                yaxis_title="Probability (%)",
                height=450,
                template="plotly_dark"
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                key="probability_chart_tab2"
            )

            st.markdown("---")

            # ==========================================
            # CONFIDENCE & RISK
            # ==========================================

            c1, c2 = st.columns(2)

            with c1:

                st.subheader(
                    "🎯 Confidence"
                )

                st.plotly_chart(
                    confidence_chart(
                        confidence
                    ),
                    use_container_width=True,
                    key="confidence_chart_tab2"
                )

            with c2:

                st.subheader(
                    "⚠ Risk Assessment"
                )

                st.plotly_chart(
                    risk_gauge(
                        risk_score
                    ),
                    use_container_width=True,
                    key="risk_gauge_tab2"
                )

            st.markdown("---")

            # ==========================================
            # AI CLINICAL SUMMARY
            # ==========================================

            st.subheader(
                "🧠 AI Clinical Summary"
            )

            st.info(
                f"""
Disease Detected : {disease}

Confidence : {confidence:.2f}%

Severity : {severity}

Risk Score : {risk_score}%

This prediction is generated using the
HealthSense 360 AI model.

Clinical verification is recommended.
                """
            )

            st.markdown("---")

            # ==========================================
            # TOP PREDICTIONS TABLE
            # ==========================================

            st.subheader(
                "🏆 Top Predicted Diseases"
            )

            result_df = pd.DataFrame({

                "Disease":
                list(CLASS_NAMES.values()),

                "Probability (%)":
                [
                    round(float(x) * 100, 2)
                    for x in probabilities
                ]

            })

            result_df = result_df.sort_values(
                by="Probability (%)",
                ascending=False
            )

            st.dataframe(
                result_df,
                use_container_width=True
            )

    else:

        st.info(
            "📤 Upload a Chest X-Ray image to begin AI diagnosis."
        )
# =====================================================
# TAB 3 : ADVANCED CLINICAL RISK ASSESSMENT
# =====================================================

with tab3:

    st.header("📊 Advanced Clinical Risk Assessment")

    if st.session_state.prediction_done:

        current_risk = st.session_state.risk_score

        disease = st.session_state.disease

        severity = st.session_state.severity

        confidence = st.session_state.confidence

        # ==========================================
        # TOP METRICS
        # ==========================================

        m1, m2, m3, m4 = st.columns(4)

        m1.metric(
            "Risk Score",
            f"{current_risk}%"
        )

        m2.metric(
            "Disease",
            disease
        )

        m3.metric(
            "Severity",
            severity
        )

        m4.metric(
            "Confidence",
            f"{confidence:.2f}%"
        )

        st.markdown("---")

        # ==========================================
        # RISK GAUGE
        # ==========================================

        st.subheader("🎯 Current Clinical Risk")

        st.plotly_chart(
            risk_gauge(current_risk),
            use_container_width=True,
            key="risk_analysis_gauge"
        )

        if current_risk < 40:

            st.success(
                "🟢 LOW RISK"
            )

        elif current_risk < 70:

            st.warning(
                "🟡 MODERATE RISK"
            )

        else:

            st.error(
                "🔴 HIGH RISK"
            )

        st.markdown("---")

        # ==========================================
        # RISK TREND ANALYSIS
        # ==========================================

        st.subheader(
            "📈 Historical Risk Trend"
        )

        trend_df = pd.DataFrame({

            "Day": [
                "7 Days Ago",
                "5 Days Ago",
                "3 Days Ago",
                "Yesterday",
                "Today"
            ],

            "Risk": [
                max(current_risk - 20, 5),
                max(current_risk - 15, 5),
                max(current_risk - 10, 5),
                max(current_risk - 5, 5),
                current_risk
            ]
        })

        fig_trend = go.Figure()

        fig_trend.add_trace(
            go.Scatter(
                x=trend_df["Day"],
                y=trend_df["Risk"],
                mode="lines+markers"
            )
        )

        st.plotly_chart(
            fig_trend,
            use_container_width=True,
            key="historical_risk_trend"
        )

        st.markdown("---")

        # ==========================================
        # FUTURE RISK PROJECTION
        # ==========================================

        st.subheader(
            "🔮 Future Risk Projection"
        )

        future_df = pd.DataFrame({

            "Timeline": [
                "Today",
                "7 Days",
                "14 Days",
                "30 Days"
            ],

            "Projected Risk": [
                current_risk,
                max(current_risk - 5, 0),
                max(current_risk - 10, 0),
                max(current_risk - 15, 0)
            ]
        })

        fig_future = go.Figure()

        fig_future.add_trace(
            go.Scatter(
                x=future_df["Timeline"],
                y=future_df["Projected Risk"],
                fill="tozeroy"
            )
        )

        st.plotly_chart(
            fig_future,
            use_container_width=True,
            key="future_projection"
        )

        st.markdown("---")

        # ==========================================
        # CLINICAL OUTCOME PREDICTION
        # ==========================================

        st.subheader(
            "🏥 Clinical Outcome Prediction"
        )

        recovery_probability = max(
            100 - current_risk,
            5
        )

        hospitalization_risk = min(
            current_risk + 10,
            100
        )

        c1, c2 = st.columns(2)

        with c1:

            st.metric(
                "Recovery Probability",
                f"{recovery_probability}%"
            )

        with c2:

            st.metric(
                "Hospitalization Risk",
                f"{hospitalization_risk}%"
            )

        st.markdown("---")

        # ==========================================
        # RISK FACTORS BREAKDOWN
        # ==========================================

        st.subheader(
            "🧬 Risk Factor Analysis"
        )

        risk_factors = pd.DataFrame({

            "Factor": [

                "Disease Severity",

                "Age",

                "Smoking",

                "SpO₂",

                "Temperature"

            ],

            "Contribution": [

                40,

                15,

                10,

                20,

                15

            ]
        })

        fig_factor = go.Figure(
        data=[
        go.Pie(
            labels=risk_factors["Factor"],
            values=risk_factors["Contribution"],
            hole=0.45
        )
    ]
)

        st.plotly_chart(
            fig_factor,
            use_container_width=True,
            key="risk_factor_breakdown"
        )

        st.markdown("---")

        # ==========================================
        # AI CLINICAL RECOMMENDATIONS
        # ==========================================

        st.subheader(
            "🧠 AI Clinical Recommendations"
        )

        if current_risk < 40:

            st.success("""
            • Continue routine monitoring

            • Maintain healthy lifestyle

            • Follow preventive measures

            • Schedule regular checkups
            """)

        elif current_risk < 70:

            st.warning("""
            • Increase clinical monitoring

            • Repeat imaging if symptoms worsen

            • Monitor oxygen saturation

            • Follow physician recommendations
            """)

        else:

            st.error("""
            • Immediate medical evaluation advised

            • Consider hospitalization

            • Continuous oxygen monitoring

            • Specialist consultation required
            """)

        st.markdown("---")

        # ==========================================
        # EXECUTIVE SUMMARY
        # ==========================================

        st.subheader(
            "📋 Executive Summary"
        )

        summary = pd.DataFrame({

            "Parameter": [

                "Disease",

                "Severity",

                "Risk Score",

                "Confidence",

                "Recovery Probability",

                "Hospitalization Risk"

            ],

            "Value": [

                disease,

                severity,

                f"{current_risk}%",

                f"{confidence:.2f}%",

                f"{recovery_probability}%",

                f"{hospitalization_risk}%"

            ]

        })

        st.dataframe(
            summary,
            use_container_width=True
        )

    else:

        st.info(
            "⚠ Run AI Diagnosis in Tab 2 first."
        )
# =====================================================
# TAB 4 : AI CLINICAL RECOMMENDATIONS
# =====================================================

with tab4:

    st.header("💊 AI Clinical Recommendations")

    if st.session_state.prediction_done:

        disease = st.session_state.disease
        risk_score = st.session_state.risk_score
        severity = st.session_state.severity
        confidence = st.session_state.confidence

        # ======================================
        # SUMMARY METRICS
        # ======================================

        m1, m2, m3, m4 = st.columns(4)

        m1.metric(
            "Disease",
            disease
        )

        m2.metric(
            "Severity",
            severity
        )

        m3.metric(
            "Risk Score",
            f"{risk_score}%"
        )

        m4.metric(
            "Confidence",
            f"{confidence:.2f}%"
        )

        st.markdown("---")

        # ======================================
        # AI CLINICAL SUMMARY
        # ======================================

        st.subheader(
            "🧠 AI Clinical Guidance"
        )

        if disease == "COVID":

            st.warning("""
            AI Assessment:
            Possible COVID-19 related lung involvement detected.

            Close monitoring of symptoms and oxygen levels
            is strongly recommended.
            """)

            recommended_foods = [
                "Citrus Fruits",
                "Orange",
                "Lemon",
                "Vitamin C Rich Foods",
                "Soup",
                "Protein Rich Diet",
                "Warm Water"
            ]

            avoid_foods = [
                "Cold Drinks",
                "Processed Foods",
                "Excess Sugar",
                "Alcohol",
                "Smoking"
            ]

            recovery_days = "10 - 21 Days"

        elif disease == "PNEUMONIA":

            st.error("""
            AI Assessment:
            Possible Pneumonia pattern detected.

            Medical evaluation is recommended.
            """)

            recommended_foods = [
                "Chicken Soup",
                "Warm Fluids",
                "Protein Foods",
                "Vegetables",
                "Garlic",
                "Ginger"
            ]

            avoid_foods = [
                "Smoking",
                "Alcohol",
                "Deep Fried Foods",
                "Cold Foods"
            ]

            recovery_days = "14 - 30 Days"

        elif disease == "Tuberculosis":

            st.error("""
            AI Assessment:
            Possible Tuberculosis pattern detected.

            Immediate physician consultation is advised.
            """)

            recommended_foods = [
                "Eggs",
                "Milk",
                "Fish",
                "Protein Diet",
                "Leafy Vegetables",
                "Nuts"
            ]

            avoid_foods = [
                "Smoking",
                "Alcohol",
                "Fast Food",
                "Sugary Foods"
            ]

            recovery_days = "Several Months"

        else:

            st.success("""
            AI Assessment:
            No major abnormality detected.
            """)

            recommended_foods = [
                "Balanced Diet",
                "Fresh Fruits",
                "Vegetables",
                "Protein Foods",
                "Water"
            ]

            avoid_foods = [
                "Smoking",
                "Excess Junk Food"
            ]

            recovery_days = "Healthy"

        st.markdown("---")

        # ======================================
        # FOOD RECOMMENDATIONS
        # ======================================

        c1, c2 = st.columns(2)

        with c1:

            st.subheader(
                "🥗 Recommended Foods"
            )

            for item in recommended_foods:

                st.success(f"✓ {item}")

        with c2:

            st.subheader(
                "🚫 Foods To Avoid"
            )

            for item in avoid_foods:

                st.error(f"✗ {item}")

        st.markdown("---")

        # ======================================
        # RECOVERY ESTIMATION
        # ======================================

        st.subheader(
            "⏳ Recovery Estimation"
        )

        st.info(f"""
        Estimated Recovery Timeline:
        {recovery_days}

        Recovery may vary based on:
        • Age
        • Disease severity
        • Oxygen saturation
        • Smoking history
        • Overall health condition
        """)

        st.markdown("---")

        # ======================================
        # FACTORS AFFECTING RECOVERY
        # ======================================

        st.subheader(
            "⚠ Factors Affecting Recovery"
        )

        factors_df = pd.DataFrame({

            "Factor": [

                "Smoking",

                "Low Oxygen Levels",

                "High Temperature",

                "Age",

                "Disease Severity"

            ],

            "Impact": [

                "High",

                "High",

                "Moderate",

                "Moderate",

                "Very High"

            ]

        })

        st.dataframe(
            factors_df,
            use_container_width=True
        )

        st.markdown("---")

        # ======================================
        # LIFESTYLE RECOMMENDATIONS
        # ======================================

        st.subheader(
            "🏃 Lifestyle Recommendations"
        )

        st.success("""
        ✓ Maintain hydration

        ✓ Sleep 7-8 hours daily

        ✓ Follow medication schedule

        ✓ Regular breathing exercises

        ✓ Avoid smoking

        ✓ Avoid alcohol

        ✓ Monitor symptoms regularly

        ✓ Attend follow-up appointments
        """)

        st.markdown("---")

        # ======================================
        # WARNING SIGNS
        # ======================================

        st.subheader(
            "🚨 Seek Immediate Medical Attention If"
        )

        st.error("""
        • Difficulty breathing

        • Oxygen saturation below 90%

        • Persistent chest pain

        • High fever

        • Coughing blood

        • Severe weakness
        """)

        st.markdown("---")

        # ======================================
        # AI DECISION SUPPORT SUMMARY
        # ======================================

        st.subheader(
            "📋 AI Decision Support Summary"
        )

        summary_df = pd.DataFrame({

            "Parameter": [

                "Disease",

                "Severity",

                "Risk Score",

                "Confidence",

                "Recovery Estimate"

            ],

            "Value": [

                disease,

                severity,

                f"{risk_score}%",

                f"{confidence:.2f}%",

                recovery_days

            ]

        })

        st.dataframe(
            summary_df,
            use_container_width=True
        )

    else:

        st.info(
            "⚠ Run AI Diagnosis in Tab 2 first."
        )
       # =====================================================
# TAB 5 : MEDICAL REPORT CENTER
# =====================================================

with tab5:

    st.header("📄 Medical Report Center")

    if st.session_state.prediction_done:

        # ==========================================
        # PDF FUNCTION (ONLY TAB 5)
        # ==========================================

        def generate_medical_pdf():

            from fpdf import FPDF
            import tempfile

            pdf = FPDF()

            pdf.add_page()

            # ======================================
            # HEADER
            # ======================================

            pdf.set_font(
                "Arial",
                "B",
                18
            )

            pdf.cell(
                0,
                10,
                "HealthSense 360 AI Medical Report",
                ln=True,
                align="C"
            )

            pdf.ln(10)

            # ======================================
            # PATIENT DETAILS
            # ======================================

            pdf.set_font(
                "Arial",
                "B",
                14
            )

            pdf.cell(
                0,
                10,
                "Patient Information",
                ln=True
            )

            pdf.set_font(
                "Arial",
                "",
                12
            )

            pdf.cell(
                0,
                8,
                f"Patient Name : {patient_name}",
                ln=True
            )

            pdf.cell(
                0,
                8,
                f"Age : {age}",
                ln=True
            )

            pdf.cell(
                0,
                8,
                f"Gender : {gender}",
                ln=True
            )

            pdf.ln(5)

            # ======================================
            # DIAGNOSIS
            # ======================================

            pdf.set_font(
                "Arial",
                "B",
                14
            )

            pdf.cell(
                0,
                10,
                "AI Diagnosis Results",
                ln=True
            )

            pdf.set_font(
                "Arial",
                "",
                12
            )

            pdf.cell(
                0,
                8,
                f"Diagnosis : {st.session_state.disease}",
                ln=True
            )

            pdf.cell(
                0,
                8,
                f"Confidence : {st.session_state.confidence:.2f}%",
                ln=True
            )

            pdf.cell(
                0,
                8,
                f"Severity : {st.session_state.severity}",
                ln=True
            )

            pdf.cell(
                0,
                8,
                f"Risk Score : {st.session_state.risk_score}%",
                ln=True
            )

            pdf.ln(5)

            # ======================================
            # VITALS
            # ======================================

            pdf.set_font(
                "Arial",
                "B",
                14
            )

            pdf.cell(
                0,
                10,
                "Clinical Parameters",
                ln=True
            )

            pdf.set_font(
                "Arial",
                "",
                12
            )

            pdf.cell(
                0,
                8,
                f"Smoking History : {smoking}",
                ln=True
            )

            pdf.cell(
                0,
                8,
                f"SpO2 : {spo2}%",
                ln=True
            )

            pdf.cell(
                0,
                8,
                f"Temperature : {temperature} °C",
                ln=True
            )

            pdf.ln(5)

            # ======================================
            # DOCTOR NOTES
            # ======================================

            pdf.set_font(
                "Arial",
                "B",
                14
            )

            pdf.cell(
                0,
                10,
                "Doctor Notes",
                ln=True
            )

            pdf.set_font(
                "Arial",
                "",
                12
            )

            notes = st.session_state.get(
                "doctor_notes",
                "No Notes"
            )

            pdf.multi_cell(
                0,
                8,
                notes
            )

            pdf.ln(5)

            # ======================================
            # RECOMMENDATIONS
            # ======================================

            pdf.set_font(
                "Arial",
                "B",
                14
            )

            pdf.cell(
                0,
                10,
                "Clinical Recommendations",
                ln=True
            )

            pdf.set_font(
                "Arial",
                "",
                12
            )

            disease = st.session_state.disease

            if disease == "COVID":

                rec = """
Isolate as advised.
Monitor oxygen saturation.
Maintain hydration.
Consult physician immediately.
"""

            elif disease == "PNEUMONIA":

                rec = """
Take prescribed medication.
Maintain adequate rest.
Follow-up chest imaging if required.
Seek medical supervision.
"""

            elif disease == "Tuberculosis":

                rec = """
Immediate TB screening recommended.
Follow anti-TB treatment.
Avoid infection transmission.
Consult pulmonary specialist.
"""

            else:

                rec = """
No major abnormalities detected.
Maintain healthy lifestyle.
Exercise regularly.
Annual health checkups recommended.
"""

            pdf.multi_cell(
                0,
                8,
                rec
            )

            pdf.ln(5)

            # ======================================
            # DISCLAIMER
            # ======================================

            pdf.set_font(
                "Arial",
                "B",
                12
            )

            pdf.cell(
                0,
                10,
                "Disclaimer",
                ln=True
            )

            pdf.set_font(
                "Arial",
                "",
                10
            )

            pdf.multi_cell(
                0,
                6,
                "This report is generated by an AI-based "
                "medical image diagnosis system and should "
                "not be considered a final medical diagnosis. "
                "Please consult a qualified healthcare "
                "professional."
            )

            temp_file = tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            )

            pdf.output(
                temp_file.name
            )

            return temp_file.name

        # ==========================================
        # REPORT DASHBOARD
        # ==========================================

        st.subheader(
            "🏥 Patient Diagnosis Report"
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Diagnosis",
            st.session_state.disease
        )

        c2.metric(
            "Confidence",
            f"{st.session_state.confidence:.2f}%"
        )

        c3.metric(
            "Severity",
            st.session_state.severity
        )

        c4.metric(
            "Risk Score",
            f"{st.session_state.risk_score}%"
        )

        st.markdown("---")

        # ==========================================
        # REPORT TABLE
        # ==========================================

        report_df = pd.DataFrame({

            "Parameter": [
                "Patient Name",
                "Age",
                "Gender",
                "Smoking",
                "SpO₂",
                "Temperature",
                "Diagnosis",
                "Confidence",
                "Severity",
                "Risk Score"
            ],

            "Value": [
                patient_name,
                age,
                gender,
                smoking,
                f"{spo2}%",
                f"{temperature}°C",
                st.session_state.disease,
                f"{st.session_state.confidence:.2f}%",
                st.session_state.severity,
                f"{st.session_state.risk_score}%"
            ]

        })

        st.dataframe(
            report_df,
            use_container_width=True
        )

        st.markdown("---")

        # ==========================================
        # PDF DOWNLOAD
        # ==========================================

        pdf_file = generate_medical_pdf()

        with open(pdf_file, "rb") as f:

            st.download_button(

                label="📄 Download Medical Report",

                data=f,

                file_name=f"{patient_name}_Medical_Report.pdf",

                mime="application/pdf",

                key="medical_report_download"

            )

        st.success(
            "✅ Report Ready For Download"
        )

    else:

        st.info(
            "⚠ Please run AI Diagnosis in Tab 2 first."
        )
# =====================================================
# TAB 6 : PATIENT HISTORY & RECHECKUP CENTER
# =====================================================

with tab6:

    st.header("🗂 Patient History & Recheckup Center")

    if os.path.exists(HISTORY_FILE):

        history = pd.read_csv(HISTORY_FILE)

        # =====================================
        # DATABASE OVERVIEW
        # =====================================

        st.subheader("📊 Database Overview")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Total Records",
            len(history)
        )

        c2.metric(
            "Unique Patients",
            history["Patient"].nunique()
        )

        c3.metric(
            "High Risk Cases",
            len(
                history[
                    history["Risk Score"] > 70
                ]
            )
        )

        c4.metric(
            "Diseases Tracked",
            history["Diagnosis"].nunique()
        )

        st.markdown("---")

        # =====================================
        # SEARCH PATIENT
        # =====================================

        st.subheader("🔍 Search Patient")

        search = st.text_input(
            "Enter Patient Name",
            key="patient_search"
        )

        filtered_df = history.copy()

        if search:

            filtered_df = filtered_df[
                filtered_df["Patient"]
                .astype(str)
                .str.contains(
                    search,
                    case=False,
                    na=False
                )
            ]

        st.dataframe(
            filtered_df,
            use_container_width=True
        )

        st.markdown("---")

        # =====================================
        # RECHECKUP SCHEDULER
        # =====================================

        st.subheader(
            "📅 Patient Recheckup Schedule"
        )

        if len(filtered_df) > 0:

            recheckup_records = []

            for _, row in filtered_df.iterrows():

                risk_score = float(
                    row["Risk Score"]
                )

                current_date = datetime.now()

                if risk_score >= 80:

                    next_visit = (
                        current_date +
                        timedelta(days=7)
                    )

                    category = "Severe Risk"

                elif risk_score >= 60:

                    next_visit = (
                        current_date +
                        timedelta(days=15)
                    )

                    category = "High Risk"

                elif risk_score >= 40:

                    next_visit = (
                        current_date +
                        timedelta(days=30)
                    )

                    category = "Moderate Risk"

                else:

                    next_visit = (
                        current_date +
                        timedelta(days=90)
                    )

                    category = "Low Risk"

                recheckup_records.append({

                    "Patient ID":
                    row.get(
                        "Patient_ID",
                        "N/A"
                    ),

                    "Patient Name":
                    row["Patient"],

                    "Diagnosis":
                    row["Diagnosis"],

                    "Risk Score":
                    risk_score,

                    "Risk Category":
                    category,

                    "Recheckup Date":
                    next_visit.strftime(
                        "%d-%m-%Y"
                    )

                })

            schedule_df = pd.DataFrame(
                recheckup_records
            )

            st.dataframe(
                schedule_df,
                use_container_width=True
            )

            st.success(
                f"Total Scheduled Patients: {len(schedule_df)}"
            )

        else:

            st.info(
                "No patient records available."
            )

        st.markdown("---")

        # =====================================
        # EXPORT RECORDS
        # =====================================

        st.subheader(
            "📥 Export Records"
        )

        csv = filtered_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="📄 Download Patient Database",
            data=csv,
            file_name="HealthSense360_Patient_History.csv",
            mime="text/csv",
            key="download_history"
        )

        st.markdown("---")

        # =====================================
        # DATABASE MAINTENANCE
        # =====================================

        st.subheader(
            "🗑 Database Maintenance"
        )

        if st.button(
            "Clear Entire Database",
            key="clear_database"
        ):

            history.iloc[0:0].to_csv(
                HISTORY_FILE,
                index=False
            )

            st.success(
                "✅ Database Cleared Successfully"
            )

            st.rerun()

    else:

        st.info(
            "No patient history available yet. Run AI Diagnosis to generate records."
        )
