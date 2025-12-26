import os
import io
import base64
from pathlib import Path
import requests
import streamlit as st
import pydeck as pdk
from PIL import Image

# ---------------------------
# CONFIG
# ---------------------------
st.set_page_config(page_title="Oil Spill Detection", page_icon="🛰️", layout="wide")

BASE_DIR = Path(__file__).parent.resolve()
FASTAPI_URL = "http://127.0.0.1:8001"
BACKGROUND_IMAGE_PATH = BASE_DIR / "background.png"
INTRO_VIDEO_PATH = BASE_DIR / "earth_zoom.mp4"

DEMO_COORDS = [
    {"name": "Detection #1", "lat": 26.315, "lon": 50.103, "conf": 0.91},
    {"name": "Detection #2", "lat": 26.420, "lon": 49.978, "conf": 0.78},
    {"name": "Detection #3", "lat": 26.230, "lon": 50.205, "conf": 0.62},
]

# ---------------------------
# UI HELPERS
# ---------------------------
def file_to_data_uri(path: Path, mime: str) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def set_background_image(path: Path):
    # نفس فكرتك، بس نتحقق من وجود الملف عشان ما يطيح التطبيق
    if not path.exists():
        return
    uri = file_to_data_uri(path, "image/png")
    st.markdown(
        f"""
        <style>
        [data-testid="stAppViewContainer"] {{
            background: url("{uri}") no-repeat center center fixed !important;
            background-size: cover !important;
            background-color: transparent !important;
        }}
        .stApp, .main, .block-container {{
            background-color: rgba(0,0,0,0) !important;
        }}
        header[data-testid="stHeader"] {{
            background: rgba(0,0,0,0) !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def show_brandbar():
    st.markdown(
        """
        <div style=" display:flex; justify-content:center; align-items:center; gap:12px; margin-bottom: 20px; ">
            <div style="font-size:2.4rem;">🛰️ <b>Petra</b></div>
            <div style="opacity:.7; font-size:2.4rem;">| Oil Spill Detection From World Sea</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_hero_video(video_path: Path):
    # نفس فكرتك، بس نتحقق من وجود الملف عشان ما يطيح التطبيق
    if not video_path.exists():
        return
    video_b64 = base64.b64encode(video_path.read_bytes()).decode("utf-8")
    st.markdown(
        f"""
        <style>
        .hero-container {{
            position: relative;
            width: 100%;
            height: 70vh;
            overflow: hidden;
            border-radius: 18px;
            box-shadow: 0 8px 30px rgba(0,0,0,0.5);
            margin: 1.5rem 0 2rem 0;
        }}
        .hero-container video {{
            position: absolute;
            top: 50%;
            left: 50%;
            min-width: 100%;
            min-height: 100%;
            transform: translate(-50%, -50%);
            object-fit: cover;
            filter: brightness(0.65) contrast(1.15);
        }}
        </style>

        <div class="hero-container">
            <video autoplay muted loop playsinline>
                <source src="data:video/mp4;base64,{video_b64}" type="video/mp4">
            </video>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_tabs():
    st.markdown(
        """
        <style>
        .stTabs [role="tablist"] {
            gap: 18px;
            justify-content: center;
            border-bottom: 2px solid rgba(255,255,255,0.2);
            margin-bottom: 22px;
        }
        .stTabs [role="tab"] {
            font-size: 1.05rem !important;
            font-weight: 650 !important;
            padding: 16px 26px !important;
            border-radius: 12px 12px 0 0 !important;
            background: rgba(255,255,255,0.05);
            color: #e0e0e0 !important;
            transition: all 0.25s ease;
            border: 2px solid rgba(255,255,255,0.1);
            border-bottom: none !important;
        }
        .stTabs [role="tab"][aria-selected="true"] {
            background: rgba(0, 0, 0, 0.55) !important;
            color: #ffffff !important;
            box-shadow: 0 4px 15px rgba(0,0,0,0.4);
            border: 2px solid rgba(255,255,255,0.25);
            border-bottom: none !important;
        }
        .stTabs [role="tab"]:hover {
            background: rgba(255,255,255,0.1);
            color: #fff !important;
            transform: translateY(-2px);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------
# API HELPERS
# ---------------------------
# ✅ هذا هو التعديل الأساسي: نرسل قيم الرياح المطلوبة من API
def call_fastapi_predict_with_visual(
    file_bytes: bytes,
    filename: str,
    wind_speed: float,
    wind_direction_deg: float,
    user_area_m2: float | None = None,
    return_image: bool = True,
):
    try:
        data = {
            "wind_speed": str(wind_speed),
            "wind_direction_deg": str(wind_direction_deg),
            "return_image": str(return_image).lower(),
        }
        if user_area_m2 is not None and user_area_m2 > 0:
            data["user_area_m2"] = str(user_area_m2)

        resp = requests.post(
            f"{FASTAPI_URL}/predict",
            files={"file": (filename, file_bytes, "image/jpeg")},
            data=data,
            timeout=60,
        )
        if resp.ok:
            return True, resp.json()
        return False, {"error": f"{resp.status_code}: {resp.text}"}
    except Exception as e:
        return False, {"error": str(e)}


def display_detection_results(data: dict):
    col1, col2 = st.columns([1.3, 1])

    with col1:
        st.subheader("📸 Detection Results")
        img_b64 = data.get("annotated_image")
        if img_b64:
            image_data = base64.b64decode(img_b64)
            image = Image.open(io.BytesIO(image_data))
            st.image(image, caption="🎯 Detected Oil Spills", use_container_width=True)
        else:
            st.info("No annotated image available")

    with col2:
        st.subheader("📊 Detection Summary")
        a, b = st.columns(2)
        with a:
            st.metric("🔍 Total Detections", data.get("total_detections", 0))
        with b:
            st.metric("⚡ Processing Time", f"{data.get('processing_time', 0)}s")

        dets = data.get("detections") or []
        if dets:
            st.subheader("🔍 Individual Detections")
            for i, d in enumerate(dets, 1):
                title = f"🛢️ Detection #{i}: {str(d.get('class','')).title()}"
                with st.expander(title, expanded=True):
                    x, y = st.columns(2)
                    with x:
                        st.metric("Confidence", f"{d.get('confidence', '')}")
                    with y:
                        st.metric("Area Coverage", f"{d.get('area_percentage', '')}%")

                    bbox = d.get("bbox", {})
                    st.write(
                        f"**📍 Location:** ({bbox.get('x1')}, {bbox.get('y1')}) → ({bbox.get('x2')}, {bbox.get('y2')})"
                    )
        else:
            st.success("✅ No oil spills detected in this image!")


# ---------------------------
# MAIN UI
# ---------------------------
set_background_image(BACKGROUND_IMAGE_PATH)
show_brandbar()

st.markdown(
    """
    <div style="text-align:center; padding-top: 2vh; color: #ddd;">
        <div style="font-size: 2.1rem; margin-bottom: 6px;">🛰️ <b>Oil Spill Detection</b></div>
        <div style="font-size: 1.05rem; opacity: 0.8;">Cinematic journey from orbit to ocean</div>
    </div>
    """,
    unsafe_allow_html=True,
)

show_hero_video(INTRO_VIDEO_PATH)
style_tabs()

tabs = st.tabs(["Intro", "Evaluation", "SPREAD SIMULATION", "Test Model", "Team Members"])

# ---------------------------
# TAB 1: INTRO
# ---------------------------
with tabs[0]:
    st.subheader("AI-Powered Oil Spill Detection from Satellite Imagery")
    st.markdown(
        """
### 🌍 Overview
**Petra** (a blend of *Petroleum* and *Terra*, meaning **Oil + Earth**) is a **Computer Vision** project designed to detect oil spills in our oceans using satellite imagery.

Our mission is to support **environmental protection** and **marine safety** through advanced deep learning techniques and real-time monitoring.

### 📡 Core Idea
**Petra** uses a **YOLO-based model** trained on real **SAR** and optical satellite images to detect oil slick patterns across large water surfaces.

The system integrates with:
- **FastAPI** as a backend for inference
- **Streamlit dashboard** for a clean real-time monitoring experience

**Equation Concept (Risk Estimation Support):**
Alongside the AI detection, Petra includes an equation-based concept to estimate the **spread range** of an oil spill based on **wind speed** and **time**:
- As **wind speed** increases, the oil spreads faster across the sea surface
- As **exposure time** increases, the spread becomes wider

This estimation supports the AI system in assessing risk and enabling faster decision-making.

### 🧠 Technical Highlights
- **Image Preprocessing:** Images are enhanced, normalized, and resized for YOLO input
- **Data Augmentation:** Improves generalization across different lighting, angles, and resolutions
- **Model Architecture:** **YOLO architecture with 125 layers**
- **Deployment:** **FastAPI** backend for prediction + **Streamlit** front-end dashboard

### 🌊 Why It Matters
Oil spills threaten **marine ecosystems** and **coastal economies**.

Early detection helps authorities react faster, reduce damage, and improve response planning.

Petra provides a **scalable and automated** solution for continuous satellite monitoring, It helps the system assess risks and make faster decisions.

### 📈 Future Goals
- Expand the dataset with real-time **Sentinel-1 SAR** imagery
- Add **geolocation-based detection** on a global map
- Provide API endpoints for integration with maritime authorities
"""
    )
    st.info("Go to **Test Model** tab to upload an image and run the prediction.")

# ---------------------------
# TAB 2: EVALUATION
# ---------------------------
with tabs[1]:
    st.markdown("## 🧠 Evaluation of Petra YOLO Model")
    st.caption("Architecture • Labels • Performance Metrics")
    st.markdown(
        """
### 📐 YOLO Architecture
- **Backbone:** feature extraction
- **Neck:** feature fusion (FPN + PAN)
- **Head:** bounding boxes + class probabilities

### 📊 Metrics (Validation)
"""
    )

    st.markdown(
        """
<style>
.metric-card {
    background: rgba(0, 0, 0, 0.65);
    border-radius: 18px;
    padding: 26px 18px;
    text-align: center;
    box-shadow: 0 8px 25px rgba(0,0,0,0.5);
    border: 1px solid rgba(255,255,255,0.08);
    transition: transform .25s ease, box-shadow .25s ease;
}
.metric-card:hover {
    transform: translateY(-6px);
    box-shadow: 0 12px 35px rgba(0,0,0,0.65);
}
.metric-title {
    font-size: 1.05rem;
    color: #bdbdbd;
    margin-bottom: 10px;
    font-weight: 600;
}
.metric-value {
    font-size: 2.3rem;
    font-weight: 800;
    color: #3ddc84;
    letter-spacing: 1px;
}
</style>
""",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown(
            """
<div class="metric-card">
  <div class="metric-title">Accuracy</div>
  <div class="metric-value">93.7%</div>
</div>
""",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
<div class="metric-card">
  <div class="metric-title">Precision</div>
  <div class="metric-value">85.7%</div>
</div>
""",
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
<div class="metric-card">
  <div class="metric-title">Recall</div>
  <div class="metric-value">91.9%</div>
</div>
""",
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            """
<div class="metric-card">
  <div class="metric-title">F1-Score</div>
  <div class="metric-value">88.7</div>
</div>
""",
            unsafe_allow_html=True,
        )
    with c5:
        st.markdown(
            """
<div class="metric-card">
  <div class="metric-title">Loss</div>
  <div class="metric-value">0.847</div>
</div>
""",
            unsafe_allow_html=True,
        )

    st.success("✅ Petra achieved strong performance on unseen validation data.")

# ---------------------------
# TAB 3: SPREAD SIMULATION (المعادلة)
# ---------------------------
import math

with tabs[2]:
    st.markdown("## 🌊 Oil Spill Spread Simulation")
    st.caption("Equation-based estimation to support AI detection results")

    col1, col2, col3 = st.columns(3)
    with col1:
        wind_speed = st.number_input("Wind speed (m/s)", value=13.0)
    with col2:
        wind_direction = st.number_input("Wind direction (degrees)", value=60.0)
    with col3:
        spill_area = st.number_input("Initial oil spill area (m²)", value=60.0)

    st.divider()

    if st.button("Calculate Spread", use_container_width=True):
        # ---- Core calculations ----
        surface_current = 0.03 * wind_speed
        advection_speed = 0.63 * wind_speed
        diffusivity = 5 * wind_speed * spill_area
        r0 = math.sqrt(spill_area / math.pi) if spill_area > 0 else 0.0

        st.markdown("### 🔢 Initial Parameters")
        st.write(f"• Surface current: **{surface_current:.2f} m/s**")
        st.write(f"• Advection speed: **{advection_speed:.2f} m/s**")
        st.write(f"• Diffusivity (D): **{diffusivity:.2f} m²/s**")
        st.write(f"• Initial radius: **{r0:.2f} m**")

        st.divider()

        times = [1, 6, 24]  # hours
        for t in times:
            seconds = t * 3600
            dx = advection_speed * seconds * math.cos(math.radians(wind_direction))
            dy = advection_speed * seconds * math.sin(math.radians(wind_direction))
            r = math.sqrt(r0**2 + 4 * diffusivity * seconds) if diffusivity > 0 else r0
            area = math.pi * r**2

            st.markdown(f"### ⏱ After {t} hour(s)")
            st.write(f"• Front X displacement ≈ **{dx:.1f} m**")
            st.write(f"• Front Y displacement ≈ **{dy:.1f} m**")
            st.write(f"• Leading radius ≈ **{r:.1f} m**")
            st.write(f"• Estimated area ≈ **{area:.1f} m²**")

# ---------------------------
# TAB 4: TEST MODEL
# ---------------------------
with tabs[3]:
    st.markdown("### Run Inference")
    st.caption(f"Endpoint: `{FASTAPI_URL}` • Set FASTAPI_URL in env if needed")

    left, right = st.columns([1.2, 1])

    with left:
        st.subheader("Upload Image")
        file = st.file_uploader("Satellite image (JPG/PNG)", type=["jpg", "jpeg", "png"])

        # ✅ (الإضافة المطلوبة) حقول الرياح + اختياري area + return_image
        wind_speed_in = st.number_input("Wind speed (m/s)", value=5.0, min_value=0.0, step=0.5)
        wind_direction_deg_in = st.number_input("Wind direction (deg)", value=90.0, min_value=0.0, max_value=360.0, step=1.0)
        user_area_m2_in = st.number_input("User area m² (optional)", value=0.0, min_value=0.0, step=10.0)
        return_image_in = st.checkbox("Return annotated image", value=True)

        run = st.button(
            "🚀 Predict with Visualization",
            type="primary",
            use_container_width=True,
            disabled=(file is None),
        )

        if run and file is not None:
            with st.spinner("🔄 Analyzing satellite image..."):
                ok, resp = call_fastapi_predict_with_visual(
                    file.read(),
                    file.name,
                    wind_speed=wind_speed_in,
                    wind_direction_deg=wind_direction_deg_in,
                    user_area_m2=(user_area_m2_in if user_area_m2_in > 0 else None),
                    return_image=return_image_in,
                )

            if ok:
                st.success("✅ Analysis complete!")
                display_detection_results(resp)
            else:
                st.error("❌ Analysis failed")
                st.json(resp)

    with right:
        st.subheader("Preview")
        if file is not None:
            try:
                img = Image.open(file).convert("RGB")
                st.image(img, caption=file.name, use_container_width=True)
            except Exception:
                st.info("Preview not available. The file will still be sent to the API.")

        st.caption("FastAPI returns annotated images with bounding boxes around detected oil spills.")

# ---------------------------
# TAB 5: TEAM MEMBERS
# ---------------------------
with tabs[4]:
    st.markdown("## 👥 Meet the Petra Team")
    st.caption("The dedicated team behind Petra — Oil Spill Detection")

    st.markdown(
        """
<style>
.member-card { text-align:center; margin-top: 10px; }
.member-photo {
    width: 160px; height: 160px; border-radius: 50%;
    object-fit: cover; border: 3px solid rgba(255,255,255,0.15);
    box-shadow: 0 4px 15px rgba(0,0,0,0.4);
    transition: transform .25s ease;
}
.member-photo:hover { transform: scale(1.05); }
.member-name { margin-top: 10px; font-size: 1.05rem; font-weight: 700; color: #e6e6e6; }
.member-role { font-size: .9rem; color: #a8a8a8; margin-bottom: 6px; }
.linkedin-link a { color: #0A66C2; text-decoration: none; font-weight: 600; }
.linkedin-link a:hover { text-decoration: underline; }
</style>
""",
        unsafe_allow_html=True,
    )

    TEAM_DIR = BASE_DIR / "team"
    team_members = [
        {"name": "Tawad Al Tuwaijri", "role": "Team Lead", "image": "Tawad.jpeg", "linkedin": "https://www.linkedin.com/in/tawad-al-tuwaijri-423182395?/"},
        {"name": "Aljoharah Al Rasheed", "role": "Programer", "image": "Aljoharah.jpeg", "linkedin": ""},
        {"name": "Leen Al Hossan ", "role": "Programer", "image": "Leen.jpeg", "linkedin": "https://www.linkedin.com/in/leen-alhossan-203248391/"},
    ]

    cols = st.columns(len(team_members))
    for col, m in zip(cols, team_members):
        img_path = TEAM_DIR / m["image"]
        ext = img_path.suffix.lower()
        mime = "image/jpeg" if ext in [".jpg", ".jpeg"] else "image/png"

        with col:
            if img_path.exists():
                src = file_to_data_uri(img_path, mime)
                st.markdown(
                    f"""
<div class="member-card">
  <img class="member-photo" src="{src}" alt="{m['name']}">
  <div class="member-name">{m['name']}</div>
  <div class="member-role">{m['role']}</div>
  <div class="linkedin-link"><a href="{m['linkedin']}" target="_blank">LinkedIn Profile</a></div>
</div>
""",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
<div class="member-card">
  <div class="member-name">{m['name']}</div>
  <div class="member-role">{m['role']}</div>
</div>
""",
                    unsafe_allow_html=True,
                )
