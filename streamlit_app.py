"""SpinePose Streamlit UI — profile, capture, upload, live camera, results."""

from __future__ import annotations

import tempfile
from datetime import timedelta
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from config import DEVICE
from ui.analysis_service import (
    VIEW_MAP,
    bgr_from_camera_input,
    bgr_from_upload,
    build_report_text,
    get_runner,
    posture_score,
    process_video_frames,
    run_analysis,
)
from ui.camera_utils import open_webcam, release_webcam
from ui.live_stream import start_live, stop_live, tick_live_frame

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SpinePose — Posture Analysis",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    * { font-family: 'Inter', sans-serif; }
    .main { background: #0a0e1a; }
    .block-container {
        padding: 0.6rem 0.9rem 0.8rem 0.9rem;
        max-width: 100% !important;
    }
    section[data-testid="stSidebar"] {
        min-width: 210px !important;
        max-width: 230px !important;
    }
    section[data-testid="stSidebar"] > div {
        padding-top: 1rem;
    }
    [data-testid="stVideo"] {
        max-height: min(62vh, 520px);
    }
    [data-testid="stVideo"] video {
        max-height: min(62vh, 520px);
        object-fit: contain;
        border-radius: 10px;
    }
    .demo-header {
        background: linear-gradient(135deg, #1a1f35 0%, #0d1224 100%);
        border: 1px solid #2a3050; border-radius: 12px;
        padding: 0.85rem 1.2rem; margin-bottom: 0.75rem;
    }
    .demo-title { font-size: 1.35rem; font-weight: 700; color: #e8eaf6; margin: 0; }
    .demo-badge {
        background: #1e3a5f; color: #64b5f6; font-size: 0.65rem; font-weight: 600;
        padding: 3px 10px; border-radius: 20px; border: 1px solid #2d5a8e;
    }
    .steps-row { display: flex; gap: 0.5rem; margin-bottom: 0.75rem; align-items: center; }
    .step-pill { padding: 5px 14px; border-radius: 20px; font-size: 0.74rem; font-weight: 600; }
    .step-active { background: #2563eb; color: white; }
    .step-done { background: #16a34a22; color: #4ade80; border: 1px solid #4ade8044; }
    .step-inactive { background: #1e2235; color: #4a5270; border: 1px solid #2a3050; }
    .step-arrow { color: #2a3050; font-size: 1rem; }
    .card {
        background: #111827; border: 1px solid #1f2a40;
        border-radius: 12px; padding: 1rem; margin-bottom: 0.6rem;
    }
    .card-compact { padding: 0.75rem 0.9rem; margin-bottom: 0.45rem; }
    .card-title {
        font-size: 0.65rem; font-weight: 700; text-transform: uppercase;
        letter-spacing: 0.12em; color: #4a5270; margin-bottom: 0.55rem;
    }
    .metric-card {
        background: #0d1224; border: 1px solid #1f2a40; border-radius: 10px;
        padding: 0.65rem 0.75rem; position: relative; overflow: hidden; margin-bottom: 0.35rem;
    }
    .metric-card-compact { padding: 0.45rem 0.55rem; margin-bottom: 0.25rem; }
    .metric-card::before {
        content: ''; position: absolute; top: 0; left: 0; right: 0; height: 2px;
    }
    .metric-normal::before { background: #4ade80; }
    .metric-warning::before { background: #fb923c; }
    .metric-alert::before { background: #f87171; }
    .metric-unavail::before { background: #374151; }
    .metric-name { font-size: 0.68rem; color: #6b7280; font-weight: 500; margin-bottom: 2px; }
    .metric-name-compact { font-size: 0.62rem; line-height: 1.2; }
    .metric-value { font-size: 1.15rem; font-weight: 700; color: #e8eaf6; line-height: 1; }
    .metric-value-compact { font-size: 0.95rem; }
    .metric-unit { font-size: 0.68rem; color: #4a5270; margin-left: 2px; }
    .metric-status {
        font-size: 0.58rem; font-weight: 600; padding: 1px 6px; border-radius: 8px;
        display: inline-block; margin-top: 4px; text-transform: uppercase;
    }
    .status-normal { background: #16a34a22; color: #4ade80; }
    .status-warning { background: #ea580c22; color: #fb923c; }
    .status-alert { background: #dc262622; color: #f87171; }
    .status-unavail { background: #37415122; color: #6b7280; }
    .pose-card {
        background: #0d1224; border: 2px solid #1f2a40; border-radius: 12px;
        padding: 0.75rem; margin-bottom: 0.5rem;
    }
    .pose-captured { border-color: #16a34a; background: #16a34a11; }
    .info-box {
        background: #1e3a5f22; border: 1px solid #2d5a8e55; border-left: 3px solid #2563eb;
        border-radius: 8px; padding: 0.55rem 0.75rem; font-size: 0.74rem; color: #93c5fd; margin: 0.45rem 0;
    }
    .info-box-compact { padding: 0.4rem 0.65rem; font-size: 0.68rem; margin: 0.3rem 0; }
    .warn-box {
        background: #78350f22; border: 1px solid #d9770655; border-left: 3px solid #fb923c;
        border-radius: 8px; padding: 0.55rem 0.75rem; font-size: 0.72rem; color: #fdba74; margin: 0.45rem 0;
    }
    .warn-box-compact { padding: 0.4rem 0.65rem; font-size: 0.65rem; margin: 0.25rem 0; }
    .report-header {
        background: linear-gradient(135deg, #1a2744, #0d1224);
        border: 1px solid #2a3a60; border-radius: 12px; padding: 0.85rem 1rem; margin-bottom: 0.55rem;
    }
    .report-header-compact { padding: 0.65rem 0.8rem; margin-bottom: 0.4rem; }
    .report-name { font-size: 1rem; font-weight: 700; color: #e8eaf6; }
    .report-meta { font-size: 0.7rem; color: #6b7280; margin-top: 2px; }
    .overall-score {
        text-align: center; background: #0d1224; border: 1px solid #1f2a40;
        border-radius: 10px; padding: 0.55rem 1rem; min-width: 72px;
    }
    .score-num { font-size: 1.85rem; font-weight: 800; color: #fb923c; line-height: 1; }
    .score-num-compact { font-size: 1.5rem; }
    .split-right-panel {
        max-height: calc(100vh - 140px);
        overflow-y: auto;
        padding-right: 4px;
    }
    .split-left-panel { position: sticky; top: 0.5rem; }
    .success-banner {
        background: #16a34a18; border: 1px solid #4ade8044; color: #4ade80;
        border-radius: 8px; padding: 0.45rem 0.75rem; font-size: 0.78rem; margin-bottom: 0.55rem;
    }
    .progress-row { display: flex; gap: 6px; margin: 0.6rem 0; }
    .progress-bar { height: 6px; border-radius: 3px; flex: 1; background: #4ade80; }
    .progress-empty { background: #1f2a40; }
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    header { visibility: hidden; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading SpinePose v2 models…")
def cached_runner():
    return get_runner()


def init_state():
    defaults = {
        "step": 1,
        "profile": {},
        "captured_poses": {},
        "captured_images": {},
        "pose_metrics": {},
        "last_result": None,
        "live_running": False,
        "video_cap": None,
        "quick_video_result": None,
        "quick_image_result": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v if not isinstance(v, dict) else dict(v)


def pill(n: int, label: str, step: int) -> str:
    if n < step:
        cls, icon = "step-done", "✓ "
    elif n == step:
        cls, icon = "step-active", ""
    else:
        cls, icon = "step-inactive", ""
    return f'<span class="step-pill {cls}">{icon}{label}</span>'


def render_header():
    st.markdown(
        f"""
        <div class="demo-header">
            <div style="display:flex;align-items:center;gap:1rem;">
                <span style="font-size:2rem">🦴</span>
                <div>
                    <p class="demo-title">SpinePose</p>
                    <span style="font-size:0.78rem;color:#6b7280;">Posture & Spine Analysis · {DEVICE.upper()}</span>
                </div>
                <div style="margin-left:auto"><span class="demo-badge">PHASE 1 DEMO</span></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_steps(step: int):
    st.markdown(
        f"""
        <div class="steps-row">
            {pill(1, "1. User Profile", step)}
            <span class="step-arrow">›</span>
            {pill(2, "2. Capture / Upload", step)}
            <span class="step-arrow">›</span>
            {pill(3, "3. Results", step)}
        </div>
        """,
        unsafe_allow_html=True,
    )


def profile_form(prefix: str = "", compact: bool = False) -> dict:
    card_cls = "card card-compact" if compact else "card"
    st.markdown(f'<div class="{card_cls}"><p class="card-title">Patient / User Profile</p>', unsafe_allow_html=True)
    if compact:
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        with c1:
            name = st.text_input("Full Name", value="", key=f"{prefix}name")
        with c2:
            age = st.number_input("Age", min_value=5, max_value=100, value=30, key=f"{prefix}age")
        with c3:
            height = st.number_input("Height (cm)", min_value=100, max_value=220, value=170, key=f"{prefix}height")
        with c4:
            weight = st.number_input("Weight (kg)", min_value=30, max_value=200, value=70, key=f"{prefix}weight")
        with c5:
            gender = st.selectbox("Gender", ["Male", "Female", "Other"], key=f"{prefix}gender")
        with c6:
            activity = st.selectbox(
                "Activity Level",
                ["Sedentary", "Light", "Moderate", "Athletic"],
                key=f"{prefix}activity",
            )
        bmi = round(weight / ((height / 100) ** 2), 1) if height else 0
        notes = ""
    else:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            name = st.text_input("Full Name", value="", key=f"{prefix}name")
        with c2:
            age = st.number_input("Age", min_value=5, max_value=100, value=30, key=f"{prefix}age")
        with c3:
            height = st.number_input("Height (cm)", min_value=100, max_value=220, value=170, key=f"{prefix}height")
        with c4:
            weight = st.number_input("Weight (kg)", min_value=30, max_value=200, value=70, key=f"{prefix}weight")

        c5, c6, c7 = st.columns(3)
        with c5:
            gender = st.selectbox("Gender", ["Male", "Female", "Other"], key=f"{prefix}gender")
        with c6:
            activity = st.selectbox(
                "Activity Level",
                ["Sedentary", "Light", "Moderate", "Athletic"],
                key=f"{prefix}activity",
            )
        with c7:
            bmi = round(weight / ((height / 100) ** 2), 1) if height else 0
            st.metric("BMI (calc)", bmi)

        notes = st.text_area("Notes / Clinical history (optional)", key=f"{prefix}notes", height=68)

    st.markdown("</div>", unsafe_allow_html=True)

    info_cls = "info-box info-box-compact" if compact else "info-box"
    st.markdown(
        f'<div class="{info_cls}">📐 Height calibrates pixel measurements to approximate mm. '
        "SpinePose v2 detects 37 keypoints including 9 spine joints.</div>",
        unsafe_allow_html=True,
    )
    return {
        "name": name,
        "age": age,
        "height": height,
        "weight": weight,
        "gender": gender,
        "activity": activity,
        "bmi": bmi,
        "notes": notes,
    }


def environment_checklist(key: str = "env") -> bool:
    st.markdown('<div class="card"><p class="card-title">Environment Checklist</p>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        l1 = st.checkbox("Plain background", key=f"{key}_l1")
        l2 = st.checkbox("Even lighting", key=f"{key}_l2")
        l3 = st.checkbox("Camera ~90cm, 2.5m distance", key=f"{key}_l3")
    with c2:
        l4 = st.checkbox("Tight clothing", key=f"{key}_l4")
        l5 = st.checkbox("Neck visible", key=f"{key}_l5")
        l6 = st.checkbox("Barefoot", key=f"{key}_l6")
    st.markdown("</div>", unsafe_allow_html=True)
    return l1 and l2 and l3 and l4 and l5 and l6


def stop_live_camera():
    stop_live(st.session_state.get("video_cap"))
    st.session_state.video_cap = None
    st.session_state.live_running = False
    st.session_state.live_frame_counter = 0


@st.fragment(run_every=timedelta(milliseconds=66))
def live_video_loop(profile: dict, view_key: str):
    """Smooth ~15fps preview; SpinePose runs in background every 2s."""
    if not st.session_state.get("live_running"):
        return

    cap = st.session_state.get("video_cap")
    if cap is None or not cap.isOpened():
        st.warning("Camera not available.")
        stop_live_camera()
        return

    view = VIEW_MAP.get(view_key, "front")
    infer_every = st.session_state.get("infer_interval", 2.0)
    counter = st.session_state.get("live_frame_counter", 0)

    display, cached, counter = tick_live_frame(
        cap,
        view=view,
        profile=profile,
        runner=cached_runner(),
        run_analysis_fn=run_analysis,
        infer_interval=infer_every,
        frame_counter=counter,
    )
    st.session_state.live_frame_counter = counter

    if display is None:
        st.error("Failed to read camera frame.")
        return

    col_vid, col_met = st.columns([2, 1])
    with col_vid:
        kp = cached.get("keypoint_count", 0) if cached else 0
        conf = cached.get("confidence_avg", 0) if cached else 0
        caption = (
            f"Live · {kp} keypoints · conf {conf} · skeleton refreshes every {infer_every:.0f}s"
            if cached
            else "Live preview — first analysis starting…"
        )
        st.image(
            cv2.cvtColor(display, cv2.COLOR_BGR2RGB),
            caption=caption,
            use_container_width=True,
        )
    with col_met:
        st.markdown("**Live Metrics**")
        if cached is None or cached.get("keypoint_count", 0) == 0:
            st.info("Analyzing… stand full-body in frame.")
        else:
            for name, data in list(cached.get("ui_metrics", {}).items())[:6]:
                if data.get("available"):
                    st.metric(name, f"{data['value']} {data['unit']}")
            quality = cached.get("quality")
            if quality:
                st.caption(f"Quality: {quality.summary()}")


def render_live_video_demo(profile: dict | None = None):
    if profile is None:
        profile = profile_form("livevid_")

    st.markdown(
        '<div class="info-box">🎥 Smooth live preview (~15 FPS). SpinePose skeleton updates in the '
        "background every few seconds — video stays fluid.</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="warn-box">☁️ Real-time webcam streaming works only when running '
        "<b>locally</b>. On a hosted server (Streamlit Cloud) there is no camera — use "
        "<b>Snap Photo</b> or <b>Upload Image/Video</b> instead.</div>",
        unsafe_allow_html=True,
    )

    view = st.selectbox("View", list(VIEW_MAP.keys()), key="live_vid_view")
    st.session_state.infer_interval = st.slider(
        "Skeleton refresh (seconds)", min_value=1.0, max_value=5.0, value=2.0, step=0.5,
        help="Lower = more frequent pose updates but heavier on CPU",
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("▶ Start Live Video", type="primary", key="start_live"):
            stop_live_camera()
            try:
                st.session_state.video_cap = start_live(0)
                st.session_state.live_running = True
                st.session_state.live_frame_counter = 0
                st.rerun()
            except RuntimeError as exc:
                st.error(str(exc))
    with c2:
        if st.button("⏹ Stop", key="stop_live"):
            stop_live_camera()
            st.rerun()
    with c3:
        if st.button("📸 Capture Frame & Full Report", key="capture_live"):
            cap = st.session_state.get("video_cap")
            if cap and cap.isOpened():
                ok, frame = cap.read()
                if ok:
                    result = run_analysis(
                        frame, VIEW_MAP[view], profile, cached_runner()
                    )
                    st.session_state.profile = profile
                    st.session_state.last_result = result["ui_metrics"]
                    st.session_state.captured_images = {view: result["overlay_bgr"]}
                    render_results(profile, result["ui_metrics"], {view: result["overlay_bgr"]})
            else:
                st.warning("Start live video first, or use camera snap below.")

    if st.session_state.get("live_running"):
        live_video_loop(profile, view)
    else:
        st.markdown(
            '<div class="camera-placeholder" style="height:200px;display:flex;align-items:center;'
            'justify-content:center;color:#6b7280;border:2px dashed #1f2a40;border-radius:12px;">'
            "Press ▶ Start Live Video to begin</div>",
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown("**Or snap a single photo:**")
    cam = st.camera_input("Take photo", key="live_snap")
    if cam is not None:
        bgr = bgr_from_camera_input(cam)
        st.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
        if st.button("Analyze Photo", type="primary", key="analyze_live_snap"):
            result = run_analysis(bgr, VIEW_MAP[view], profile, cached_runner())
            if result["keypoint_count"] == 0:
                st.error("No person detected.")
            else:
                render_results(profile, result["ui_metrics"], {view: result["overlay_bgr"]})


def analyze_and_store(pose_name: str, image_bgr: np.ndarray, profile: dict):
    runner = cached_runner()
    view = VIEW_MAP.get(pose_name, "front")
    with st.spinner(f"Running SpinePose on {pose_name} view…"):
        result = run_analysis(image_bgr, view=view, profile=profile, runner=runner)
    st.session_state.captured_poses[pose_name] = {
        "keypoints": result["keypoint_count"],
        "confidence_avg": result["confidence_avg"],
        "quality": result["quality"].summary(),
    }
    st.session_state.captured_images[pose_name] = result["overlay_bgr"]
    st.session_state.pose_metrics[pose_name] = result["ui_metrics"]
    return result


def render_snapshot_camera(profile: dict, active_pose: str, button_key: str):
    cam = st.camera_input("Snap photo to analyze", key=button_key)
    if cam is not None:
        bgr = bgr_from_camera_input(cam)
        st.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), caption="Captured frame", use_container_width=True)
        if st.button("Analyze Camera Capture", type="primary", key=f"analyze_{button_key}"):
            result = analyze_and_store(active_pose, bgr, profile)
            if result["keypoint_count"] == 0:
                st.error("No person detected. Adjust distance/lighting.")
            else:
                st.success(
                    f"✅ {active_pose}: {result['keypoint_count']} keypoints · "
                    f"conf {result['confidence_avg']}"
                )
                st.rerun()


def _score_summary(profile: dict, metrics: dict) -> tuple[int, str, int, int, int, int]:
    normal = sum(1 for m in metrics.values() if m["status"] == "normal")
    warning = sum(1 for m in metrics.values() if m["status"] == "warning")
    alert = sum(1 for m in metrics.values() if m["status"] == "alert")
    unavail = sum(1 for m in metrics.values() if m["status"] == "unavail")
    score = posture_score(metrics)
    score_label = "Good" if score >= 75 else "Needs Attention" if score >= 50 else "Review Required"
    return score, score_label, normal, warning, alert, unavail


def _render_report_header(profile: dict, metrics: dict, compact: bool = False) -> int:
    score, score_label, normal, warning, alert, unavail = _score_summary(profile, metrics)
    header_cls = "report-header report-header-compact" if compact else "report-header"
    score_cls = "score-num score-num-compact" if compact else "score-num"
    st.markdown(
        f"""
        <div class="{header_cls}">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:0.75rem;">
                <div>
                    <div class="report-name">Posture Analysis Report</div>
                    <div class="report-meta">
                        {profile.get('name') or 'Anonymous'} · {profile.get('age', '—')} yrs ·
                        {profile.get('gender', '—')} · {profile.get('height', '—')} cm ·
                        {profile.get('weight', '—')} kg · BMI {profile.get('bmi', '—')}
                    </div>
                    <div style="font-size:0.68rem;color:#6b7280;margin-top:2px;">
                        {profile.get('activity', '—')} · SpinePose v2 · {DEVICE}
                    </div>
                    <div style="display:flex;gap:10px;margin-top:6px;flex-wrap:wrap;">
                        <span style="font-size:0.68rem;color:#4ade80">✓ {normal} Normal</span>
                        <span style="font-size:0.68rem;color:#fb923c">⚠ {warning} Warning</span>
                        <span style="font-size:0.68rem;color:#f87171">✕ {alert} Alert</span>
                        <span style="font-size:0.68rem;color:#6b7280">— {unavail} N/A</span>
                    </div>
                </div>
                <div class="overall-score">
                    <div class="{score_cls}">{score}</div>
                    <div style="font-size:0.55rem;color:#6b7280;">POSTURE SCORE</div>
                    <div style="font-size:0.6rem;color:#fb923c;margin-top:2px;">{score_label}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    return score


def _render_metrics_grid(metrics: dict, compact: bool = False, columns: int = 3) -> None:
    status_map = {
        "normal": ("metric-normal", "status-normal", "Normal"),
        "warning": ("metric-warning", "status-warning", "Monitor"),
        "alert": ("metric-alert", "status-alert", "Attention"),
        "unavail": ("metric-unavail", "status-unavail", "N/A"),
    }
    card_extra = " metric-card-compact" if compact else ""
    name_cls = "metric-name metric-name-compact" if compact else "metric-name"
    value_cls = "metric-value metric-value-compact" if compact else "metric-value"
    card_cls = "card card-compact" if compact else "card"
    st.markdown(f'<div class="{card_cls}"><p class="card-title">Posture Metrics</p>', unsafe_allow_html=True)
    items = list(metrics.items())
    for row in range(0, len(items), columns):
        cols = st.columns(columns)
        for i, col in enumerate(cols):
            idx = row + i
            if idx >= len(items):
                break
            name, data = items[idx]
            mcard_cls, status_cls, status_label = status_map[data["status"]]
            with col:
                st.markdown(
                    f"""
                    <div class="metric-card{card_extra} {mcard_cls}">
                        <div class="{name_cls}">{name}</div>
                        <div class="{value_cls}">{data['value']}<span class="metric-unit">{data['unit']}</span></div>
                        <span class="metric-status {status_cls}">{status_label}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    st.markdown("</div>", unsafe_allow_html=True)


def render_results(
    profile: dict,
    metrics: dict,
    images: dict | None = None,
    *,
    layout: str = "stacked",
):
    if layout == "split" and images:
        col_media, col_metrics = st.columns([11, 9], gap="small")
        with col_media:
            st.markdown('<div class="split-left-panel">', unsafe_allow_html=True)
            st.markdown('<div class="card card-compact"><p class="card-title">Keypoint Overlay</p>', unsafe_allow_html=True)
            for pose_name, img in images.items():
                st.image(
                    cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                    caption=f"{pose_name} View",
                    use_container_width=True,
                )
            st.markdown("</div></div>", unsafe_allow_html=True)
        with col_metrics:
            st.markdown('<div class="split-right-panel">', unsafe_allow_html=True)
            score = _render_report_header(profile, metrics, compact=True)
            _render_metrics_grid(metrics, compact=True, columns=2)
            st.markdown(
                '<div class="warn-box warn-box-compact">📡 3D metrics need RealSense depth. 2D-only mode.</div>',
                unsafe_allow_html=True,
            )
            report = build_report_text(profile, metrics, score)
            st.download_button(
                "📄 Export Report",
                data=report,
                file_name="spinepose_report.txt",
                mime="text/plain",
                key="export_report_split",
            )
            st.markdown("</div>", unsafe_allow_html=True)
        return

    score = _render_report_header(profile, metrics, compact=False)
    warn_cls = "warn-box"
    st.markdown(
        f'<div class="{warn_cls}">📡 3D metrics need Intel RealSense depth. '
        "Running <strong>2D-only</strong> on MacBook camera.</div>",
        unsafe_allow_html=True,
    )

    _render_metrics_grid(metrics, compact=False, columns=3)

    if images:
        st.markdown('<div class="card"><p class="card-title">Keypoint Overlays</p>', unsafe_allow_html=True)
        cols = st.columns(min(len(images), 4))
        for col, (pose_name, img) in zip(cols, images.items()):
            with col:
                st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption=f"{pose_name} View", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    report = build_report_text(profile, metrics, score)
    st.download_button("📄 Export Report", data=report, file_name="spinepose_report.txt", mime="text/plain")


def render_video_results_split(profile: dict, result: dict) -> None:
    """Left: annotated video · Right: compact metrics (single-screen layout)."""
    metrics = result["ui_metrics"]
    col_left, col_right = st.columns([11, 9], gap="small")

    with col_left:
        st.markdown('<div class="split-left-panel">', unsafe_allow_html=True)
        st.markdown(
            '<div class="card card-compact"><p class="card-title">Annotated Video</p>',
            unsafe_allow_html=True,
        )
        video_path = result.get("output_video_path")
        if video_path and Path(video_path).exists():
            st.video(video_path)
            st.caption(
                f"{result.get('frame_count', 0)} frames · "
                f"{result.get('inference_count', 0)} pose updates · "
                f"confidence {result.get('confidence_avg', 0):.0%}"
            )
            btn_col1, btn_col2 = st.columns(2)
            with btn_col1:
                with open(video_path, "rb") as vf:
                    st.download_button(
                        "⬇️ Download video",
                        data=vf.read(),
                        file_name=Path(video_path).name,
                        mime="video/mp4",
                        key="dl_overlay_video",
                        use_container_width=True,
                    )
            with btn_col2:
                if st.button("🔄 Analyze another", key="quick_reset", use_container_width=True):
                    old_path = result.get("output_video_path")
                    if old_path:
                        Path(old_path).unlink(missing_ok=True)
                    st.session_state.quick_video_result = None
                    st.session_state.quick_image_result = None
                    st.rerun()
        st.markdown("</div></div>", unsafe_allow_html=True)

    with col_right:
        st.markdown('<div class="split-right-panel">', unsafe_allow_html=True)
        score = _render_report_header(profile, metrics, compact=True)
        _render_metrics_grid(metrics, compact=True, columns=2)
        st.markdown(
            '<div class="warn-box warn-box-compact">📡 3D metrics need RealSense depth. 2D-only mode.</div>',
            unsafe_allow_html=True,
        )
        report = build_report_text(profile, metrics, score)
        st.download_button(
            "📄 Export Report",
            data=report,
            file_name="spinepose_report.txt",
            mime="text/plain",
            key="export_report_video_split",
        )
        st.markdown("</div>", unsafe_allow_html=True)


def step_profile():
    profile = profile_form("main_")
    ready = environment_checklist("main")
    if not ready:
        st.markdown('<div class="warn-box">⚠️ Complete environment checklist to continue.</div>', unsafe_allow_html=True)
    if st.button("Continue to Capture →", disabled=not ready, type="primary"):
        st.session_state.profile = profile
        st.session_state.step = 2
        st.rerun()


def step_capture():
    profile = st.session_state.profile
    poses = {
        "Front": {"icon": "🧍", "desc": "Face camera, arms relaxed"},
        "Side": {"icon": "🚶", "desc": "90° left side to camera"},
        "Back": {"icon": "🔄", "desc": "Back facing camera"},
        "Adams": {"icon": "🙇", "desc": "Forward bend ~90°"},
    }
    captured = st.session_state.captured_poses
    done = len(captured)
    bars = "".join(
        f'<div class="progress-bar{"" if i < done else " progress-empty"}"></div>'
        for i in range(len(poses))
    )
    st.markdown(
        f'<div class="card"><p class="card-title">Capture Progress — {done}/{len(poses)}</p>'
        f'<div class="progress-row">{bars}</div></div>',
        unsafe_allow_html=True,
    )

    tab_live, tab_cam, tab_img, tab_vid = st.tabs(
        ["🎥 Live Video", "📷 Snap Photo", "🖼 Upload Image", "🎬 Upload Video"]
    )

    with tab_live:
        st.markdown('<div class="card"><p class="card-title">Real-time Webcam Demo</p>', unsafe_allow_html=True)
        render_live_video_demo(profile)
        st.markdown("</div>", unsafe_allow_html=True)

    with tab_cam:
        st.markdown('<div class="card"><p class="card-title">MacBook / Webcam Snapshot</p>', unsafe_allow_html=True)
        active_pose = st.selectbox("Pose to capture", list(poses.keys()), key="cam_pose")
        render_snapshot_camera(profile, active_pose, "guided_cam")
        st.markdown("</div>", unsafe_allow_html=True)

    with tab_img:
        st.markdown('<div class="card"><p class="card-title">Image Upload</p>', unsafe_allow_html=True)
        img_pose = st.selectbox("View type", list(poses.keys()), key="img_pose")
        upload = st.file_uploader("Upload JPG/PNG", type=["jpg", "jpeg", "png"], key="img_up")
        if upload:
            bgr = bgr_from_upload(upload.getvalue())
            st.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
            if st.button("Analyze Image", type="primary", key="analyze_img"):
                result = analyze_and_store(img_pose, bgr, profile)
                if result["keypoint_count"] == 0:
                    st.error("No person detected in image.")
                else:
                    st.success(f"✅ Analyzed — {result['keypoint_count']} keypoints")
                    st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    with tab_vid:
        st.markdown('<div class="card"><p class="card-title">Video Upload</p>', unsafe_allow_html=True)
        vid_pose = st.selectbox("View type", list(poses.keys()), key="vid_pose")
        video = st.file_uploader("Upload MP4/MOV", type=["mp4", "mov"], key="vid_up")
        if video:
            st.video(video)
            if st.button("Analyze Full Video", type="primary", key="analyze_vid"):
                out = analyze_uploaded_video(
                    video.getvalue(), VIEW_MAP.get(vid_pose, "front"), profile
                )
                if out.get("error"):
                    st.error(out["error"])
                elif out.get("output_video_path"):
                    st.session_state.captured_poses[vid_pose] = {
                        "keypoints": out["keypoint_count"],
                        "confidence_avg": out["confidence_avg"],
                        "quality": "video",
                    }
                    st.session_state.captured_images[vid_pose] = out.get("last_overlay")
                    st.session_state.pose_metrics[vid_pose] = out["ui_metrics"]
                    st.session_state.guided_video_path = out["output_video_path"]
                    st.success(
                        f"✅ Annotated {out['frame_count']} frames "
                        f"({out.get('inference_count', 0)} pose updates)"
                    )
                    st.rerun()
                else:
                    st.error("Could not detect person in video.")
            if st.session_state.get("guided_video_path"):
                st.video(st.session_state.guided_video_path)
        st.markdown("</div>", unsafe_allow_html=True)

    col_l, col_r = st.columns([1, 2])
    with col_l:
        st.markdown('<div class="card"><p class="card-title">Required Poses</p>', unsafe_allow_html=True)
        for name, info in poses.items():
            ok = name in captured
            tick = "✅" if ok else "⬜"
            extra = ""
            if ok:
                extra = (
                    f"<div style='font-size:0.68rem;color:#4ade80;margin-top:6px'>"
                    f"● {captured[name]['keypoints']} kp · conf {captured[name]['confidence_avg']}</div>"
                )
            st.markdown(
                f"""<div class="pose-card {'pose-captured' if ok else ''}">
                <div style="display:flex;justify-content:space-between"><span>{info['icon']}</span><span>{tick}</span></div>
                <div style="font-size:0.82rem;font-weight:700;color:#e8eaf6;margin-top:6px">{name}</div>
                <div style="font-size:0.68rem;color:#6b7280">{info['desc']}</div>{extra}</div>""",
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    with col_r:
        if st.session_state.captured_images:
            st.markdown('<div class="card"><p class="card-title">Captured Overlays</p>', unsafe_allow_html=True)
            for pname, img in st.session_state.captured_images.items():
                st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption=pname, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

    c1, c2 = st.columns([1, 3])
    with c1:
        if st.button("← Back"):
            st.session_state.step = 1
            st.rerun()
    with c2:
        all_ok = all(p in captured for p in poses)
        if not all_ok:
            missing = ", ".join(p for p in poses if p not in captured)
            st.markdown(f'<div class="warn-box">Still need: {missing}</div>', unsafe_allow_html=True)
        if st.button("Run Analysis →", disabled=not all_ok, type="primary"):
            merged = {}
            for pm in st.session_state.pose_metrics.values():
                merged.update(pm)
            st.session_state.last_result = merged
            st.session_state.step = 3
            st.rerun()


def step_results():
    profile = st.session_state.profile
    metrics = st.session_state.last_result or {}
    render_results(profile, metrics, st.session_state.captured_images)
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("← New Scan"):
            for k in ["captured_poses", "captured_images", "pose_metrics", "last_result"]:
                st.session_state[k] = {}
            st.session_state.step = 1
            st.rerun()
    with c2:
        if st.button("🔁 Retake Poses"):
            st.session_state.step = 2
            st.rerun()


def analyze_uploaded_video(video_bytes: bytes, view: str, profile: dict) -> dict:
    """Save upload to temp file, annotate full video with skeleton overlay."""
    sample_every = st.session_state.get("video_sample_every", 5)
    max_frames = st.session_state.get("video_max_frames", 0)

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp.write(video_bytes)
        path = tmp.name

    progress_bar = st.progress(0, text="Starting full video analysis…")
    status = st.empty()

    def on_progress(done: int, total: int, frame_idx: int, video_total: int) -> None:
        total = max(total, 1)
        pct = min(int(done / total * 100), 99)
        progress_bar.progress(pct, text=f"Drawing overlay on frame {done}/{total}…")
        status.caption(
            f"Frame {frame_idx} · SpinePose runs every {sample_every} frame(s) · "
            f"~{video_total or total} total"
        )

    try:
        with st.spinner("Processing entire video — skeleton lines update as the person moves…"):
            out = process_video_frames(
                path,
                view=view,
                profile=profile,
                runner=cached_runner(),
                max_frames=max_frames,
                sample_every=sample_every,
                progress_callback=on_progress,
            )
    except Exception as exc:
        Path(path).unlink(missing_ok=True)
        st.error(f"Video analysis failed: {exc}")
        return {}
    finally:
        Path(path).unlink(missing_ok=True)

    progress_bar.progress(100, text="Done!")
    status.empty()
    return out


def quick_upload_mode():
    if st.session_state.get("quick_video_result"):
        st.markdown('<div class="success-banner">✅ Video analysis complete</div>', unsafe_allow_html=True)
        render_video_results_split(
            st.session_state.get("profile", {}),
            st.session_state.quick_video_result,
        )
        return

    if st.session_state.get("quick_image_result"):
        st.markdown('<div class="success-banner">✅ Image analysis complete</div>', unsafe_allow_html=True)
        r = st.session_state.quick_image_result
        render_results(
            st.session_state.get("profile", {}),
            r["ui_metrics"],
            {r["view"]: r["overlay"]},
            layout="split",
        )
        if st.button("🔄 Analyze another file", key="quick_reset_img"):
            st.session_state.quick_image_result = None
            st.session_state.quick_video_result = None
            st.rerun()
        return

    profile = profile_form("quick_", compact=True)
    st.markdown("### Quick Analyze")
    view = st.selectbox("View", list(VIEW_MAP.keys()), key="quick_view")
    col1, col2 = st.columns(2, gap="small")

    with col1:
        st.markdown('<div class="card card-compact">', unsafe_allow_html=True)
        upload = st.file_uploader("Image", type=["jpg", "jpeg", "png"], key="quick_img")
        if st.button("Analyze Image", type="primary", key="quick_go", disabled=upload is None):
            with st.spinner("Running SpinePose…"):
                bgr = bgr_from_upload(upload.getvalue())
                result = run_analysis(bgr, VIEW_MAP[view], profile, cached_runner())
            if result["keypoint_count"] == 0:
                st.error("No person detected in image.")
            else:
                st.session_state.profile = profile
                st.session_state.quick_image_result = {
                    "view": view,
                    "ui_metrics": result["ui_metrics"],
                    "overlay": result["overlay_bgr"],
                }
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="card card-compact">', unsafe_allow_html=True)
        st.session_state.video_sample_every = st.slider(
            "Pose update every N frames",
            1,
            20,
            5,
            key="vid_skip",
            help="Lower = smoother skeleton tracking, slower processing",
        )
        st.session_state.video_max_frames = st.slider(
            "Max frames (0 = full video)",
            0,
            1500,
            0,
            key="vid_frames",
            help="Use 0 to process the entire clip",
        )
        video = st.file_uploader("Video", type=["mp4", "mov", "avi"], key="quick_vid")
        if video:
            st.video(video)
        if st.button(
            "Analyze Video",
            type="primary",
            key="quick_vid_go",
            disabled=video is None,
        ):
            st.session_state.profile = profile
            out = analyze_uploaded_video(video.getvalue(), VIEW_MAP[view], profile)
            if out.get("error"):
                st.error(out["error"])
            elif out.get("output_video_path"):
                st.session_state.quick_video_result = {
                    "view": view,
                    "ui_metrics": out["ui_metrics"],
                    "overlay": out.get("last_overlay"),
                    "frame_count": out["frame_count"],
                    "inference_count": out.get("inference_count", 0),
                    "confidence_avg": out.get("confidence_avg", 0),
                    "output_video_path": out["output_video_path"],
                }
                st.rerun()
            else:
                st.error("Could not analyze video. Try a shorter clip with a visible person.")
        st.markdown("</div>", unsafe_allow_html=True)


def main():
    init_state()
    render_header()

    mode = st.sidebar.radio(
        "Navigation",
        ["Guided Scan (3 steps)", "Live Video Demo", "Quick Upload"],
        label_visibility="collapsed",
    )

    if mode == "Guided Scan (3 steps)":
        render_steps(st.session_state.step)
        if st.session_state.step == 1:
            step_profile()
        elif st.session_state.step == 2:
            step_capture()
        else:
            step_results()
    elif mode == "Live Video Demo":
        render_live_video_demo()
    else:
        quick_upload_mode()


if __name__ == "__main__":
    main()
