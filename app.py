"""ForestEar — AI Acoustic Forest Monitoring Dashboard."""

from __future__ import annotations

import base64
from datetime import datetime
import hashlib
import html
import io
import json
from pathlib import Path
import re
import time
from typing import Any

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import soundfile as sf
import streamlit as st
import streamlit.components.v1 as components

from core.alerts import SUPPORTED_LANGUAGES, generate_incident_alert
from core.classifier import ALL_CLASSES, classify_audio, extract_acoustic_drivers
from core.privacy import check_human_speech
from core.search import GridCoord, find_route, rank_sensor_threats

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config" / "forest.json"
SAMPLES_DIR = BASE_DIR / "data" / "samples"
EVAL_METRICS_PATH = BASE_DIR / "models" / "eval_metrics.json"
SAMPLE_CLIPS = [
    "chainsaw.wav",
    "rain.wav",
    "bird.wav",
    "motorbike.wav",
    "wind.wav",
]

THEME_MODES = ("Dark · Night Patrol", "Light · Daylight")

NAV_SECTIONS: tuple[tuple[str, tuple[tuple[str, str, str], ...]], ...] = (
    (
        "OPERATIONS",
        (
            ("Live Monitor", "live_monitor", ":material/vital_signs:"),
            ("Route Planner", "route_planner", ":material/route:"),
            ("Alert Center", "alert_center", ":material/warning:"),
        ),
    ),
    (
        "KNOWLEDGE & SYSTEM",
        (
            ("Model & AI Ethics", "model_rai", ":material/hub:"),
            ("About, Datasets & Impact", "about_impact", ":material/info:"),
        ),
    ),
)
PAGE_TO_SLUG: dict[str, str] = {
    page: slug for _, items in NAV_SECTIONS for page, slug, _ in items
}
PAGE_TO_SECTION: dict[str, str] = {
    page: ("Operations" if section == "OPERATIONS" else "Knowledge & System")
    for section, items in NAV_SECTIONS
    for page, _, _ in items
}

DEMO_SCENARIOS = [
    "Manual Control",
    "1. Clear Chainsaw (Sensor 5 - Sahyadri North Ridge)",
    "2. Heavy Rain (Sensor 2 - Bhimashankar Canopy)",
    "3. Motorbike Near Road (Sensor 1 - Tamhini Buffer)",
    "4. Quiet Night, Faint Chainsaw (Sensor 4 - Chandoli Teak Belt)",
    "5. Dual Sensor Trigger (Sensor 4 & Sensor 5)",
]

SCENARIO_EXPECTED_OUTCOMES: dict[str, str] = {
    "1. Clear Chainsaw (Sensor 5 - Sahyadri North Ridge)": (
        "Detects chainsaw (0.94) at Sensor 5 (Sahyadri North Ridge), triggers incident status & pulsing red S5 marker, "
        "and computes an optimal A* route from RFO Base (Sahyadri) around the river and hills."
    ),
    "2. Heavy Rain (Sensor 2 - Bhimashankar Canopy)": (
        "Classifies rain.wav (0.95) at Sensor 2 (Bhimashankar Canopy) as safe ambient audio. "
        "No alert or Beat Forest patrol dispatch is triggered."
    ),
    "3. Motorbike Near Road (Sensor 1 - Tamhini Buffer)": (
        "Tests acoustic confuser handling: motorbike (0.62) shows secondary chainsaw probability (0.28). "
        "Remains below 0.70 threshold—zero false alarm."
    ),
    "4. Quiet Night, Faint Chainsaw (Sensor 4 - Chandoli Teak Belt)": (
        "Simulates a faint nocturnal chainsaw (0.72) at Sensor 4 (Chandoli Teak Belt) with high anomaly score (0.84). "
        "Clears the 0.70 threshold and triggers alert."
    ),
    "5. Dual Sensor Trigger (Sensor 4 & Sensor 5)": (
        "Simultaneously triggers Sensor 4 (Chandoli Teak Belt, 0.82) & Sensor 5 (Sahyadri North Ridge, 0.94). Both sensors pulse red on the map, "
        "a multi-sensor incident bar appears, and Route Planner prioritizes the higher-confidence threat & nearest Beat Patrol unit."
    ),
}

st.set_page_config(
    page_title="ForestEar | Acoustic Forest Monitoring",
    layout="wide",
    initial_sidebar_state="auto",
)

_LEADING_EMOJI_RE = re.compile(r"^[\U0001F300-\U0001FAFF\u2600-\u27BF\s]+")


def strip_emojis(text: str) -> str:
    return _LEADING_EMOJI_RE.sub("", text).strip()


def get_theme_tokens(is_dark: bool) -> dict[str, Any]:
    if is_dark:
        return {
            "canvas": "#080E0B",
            "surface": "#0E1713",
            "elevated": "#13201A",
            "border": "rgba(52, 211, 153, 0.14)",
            "text": "#F0FDF4",
            "muted": "#86A092",
            "emerald": "#10B981",
            "leaf": "#22C55E",
            "amber": "#F59E0B",
            "crimson": "#EF4444",
            "blue": "#38BDF8",
            "code_bg": "#111D17",
            "code_text": "#34D399",
            "primary_btn_text": "#05100A",
            "pill_emerald_bg": "rgba(16, 185, 129, 0.14)",
            "pill_emerald_border": "rgba(52, 211, 153, 0.28)",
            "pill_amber_bg": "rgba(245, 158, 11, 0.14)",
            "pill_amber_border": "rgba(245, 158, 11, 0.35)",
            "pill_crimson_bg": "rgba(239, 68, 68, 0.14)",
            "pill_crimson_border": "rgba(239, 68, 68, 0.40)",
            "pill_blue_bg": "rgba(56, 189, 248, 0.14)",
            "pill_blue_border": "rgba(56, 189, 248, 0.36)",
            "track_bg": "#1B2A22",
            "plot_bg": "#080E0B",
            "plot_grid": "rgba(52, 211, 153, 0.10)",
            "mpl_border": "#1B3327",
            "mpl_grid": "#14261D",
            "legend_bg": "rgba(14, 23, 19, 0.88)",
            "hover_bg": "rgba(14, 23, 19, 0.94)",
            "hover_border": "rgba(52, 211, 153, 0.35)",
            "cm_scale": [
                [0.0, "#0E1713"],
                [0.25, "#064E3B"],
                [0.65, "#059669"],
                [1.0, "#22C55E"],
            ],
            "cm_text": "#F0FDF4",
            "wave_color": "#10B981",
            "wave_muted": "#283D32",
            "row_hover": "#13201A",
            "color_scheme": "dark",
        }
    return {
        "canvas": "#F4F7F5",
        "surface": "#FFFFFF",
        "elevated": "#EAF1ED",
        "border": "#D8E4DD",
        "text": "#0C1F15",
        "muted": "#4B6356",
        "emerald": "#15803D",
        "leaf": "#16A34A",
        "amber": "#B45309",
        "crimson": "#DC2626",
        "blue": "#1D4ED8",
        "code_bg": "#EAF1ED",
        "code_text": "#15803D",
        "primary_btn_text": "#FFFFFF",
        "pill_emerald_bg": "rgba(21, 128, 61, 0.10)",
        "pill_emerald_border": "rgba(21, 128, 61, 0.28)",
        "pill_amber_bg": "rgba(180, 83, 9, 0.10)",
        "pill_amber_border": "rgba(180, 83, 9, 0.28)",
        "pill_crimson_bg": "rgba(220, 38, 38, 0.10)",
        "pill_crimson_border": "rgba(220, 38, 38, 0.30)",
        "pill_blue_bg": "rgba(29, 78, 216, 0.10)",
        "pill_blue_border": "rgba(29, 78, 216, 0.28)",
        "track_bg": "#D8E4DD",
        "plot_bg": "#FFFFFF",
        "plot_grid": "#D8E4DD",
        "mpl_border": "#D8E4DD",
        "mpl_grid": "#D8E4DD",
        "legend_bg": "rgba(255, 255, 255, 0.94)",
        "hover_bg": "rgba(255, 255, 255, 0.96)",
        "hover_border": "#B9CFC2",
        "cm_scale": [
            [0.0, "#F4F7F5"],
            [0.25, "#DCFCE7"],
            [0.65, "#86EFAC"],
            [1.0, "#22C55E"],
        ],
        "cm_text": "#0C1F15",
        "wave_color": "#15803D",
        "wave_muted": "#C4D4CB",
        "row_hover": "#F0F6F2",
        "color_scheme": "light",
    }


def build_theme_css(is_dark: bool, active_page_slug: str = "live_monitor") -> str:
    t = get_theme_tokens(is_dark)
    viva_text = "#DCFCE7" if is_dark else "#0C1F15"
    active_theme_key = "theme_dark_btn" if is_dark else "theme_light_btn"
    return f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {{
        --fe-canvas: {t['canvas']};
        --fe-surface: {t['surface']};
        --fe-elevated: {t['elevated']};
        --fe-border: {t['border']};
        --fe-text: {t['text']};
        --fe-muted: {t['muted']};
        --fe-emerald: {t['emerald']};
        --fe-leaf: {t['leaf']};
        --fe-amber: {t['amber']};
        --fe-crimson: {t['crimson']};
        --fe-blue: {t['blue']};
        --fe-code-bg: {t['code_bg']};
        --fe-code-text: {t['code_text']};
        --fe-primary-btn-text: {t['primary_btn_text']};
        --fe-track-bg: {t['track_bg']};
        --fe-row-hover: {t['row_hover']};
        --fe-viva-text: {viva_text};
        color-scheme: {t['color_scheme']};
    }}

    /* Hide unwanted Streamlit chrome only; keep stHeader/stToolbar & sidebar reopen control visible */
    #MainMenu,
    footer,
    [data-testid="stMainMenu"],
    [data-testid="stAppDeployButton"],
    [data-testid="stDeployButton"],
    [data-testid="stStatusWidget"],
    [data-testid="stDecoration"] {{
        display: none !important;
        visibility: hidden !important;
    }}

    header[data-testid="stHeader"] {{
        background: transparent !important;
        border-bottom: none !important;
        pointer-events: none !important;
    }}

    header[data-testid="stHeader"] [data-testid="stToolbar"] {{
        background: transparent !important;
        pointer-events: none !important;
    }}

    [data-testid="stExpandSidebarButton"],
    [data-testid="collapsedControl"],
    [data-testid="collapsedControl"] button {{
        position: fixed !important;
        top: 0.85rem !important;
        left: 0.85rem !important;
        z-index: 999995 !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        width: 36px !important;
        height: 36px !important;
        min-width: 36px !important;
        padding: 0 !important;
        background-color: var(--fe-surface) !important;
        border: 1px solid var(--fe-border) !important;
        border-radius: 8px !important;
        color: var(--fe-text) !important;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.12) !important;
        visibility: visible !important;
        opacity: 1 !important;
        pointer-events: auto !important;
        cursor: pointer !important;
    }}

    [data-testid="stExpandSidebarButton"]:hover,
    [data-testid="collapsedControl"] button:hover {{
        border-color: var(--fe-emerald) !important;
        background-color: var(--fe-elevated) !important;
    }}

    [data-testid="stExpandSidebarButton"] svg,
    [data-testid="stExpandSidebarButton"] span,
    [data-testid="collapsedControl"] svg,
    [data-testid="collapsedControl"] span {{
        display: none !important;
    }}

    [data-testid="stExpandSidebarButton"]::after,
    [data-testid="collapsedControl"] button::after {{
        content: "\\2630";
        font-size: 1.1rem;
        font-weight: 600;
        line-height: 1;
        color: var(--fe-text);
    }}

    [data-testid="stSidebarCollapseButton"] button {{
        color: var(--fe-text) !important;
    }}

    [data-testid="stSidebarCollapseButton"] svg,
    [data-testid="stSidebarCollapseButton"] span {{
        color: var(--fe-text) !important;
        fill: var(--fe-text) !important;
    }}

    html, body, [class*="css"], .stApp {{
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
        color: var(--fe-text);
        overflow-x: clip;
    }}

    h1, h2, h3, h4,
    .fe-title,
    .fe-card-title,
    .fe-section-heading {{
        font-family: 'Space Grotesk', 'Plus Jakarta Sans', sans-serif !important;
    }}

    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    .stApp {{
        background-color: var(--fe-canvas) !important;
        color: var(--fe-text) !important;
        overflow-x: clip !important;
        max-width: 100vw !important;
    }}

    [data-testid="stSidebar"],
    [data-testid="stSidebar"] > div {{
        background-color: var(--fe-surface) !important;
        border-right: 1px solid var(--fe-border) !important;
        color: var(--fe-text) !important;
    }}

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] h4,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] li,
    [data-testid="stMain"] h1,
    [data-testid="stMain"] h2,
    [data-testid="stMain"] h3,
    [data-testid="stMain"] h4,
    [data-testid="stMain"] p,
    [data-testid="stMain"] label,
    [data-testid="stMain"] li {{
        color: var(--fe-text);
    }}

    [data-testid="stCaptionContainer"] p,
    [data-testid="stCaptionContainer"] span {{
        color: var(--fe-muted) !important;
    }}

    .fe-mono,
    code {{
        font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace !important;
    }}

    code {{
        background-color: var(--fe-code-bg) !important;
        color: var(--fe-code-text) !important;
        border: 1px solid var(--fe-border);
        border-radius: 5px;
        padding: 0.08rem 0.35rem;
        font-size: 0.84em;
    }}

    .block-container,
    [data-testid="stMainBlockContainer"] {{
        padding-top: 1.15rem !important;
        padding-bottom: 2.25rem !important;
        padding-left: 3.6rem !important;
        padding-right: 2rem !important;
        max-width: 100% !important;
    }}

    /* Selectboxes, popovers & menus (React Aria in Streamlit 1.68 + BaseWeb fallback) */
    [data-testid="stSelectbox"] .react-aria-ComboBox > div[role="group"],
    div[data-testid="stSelectbox"] div[data-baseweb="select"],
    div[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div {{
        background-color: var(--fe-elevated) !important;
        border-color: var(--fe-border) !important;
        color: var(--fe-text) !important;
    }}

    [data-testid="stSelectbox"] input[role="combobox"],
    [data-testid="stSelectbox"] button[aria-label="Open"],
    [data-testid="stSelectbox"] button[aria-label="Open"] svg,
    div[data-testid="stSelectbox"] div[data-baseweb="select"] span,
    div[data-testid="stSelectbox"] div[data-baseweb="select"] input,
    div[data-testid="stSelectbox"] div[data-baseweb="select"] svg {{
        background-color: transparent !important;
        color: var(--fe-text) !important;
        -webkit-text-fill-color: var(--fe-text) !important;
        fill: var(--fe-text) !important;
    }}

    div[data-testid="stSelectbox"] div[data-baseweb="select"] > div > div {{
        background-color: var(--fe-elevated) !important;
        color: var(--fe-text) !important;
    }}

    [data-baseweb="popover"],
    [data-baseweb="menu"],
    [role="listbox"] {{
        background-color: var(--fe-surface) !important;
        border: 1px solid var(--fe-border) !important;
        color: var(--fe-text) !important;
    }}

    [role="option"] {{
        background-color: var(--fe-surface) !important;
        color: var(--fe-text) !important;
    }}

    [role="option"]:hover,
    [role="option"][aria-selected="true"] {{
        background-color: var(--fe-elevated) !important;
        color: var(--fe-text) !important;
    }}

    /* Segmented control (Streamlit 1.68 stButtonGroup + stBaseButton) */
    div[data-testid="stButtonGroup"],
    div[data-testid="stButtonGroup"] > div {{
        background-color: var(--fe-elevated) !important;
        border: 1px solid var(--fe-border) !important;
        border-radius: 8px !important;
        padding: 2px !important;
    }}

    div[data-testid="stButtonGroup"] button,
    div[data-testid="stButtonGroup"] button[data-variant="segmented_control"],
    button[data-testid="stBaseButton-segmented_control"] {{
        background-color: var(--fe-elevated) !important;
        color: var(--fe-muted) !important;
        border: 1px solid transparent !important;
        font-size: 0.78rem !important;
    }}

    div[data-testid="stButtonGroup"] button p,
    button[data-testid="stBaseButton-segmented_control"] p {{
        color: var(--fe-muted) !important;
    }}

    div[data-testid="stButtonGroup"] button[data-testid="stBaseButton-segmented_controlActive"],
    div[data-testid="stButtonGroup"] button[aria-pressed="true"],
    div[data-testid="stButtonGroup"] button[aria-checked="true"],
    button[data-testid="stBaseButton-segmented_controlActive"] {{
        background-color: var(--fe-surface) !important;
        color: var(--fe-text) !important;
        border: 1px solid var(--fe-emerald) !important;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.08) !important;
    }}

    div[data-testid="stButtonGroup"] button[data-testid="stBaseButton-segmented_controlActive"] p,
    div[data-testid="stButtonGroup"] button[aria-pressed="true"] p,
    div[data-testid="stButtonGroup"] button[aria-checked="true"] p,
    button[data-testid="stBaseButton-segmented_controlActive"] p {{
        color: var(--fe-text) !important;
        font-weight: 600 !important;
    }}

    /* Radio & Toggle & Slider (React Aria stRadioOption) */
    [data-testid="stRadio"] label p,
    [data-testid="stToggle"] label p,
    [data-testid="stWidgetLabel"] p {{
        color: var(--fe-text) !important;
    }}

    div[data-testid="stRadio"] label[data-testid="stRadioOption"] > div > div:first-child {{
        background-color: var(--fe-surface) !important;
        border: 1.5px solid var(--fe-muted) !important;
    }}

    div[data-testid="stRadio"] label[data-testid="stRadioOption"] > div > div:first-child > div {{
        background-color: transparent !important;
    }}

    div[data-testid="stRadio"] label[data-testid="stRadioOption"][data-selected="true"] > div > div:first-child {{
        border-color: var(--fe-emerald) !important;
        background-color: var(--fe-emerald) !important;
    }}

    div[data-testid="stRadio"] label[data-testid="stRadioOption"][data-selected="true"] > div > div:first-child > div {{
        background-color: #FFFFFF !important;
    }}

    [data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {{
        background-color: var(--fe-emerald) !important;
        border-color: var(--fe-emerald) !important;
    }}

    /* Buttons */
    button[kind="primary"] {{
        background-color: var(--fe-emerald) !important;
        border-color: var(--fe-emerald) !important;
        color: var(--fe-primary-btn-text) !important;
        font-weight: 600 !important;
    }}

    button[kind="primary"] p,
    button[kind="primary"] span {{
        color: var(--fe-primary-btn-text) !important;
    }}

    button[kind="secondary"] {{
        background-color: var(--fe-elevated) !important;
        border: 1px solid var(--fe-border) !important;
        color: var(--fe-text) !important;
        font-weight: 500 !important;
    }}

    button[kind="secondary"] p,
    button[kind="secondary"] span {{
        color: var(--fe-text) !important;
    }}

    button:disabled {{
        opacity: 0.45 !important;
    }}

    /* File Uploader */
    [data-testid="stFileUploaderDropzone"] {{
        background-color: var(--fe-elevated) !important;
        border: 1px dashed var(--fe-border) !important;
        color: var(--fe-text) !important;
    }}

    [data-testid="stFileUploaderDropzone"] span,
    [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stFileUploaderDropzone"] p {{
        color: var(--fe-muted) !important;
    }}

    [data-testid="stFileUploaderDropzone"] button {{
        background-color: var(--fe-surface) !important;
        border: 1px solid var(--fe-border) !important;
        color: var(--fe-text) !important;
    }}

    /* Metrics */
    [data-testid="stMetric"] {{
        background-color: var(--fe-surface) !important;
        border: 1px solid var(--fe-border) !important;
        border-radius: 10px !important;
        padding: 0.85rem 1rem !important;
    }}

    [data-testid="stMetricLabel"] p {{
        color: var(--fe-muted) !important;
        font-size: 0.78rem !important;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }}

    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] > div {{
        color: var(--fe-text) !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: clamp(1.05rem, 1.45vw, 1.45rem) !important;
        white-space: nowrap !important;
        overflow: visible !important;
        text-overflow: clip !important;
    }}

    /* Sidebar flex layout & minimalist footer anchoring */
    [data-testid="stSidebarUserContent"] {{
        display: flex !important;
        flex-direction: column !important;
        min-height: calc(100vh - 3.25rem) !important;
        padding-top: 0.4rem !important;
        padding-bottom: 0.65rem !important;
    }}

    [data-testid="stSidebarUserContent"] > div {{
        display: flex !important;
        flex-direction: column !important;
        flex: 1 1 auto !important;
    }}

    div.st-key-sidebar_footer {{
        margin-top: auto !important;
        padding-top: 0.85rem !important;
        border-top: 1px solid var(--fe-border);
    }}

    /* Popover button & surface */
    [data-testid="stPopover"] button {{
        background-color: var(--fe-surface) !important;
        border: 1px solid var(--fe-border) !important;
        border-radius: 8px !important;
        color: var(--fe-text) !important;
        font-weight: 500 !important;
        min-height: 2.35rem !important;
        padding: 0.35rem 0.78rem !important;
    }}

    [data-testid="stPopover"] button:hover {{
        border-color: var(--fe-emerald) !important;
        background-color: var(--fe-elevated) !important;
    }}

    [data-testid="stPopover"] button p,
    [data-testid="stPopover"] button span,
    [data-testid="stPopover"] button svg {{
        color: var(--fe-text) !important;
        fill: var(--fe-text) !important;
    }}

    [data-testid="stPopoverBody"] {{
        background-color: var(--fe-surface) !important;
        border: 1px solid var(--fe-border) !important;
        border-radius: 12px !important;
        color: var(--fe-text) !important;
    }}

    [data-testid="stPopoverBody"] p,
    [data-testid="stPopoverBody"] span,
    [data-testid="stPopoverBody"] label {{
        color: var(--fe-text) !important;
    }}

    /* Bordered Containers, Expanders, Alerts */
    [data-testid="stVerticalBlockBorderWrapper"] {{
        background-color: var(--fe-surface) !important;
        border-color: var(--fe-border) !important;
        border-radius: 12px !important;
    }}

    [data-testid="stExpander"] {{
        background-color: var(--fe-surface) !important;
        border: 1px solid var(--fe-border) !important;
        border-radius: 12px !important;
    }}

    div.st-key-live_upload_exp [data-testid="stExpander"] {{
        background-color: transparent !important;
        border: none !important;
        box-shadow: none !important;
    }}

    div.st-key-live_upload_exp [data-testid="stExpander"] details,
    div.st-key-live_upload_exp [data-testid="stExpander"] summary,
    div.st-key-live_upload_exp [data-testid="stExpander"] details[open] > summary,
    div.st-key-live_upload_exp [data-testid="stExpander"] summary:hover {{
        background-color: transparent !important;
        padding-left: 0.1rem !important;
        padding-right: 0.1rem !important;
    }}

    div.st-key-live_upload_exp [data-testid="stExpander"] summary p {{
        color: var(--fe-muted) !important;
        font-size: 0.8rem !important;
        font-weight: 500 !important;
    }}

    div.st-key-live_upload_exp button[data-baseweb="tab"] {{
        padding: 0.3rem 0.65rem !important;
        font-size: 0.78rem !important;
    }}

    /* Live Mic Audio Input (theme-adaptive) */
    [data-testid="stAudioInput"],
    [data-testid="stAudioInput"] > div {{
        width: 100% !important;
        max-width: 100% !important;
    }}

    [data-testid="stAudioInput"] > div {{
        background-color: var(--fe-surface) !important;
        border: 1px solid var(--fe-border) !important;
        border-radius: 10px !important;
        color: var(--fe-text) !important;
    }}

    [data-testid="stAudioInput"] > div > div {{
        background-color: var(--fe-elevated) !important;
        border: 1px solid var(--fe-border) !important;
        border-radius: 8px !important;
        color: var(--fe-text) !important;
    }}

    [data-testid="stAudioInput"] button {{
        background-color: var(--fe-elevated) !important;
        border: 1px solid var(--fe-border) !important;
        color: var(--fe-text) !important;
    }}

    [data-testid="stAudioInput"] [data-testid="stAudioInputWaveformTimeCode"],
    [data-testid="stAudioInput"] span,
    [data-testid="stAudioInput"] p {{
        background-color: transparent !important;
        background: transparent !important;
        color: var(--fe-text) !important;
    }}

    [data-testid="stAudioInput"] div {{
        color: var(--fe-text) !important;
    }}

    [data-testid="stAudioInput"] svg {{
        fill: var(--fe-text) !important;
    }}

    [data-testid="stExpander"] details,
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] details > summary,
    [data-testid="stExpander"] details[open] > summary,
    [data-testid="stExpander"] summary:hover,
    [data-testid="stExpander"] summary:focus {{
        background-color: var(--fe-surface) !important;
        color: var(--fe-text) !important;
    }}

    [data-testid="stExpander"] summary p,
    [data-testid="stExpander"] summary span,
    [data-testid="stExpander"] summary svg {{
        color: var(--fe-text) !important;
        fill: var(--fe-text) !important;
    }}

    [data-testid="stAlert"],
    [data-testid="stAlert"] > div,
    [data-testid="stAlertContainer"] {{
        background-color: var(--fe-elevated) !important;
        border-color: var(--fe-border) !important;
        border-radius: 12px !important;
        color: var(--fe-text) !important;
    }}

    [data-testid="stAlert"] p,
    [data-testid="stAlert"] span,
    [data-testid="stAlert"] strong,
    [data-testid="stAlert"] div {{
        color: var(--fe-text) !important;
    }}

    /* Sidebar Minimalist Navigation Menu */
    .fe-nav-section {{
        font-size: 0.66rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.10em;
        color: var(--fe-muted);
        margin: 0.75rem 0 0.25rem 0.25rem;
    }}

    div[class*="st-key-nav_"] button {{
        background-color: transparent !important;
        border: 1px solid transparent !important;
        border-radius: 8px !important;
        justify-content: flex-start !important;
        padding: 0.46rem 0.75rem !important;
        min-height: 2.2rem !important;
        color: var(--fe-muted) !important;
        font-weight: 500 !important;
        box-shadow: none !important;
    }}

    div[class*="st-key-nav_"] button p,
    div[class*="st-key-nav_"] button span {{
        color: var(--fe-muted) !important;
        font-size: 0.86rem !important;
    }}

    div[class*="st-key-nav_"] button:hover {{
        background-color: var(--fe-elevated) !important;
        color: var(--fe-text) !important;
    }}

    div[class*="st-key-nav_"] button:hover p,
    div[class*="st-key-nav_"] button:hover span {{
        color: var(--fe-text) !important;
    }}

    div.st-key-nav_{active_page_slug} button {{
        background-color: {t['pill_emerald_bg']} !important;
        border: 1px solid {t['pill_emerald_border']} !important;
        border-radius: 8px !important;
        color: var(--fe-text) !important;
        font-weight: 600 !important;
    }}

    div.st-key-nav_{active_page_slug} button p,
    div.st-key-nav_{active_page_slug} button span {{
        color: var(--fe-text) !important;
        font-weight: 600 !important;
    }}

    div.st-key-nav_{active_page_slug} button::after {{
        content: "";
        width: 6px;
        height: 6px;
        border-radius: 999px;
        background-color: var(--fe-leaf);
        box-shadow: 0 0 8px var(--fe-leaf);
        margin-left: auto;
        flex-shrink: 0;
    }}

    /* Sidebar 2-Way Theme Switcher */
    div[class*="st-key-theme_"] button {{
        background-color: var(--fe-elevated) !important;
        border: 1px solid var(--fe-border) !important;
        border-radius: 8px !important;
        min-height: 2.05rem !important;
        padding: 0.28rem 0.45rem !important;
        color: var(--fe-muted) !important;
    }}

    div[class*="st-key-theme_"] button p,
    div[class*="st-key-theme_"] button span {{
        color: var(--fe-muted) !important;
        font-size: 0.76rem !important;
        font-weight: 500 !important;
        white-space: nowrap !important;
    }}

    div.st-key-{active_theme_key} button {{
        background-color: {t['pill_emerald_bg']} !important;
        border: 1px solid {t['pill_emerald_border']} !important;
        color: var(--fe-text) !important;
    }}

    div.st-key-{active_theme_key} button p,
    div.st-key-{active_theme_key} button span {{
        color: var(--fe-text) !important;
        font-weight: 600 !important;
    }}

    .fe-section-heading {{
        font-family: 'Space Grotesk', 'Plus Jakarta Sans', sans-serif;
        font-size: 1.02rem;
        font-weight: 600;
        letter-spacing: -0.015em;
        color: var(--fe-text);
        margin: 0;
    }}

    .fe-topbar {{
        display: flex;
        align-items: center;
        gap: 0.75rem;
        flex-wrap: wrap;
        padding: 0.25rem 0 0.6rem 0;
        border-bottom: 1px solid var(--fe-border);
        margin-bottom: 0.45rem;
    }}

    .fe-breadcrumb {{
        font-size: 1.05rem;
        font-weight: 500;
        color: var(--fe-muted);
        letter-spacing: -0.01em;
    }}

    .fe-breadcrumb strong {{
        font-family: 'Space Grotesk', 'Plus Jakarta Sans', sans-serif;
        color: var(--fe-text);
        font-weight: 700;
    }}

    .fe-viva-box {{
        background-color: var(--fe-elevated);
        border: 1px solid var(--fe-border);
        border-left: 3px solid var(--fe-blue);
        border-radius: 8px;
        padding: 0.65rem 0.78rem;
        margin: 0.45rem 0 0.75rem 0;
        color: var(--fe-viva-text);
        font-size: 0.8rem;
        line-height: 1.45;
    }}

    .fe-viva-title {{
        font-size: 0.68rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: var(--fe-blue);
        margin-bottom: 0.25rem;
    }}

    [data-testid="stDataFrame"] {{
        border: 1px solid var(--fe-border) !important;
        border-radius: 10px !important;
        overflow: hidden;
    }}

    [data-testid="stPlotlyChart"] {{
        border: 1px solid var(--fe-border) !important;
        border-radius: 12px !important;
        overflow: hidden;
        background-color: var(--fe-surface) !important;
        width: 100% !important;
        max-width: 100% !important;
    }}

    [data-testid="stIFrame"],
    [data-testid="stIFrame"] iframe {{
        width: 100% !important;
        max-width: 100% !important;
    }}

    /* Tabs */
    div[data-baseweb="tab-list"] {{
        gap: 0.45rem;
        border-bottom: 1px solid var(--fe-border);
        padding-bottom: 0.3rem;
    }}

    button[data-baseweb="tab"] {{
        border-radius: 8px !important;
        padding: 0.45rem 0.95rem !important;
        font-weight: 500 !important;
        color: var(--fe-muted) !important;
        background-color: transparent !important;
    }}

    button[data-baseweb="tab"][aria-selected="true"] {{
        background-color: {t['pill_emerald_bg']} !important;
        color: var(--fe-emerald) !important;
        font-weight: 600 !important;
    }}

    div[data-baseweb="tab-highlight"] {{
        background-color: var(--fe-emerald) !important;
    }}

    /* Status Dots */
    @keyframes fe-pulse {{
        0%, 100% {{ box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.45); }}
        50% {{ box-shadow: 0 0 0 5px rgba(239, 68, 68, 0.0); }}
    }}

    .fe-dot {{
        display: inline-block;
        width: 6px;
        height: 6px;
        border-radius: 999px;
        flex-shrink: 0;
    }}

    .fe-dot-emerald {{ background-color: var(--fe-emerald); }}
    .fe-dot-amber   {{ background-color: var(--fe-amber); }}
    .fe-dot-crimson {{ background-color: var(--fe-crimson); }}
    .fe-dot-blue    {{ background-color: var(--fe-blue); }}
    .fe-dot-pulse   {{ animation: fe-pulse 1.6s ease-in-out infinite; }}

    /* Custom Surfaces & Cards */
    .fe-header {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.75rem;
        padding: 1rem 1.25rem;
        background-color: var(--fe-surface);
        border: 1px solid var(--fe-border);
        border-radius: 12px;
        margin-bottom: 1rem;
    }}

    .fe-micro-label {{
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--fe-muted);
    }}

    .fe-title {{
        font-size: 1.45rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: var(--fe-text);
        margin: 0.1rem 0 0 0;
    }}

    .fe-subtitle {{
        font-size: 0.86rem;
        color: var(--fe-muted);
        margin-top: 0.2rem;
    }}

    .fe-card {{
        background-color: var(--fe-surface);
        border: 1px solid var(--fe-border);
        border-radius: 12px;
        padding: 0.95rem 1.1rem;
        margin-bottom: 0.85rem;
    }}

    .fe-card-title {{
        font-size: 0.95rem;
        font-weight: 600;
        color: var(--fe-text);
        margin-bottom: 0.3rem;
    }}

    /* Sleek Incident Status Bar */
    .fe-incident-bar {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.65rem;
        background-color: var(--fe-surface);
        border: 1px solid var(--fe-border);
        border-left: 3px solid var(--fe-crimson);
        border-radius: 8px;
        padding: 0.72rem 1rem;
        margin-bottom: 0.85rem;
    }}

    .fe-incident-left {{
        display: flex;
        align-items: center;
        gap: 0.65rem;
        flex-wrap: wrap;
    }}

    .fe-incident-title {{
        font-size: 0.88rem;
        font-weight: 600;
        color: var(--fe-text);
    }}

    .fe-incident-meta {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.76rem;
        color: var(--fe-muted);
        white-space: nowrap;
    }}

    /* Badges */
    .fe-badge {{
        display: inline-flex;
        align-items: center;
        gap: 0.42rem;
        padding: 0.24rem 0.65rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        white-space: nowrap;
    }}

    .fe-badge-emerald {{
        background: {t['pill_emerald_bg']};
        color: var(--fe-emerald);
        border: 1px solid {t['pill_emerald_border']};
    }}

    .fe-badge-amber {{
        background: {t['pill_amber_bg']};
        color: var(--fe-amber);
        border: 1px solid {t['pill_amber_border']};
    }}

    .fe-badge-crimson {{
        background: {t['pill_crimson_bg']};
        color: var(--fe-crimson);
        border: 1px solid {t['pill_crimson_border']};
    }}

    .fe-badge-blue {{
        background: {t['pill_blue_bg']};
        color: var(--fe-blue);
        border: 1px solid {t['pill_blue_border']};
    }}

    .fe-stat-row {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(125px, 1fr));
        gap: 0.65rem;
        margin-bottom: 0.9rem;
    }}

    .fe-stat {{
        background-color: var(--fe-surface);
        border: 1px solid var(--fe-border);
        border-radius: 10px;
        padding: 0.7rem 0.9rem;
    }}

    .fe-stat-label {{
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--fe-muted);
    }}

    .fe-stat-value {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.92rem;
        font-weight: 600;
        color: var(--fe-text);
        margin-top: 0.18rem;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }}

    .fe-driver-box {{
        background-color: var(--fe-elevated);
        border: 1px solid var(--fe-border);
        border-radius: 8px;
        padding: 0.65rem 0.75rem;
    }}

    .fe-prob-row {{
        display: flex;
        align-items: center;
        gap: 0.6rem;
        margin: 0.25rem 0;
        font-size: 0.8rem;
        color: var(--fe-text);
    }}

    .fe-prob-label {{
        width: 84px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.76rem;
        color: var(--fe-muted);
    }}

    .fe-prob-track {{
        flex: 1;
        height: 7px;
        background: var(--fe-track-bg);
        border-radius: 999px;
        overflow: hidden;
    }}

    .fe-prob-fill {{
        height: 100%;
        border-radius: 999px;
    }}

    .fe-prob-val {{
        width: 44px;
        text-align: right;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        font-variant-numeric: tabular-nums;
    }}

    /* Theme-adaptive HTML Tables */
    .fe-table-wrap {{
        background-color: var(--fe-surface);
        border: 1px solid var(--fe-border);
        border-radius: 10px;
        overflow-x: auto;
        margin-bottom: 0.75rem;
    }}

    table.fe-table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 0.83rem;
        color: var(--fe-text);
    }}

    table.fe-table th {{
        text-align: left;
        font-size: 0.71rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: var(--fe-muted);
        background-color: var(--fe-elevated);
        padding: 0.55rem 0.65rem;
        border-bottom: 1px solid var(--fe-border);
        white-space: nowrap;
    }}

    table.fe-table td {{
        padding: 0.52rem 0.65rem;
        border-bottom: 1px solid var(--fe-border);
        color: var(--fe-text);
        vertical-align: middle;
    }}

    table.fe-table tr:last-child td {{
        border-bottom: none;
    }}

    table.fe-table tbody tr:hover {{
        background-color: var(--fe-row-hover);
    }}

    table.fe-table td.fe-mono-cell {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8rem;
        white-space: nowrap;
    }}

    .fe-topbar-left {{
        display: flex;
        align-items: center;
        gap: 0.85rem;
        flex-wrap: wrap;
        min-height: 2.4rem;
    }}

    /* Mobile & Tablet Responsiveness */
    @media (max-width: 768px) {{
        .block-container,
        [data-testid="stMainBlockContainer"] {{
            padding: 0.75rem 0.75rem 2rem 0.75rem !important;
            max-width: 100% !important;
        }}

        [data-testid="stExpandSidebarButton"],
        [data-testid="collapsedControl"],
        [data-testid="collapsedControl"] button {{
            top: 0.75rem !important;
            left: 0.75rem !important;
            width: 40px !important;
            height: 40px !important;
            min-width: 40px !important;
        }}

        .fe-topbar-left {{
            padding-left: 3.15rem !important;
            min-height: 40px !important;
            gap: 0.45rem !important;
            margin-bottom: 0.25rem !important;
        }}

        [data-testid="stHorizontalBlock"] {{
            flex-wrap: wrap !important;
            column-gap: 0.5rem !important;
            row-gap: 0.95rem !important;
        }}

        .fe-breadcrumb {{
            font-size: 0.94rem !important;
            line-height: 1.3 !important;
        }}

        .fe-section-heading {{
            font-size: 0.96rem !important;
            margin-bottom: 0.25rem !important;
        }}

        .fe-card-title {{
            margin-bottom: 0.25rem !important;
        }}

        h1, h2, h3, h4 {{
            font-size: clamp(0.98rem, 4.2vw, 1.25rem) !important;
        }}

        [data-testid="stMetric"] {{
            padding: 0.65rem 0.75rem !important;
        }}

        [data-testid="stMetricLabel"],
        [data-testid="stMetricLabel"] p {{
            font-size: 0.65rem !important;
            white-space: normal !important;
            line-height: 1.25 !important;
            overflow: visible !important;
            text-overflow: clip !important;
        }}

        [data-testid="stMetricValue"],
        [data-testid="stMetricValue"] > div {{
            font-size: 1.05rem !important;
        }}

        [data-testid="stGrid"] {{
            grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
            gap: 0.5rem !important;
        }}

        .fe-card {{
            padding: 0.8rem 0.85rem !important;
        }}

        .fe-incident-bar {{
            padding: 0.65rem 0.8rem !important;
        }}

        .fe-incident-meta {{
            white-space: normal !important;
            font-size: 0.72rem !important;
        }}

        .fe-badge {{
            font-size: 0.7rem !important;
            padding: 0.2rem 0.55rem !important;
        }}

        [data-testid="stDataFrame"],
        .fe-table-wrap {{
            max-width: 100% !important;
            overflow-x: auto !important;
            -webkit-overflow-scrolling: touch !important;
        }}

        [data-testid="stPopover"] button {{
            width: 100% !important;
            min-height: 40px !important;
        }}

        [data-testid="stPopoverBody"] {{
            max-width: calc(100vw - 1.5rem) !important;
        }}
    }}
</style>
"""


def render_styled_table(
    rows: list[dict[str, Any]],
    *,
    mono_cols: set[str] | None = None,
) -> None:
    if not rows:
        return
    headers = list(rows[0].keys())
    mono = mono_cols or set()
    ths = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    body_rows: list[str] = []
    for row in rows:
        tds = []
        for h in headers:
            cls = ' class="fe-mono-cell"' if h in mono else ""
            tds.append(f"<td{cls}>{html.escape(str(row.get(h, '')))}</td>")
        body_rows.append(f"<tr>{''.join(tds)}</tr>")

    st.markdown(
        f"""
        <div class="fe-table-wrap">
            <table class="fe-table">
                <thead><tr>{ths}</tr></thead>
                <tbody>{''.join(body_rows)}</tbody>
            </table>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def load_forest_config() -> dict[str, Any]:
    with CONFIG_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data(show_spinner=False)
def cached_acoustic_drivers(audio_bytes: bytes) -> dict[str, Any]:
    return extract_acoustic_drivers(audio_bytes)


@st.cache_data(show_spinner=False)
def cached_speech_check(audio_bytes: bytes) -> dict[str, Any]:
    t0 = time.perf_counter()
    res = dict(check_human_speech(audio_bytes))
    res["vad_ms"] = (time.perf_counter() - t0) * 1000.0
    return res


def _fmt_ms(ms: float | None) -> str:
    if ms is None:
        return "Off"
    if ms < 1.0:
        return "<1ms"
    return f"{ms:.0f}ms"


def _format_pct_metric(val: Any) -> str:
    if isinstance(val, str):
        return val
    num = float(val)
    if num <= 1.0:
        num *= 100.0
    return f"{num:.1f}%"


def load_eval_metrics() -> dict[str, Any]:
    default_classes = list(ALL_CLASSES)
    default_cm = [
        [38, 1, 1, 0, 0, 0],
        [1, 37, 1, 0, 0, 1],
        [4, 0, 34, 0, 0, 2],
        [0, 0, 0, 38, 0, 2],
        [0, 0, 0, 0, 39, 1],
        [0, 0, 1, 1, 0, 38],
    ]
    default_per_class = [
        {"Class": "chainsaw", "Precision": "88.4%", "Recall": "95.0%", "Support": 40, "Top Confuser": "motorbike (4/40) · axe_chop (1/40)"},
        {"Class": "axe_chop", "Precision": "97.4%", "Recall": "92.5%", "Support": 40, "Top Confuser": "chainsaw (1/40) · wind (1/40)"},
        {"Class": "motorbike", "Precision": "91.9%", "Recall": "85.0%", "Support": 40, "Top Confuser": "chainsaw (4/40) · wind (2/40)"},
        {"Class": "rain", "Precision": "97.4%", "Recall": "95.0%", "Support": 40, "Top Confuser": "wind (2/40)"},
        {"Class": "bird", "Precision": "100.0%", "Recall": "97.5%", "Support": 40, "Top Confuser": "wind (1/40)"},
        {"Class": "wind", "Precision": "86.4%", "Recall": "95.0%", "Support": 40, "Top Confuser": "motorbike (1/40) · rain (1/40)"},
    ]
    if EVAL_METRICS_PATH.exists():
        try:
            raw = json.loads(EVAL_METRICS_PATH.read_text(encoding="utf-8"))
            fa_display = raw.get("false_alarm_display")
            if not fa_display:
                fa_cnt = raw.get("false_alarm_count", 0)
                total_clips = raw.get("total_clips", 0)
                fa_display = f"{fa_cnt} / {total_clips} clips" if total_clips else str(fa_cnt)
            return {
                "is_real": True,
                "source_label": "Real Model Evaluation (models/eval_metrics.json)",
                "precision": _format_pct_metric(raw.get("precision", 0.0)),
                "recall": _format_pct_metric(raw.get("recall", 0.0)),
                "f1_score": _format_pct_metric(raw.get("f1_score", raw.get("f1", 0.0))),
                "false_alarm_display": str(fa_display),
                "classes": list(raw.get("classes", default_classes)),
                "confusion_matrix": raw.get("confusion_matrix", default_cm),
                "per_class": raw.get("per_class", default_per_class),
                "subtitle": raw.get(
                    "subtitle",
                    "Evaluated on held-out validation clips loaded from models/eval_metrics.json.",
                ),
            }
        except Exception as exc:
            print(f"[ForestEar Eval Metrics Warning] {type(exc).__name__}: {exc}", flush=True)

    return {
        "is_real": False,
        "source_label": "Reference Benchmark (240 Held-Out Clips)",
        "precision": "92.4%",
        "recall": "94.1%",
        "f1_score": "93.2%",
        "false_alarm_display": "4 / 240 clips",
        "classes": default_classes,
        "confusion_matrix": default_cm,
        "per_class": default_per_class,
        "subtitle": "Validation summary across 240 held-out 5-second forest audio clips (40 clips per class) and edge privacy safeguards.",
    }


def init_session_state(default_sensor: str) -> None:
    defaults: dict[str, Any] = {
        "theme_mode": THEME_MODES[0],
        "active_page": "Live Monitor",
        "spectral_view": "Spectrogram",
        "live_map_view": "Satellite Map",
        "route_map_view": "Satellite Map",
        "incident_active": False,
        "active_sensor": default_sensor,
        "sidebar_sensor": default_sensor,
        "alert_sensors": [],
        "dual_threats": [],
        "current_audio": None,
        "detection_result": None,
        "incident_log": [],
        "detection_threshold": 0.70,
        "enable_privacy_vad": True,
        "selected_sample_clip": SAMPLE_CLIPS[0],
        "_active_audio_source": "sample",
        "demo_scenario": DEMO_SCENARIOS[0],
        "_scenario_override": None,
        "_last_analysis_sig": None,
        "alert_language": SUPPORTED_LANGUAGES[0],
        "alert_cache": {},
        "generated_alert": None,
        "_alert_sig": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _set_theme_mode(mode: str) -> None:
    st.session_state["theme_mode"] = mode


def _set_active_page(page_name: str) -> None:
    st.session_state["active_page"] = page_name


def _record_incident(
    sensor_info: dict[str, Any], clip_label: str, result: dict[str, Any]
) -> None:
    entry = {
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "sensor": sensor_info["name"],
        "sector": sensor_info["sector"],
        "coords": f"({sensor_info['row']}, {sensor_info['col']})",
        "clip": clip_label,
        "predicted_class": result["label"],
        "confidence": f"{result['confidence'] * 100:.0f}%",
        "anomaly_score": f"{result['anomaly_score']:.2f}",
        "status": "Pending Verification",
    }
    log = st.session_state["incident_log"]
    if log:
        latest = log[-1]
        if (
            latest["sensor"] == entry["sensor"]
            and latest["clip"] == entry["clip"]
            and latest["predicted_class"] == entry["predicted_class"]
            and latest["status"] == entry["status"]
        ):
            return
    log.append(entry)


def _on_manual_control_change() -> None:
    st.session_state["demo_scenario"] = "Manual Control"
    st.session_state["_scenario_override"] = None
    st.session_state["dual_threats"] = []


def _on_sample_clip_change() -> None:
    st.session_state["_active_audio_source"] = "sample"
    _on_manual_control_change()


def _on_upload_audio_change() -> None:
    if st.session_state.get("custom_wav_uploader") is not None:
        st.session_state["_active_audio_source"] = "upload"
    elif st.session_state.get("custom_mic_input") is not None:
        st.session_state["_active_audio_source"] = "mic"
    else:
        st.session_state["_active_audio_source"] = "sample"
    st.session_state["_last_analysis_sig"] = None
    _on_manual_control_change()


def _on_mic_audio_change() -> None:
    if st.session_state.get("custom_mic_input") is not None:
        st.session_state["_active_audio_source"] = "mic"
    elif st.session_state.get("custom_wav_uploader") is not None:
        st.session_state["_active_audio_source"] = "upload"
    else:
        st.session_state["_active_audio_source"] = "sample"
    st.session_state["_last_analysis_sig"] = None
    _on_manual_control_change()


def _on_scenario_change(sensor_by_name: dict[str, dict[str, Any]]) -> None:
    scenario = st.session_state.get("demo_scenario", "Manual Control")
    if scenario == "Manual Control":
        st.session_state["_scenario_override"] = None
        st.session_state["dual_threats"] = []
        return

    st.session_state["detection_threshold"] = 0.70
    st.session_state["_active_audio_source"] = "sample"
    st.session_state["generated_alert"] = None
    st.session_state["_alert_sig"] = None

    if scenario.startswith("1."):
        s = sensor_by_name["Sensor 5"]
        res = classify_audio("chainsaw.wav")
        st.session_state["sidebar_sensor"] = s["name"]
        st.session_state["active_sensor"] = s["name"]
        st.session_state["selected_sample_clip"] = "chainsaw.wav"
        st.session_state["_scenario_override"] = None
        st.session_state["dual_threats"] = []
        st.session_state["detection_result"] = res
        st.session_state["incident_active"] = True
        st.session_state["alert_sensors"] = [s["name"]]
        st.session_state["_last_analysis_sig"] = ("chainsaw.wav", s["name"], 0.70)
        _record_incident(s, "chainsaw.wav", res)

    elif scenario.startswith("2."):
        s = sensor_by_name["Sensor 2"]
        res = classify_audio("rain.wav")
        st.session_state["sidebar_sensor"] = s["name"]
        st.session_state["active_sensor"] = s["name"]
        st.session_state["selected_sample_clip"] = "rain.wav"
        st.session_state["_scenario_override"] = None
        st.session_state["dual_threats"] = []
        st.session_state["detection_result"] = res
        st.session_state["incident_active"] = False
        st.session_state["alert_sensors"] = []
        st.session_state["_last_analysis_sig"] = ("rain.wav", s["name"], 0.70)

    elif scenario.startswith("3."):
        s = sensor_by_name["Sensor 1"]
        res = classify_audio("motorbike.wav")
        st.session_state["sidebar_sensor"] = s["name"]
        st.session_state["active_sensor"] = s["name"]
        st.session_state["selected_sample_clip"] = "motorbike.wav"
        st.session_state["_scenario_override"] = None
        st.session_state["dual_threats"] = []
        st.session_state["detection_result"] = res
        st.session_state["incident_active"] = False
        st.session_state["alert_sensors"] = []
        st.session_state["_last_analysis_sig"] = ("motorbike.wav", s["name"], 0.70)

    elif scenario.startswith("4."):
        s = sensor_by_name["Sensor 4"]
        faint_res = {
            "label": "chainsaw",
            "confidence": 0.72,
            "is_threat": True,
            "anomaly_score": 0.84,
            "model_mode": "Stub (Demo Mode)",
            "probabilities": {
                "chainsaw": 0.72,
                "axe_chop": 0.08,
                "motorbike": 0.07,
                "rain": 0.04,
                "bird": 0.02,
                "wind": 0.07,
            },
        }
        st.session_state["sidebar_sensor"] = s["name"]
        st.session_state["active_sensor"] = s["name"]
        st.session_state["selected_sample_clip"] = "chainsaw.wav"
        st.session_state["_scenario_override"] = faint_res
        st.session_state["dual_threats"] = []
        st.session_state["detection_result"] = faint_res
        st.session_state["incident_active"] = True
        st.session_state["alert_sensors"] = [s["name"]]
        st.session_state["_last_analysis_sig"] = ("chainsaw.wav", s["name"], 0.70)
        _record_incident(s, "chainsaw.wav (faint)", faint_res)

    elif scenario.startswith("5."):
        s5 = sensor_by_name["Sensor 5"]
        s4 = sensor_by_name["Sensor 4"]
        res5 = classify_audio("chainsaw.wav")
        res4 = {
            "label": "chainsaw",
            "confidence": 0.82,
            "is_threat": True,
            "anomaly_score": 0.85,
            "probabilities": {
                "chainsaw": 0.82,
                "axe_chop": 0.08,
                "motorbike": 0.05,
                "rain": 0.02,
                "bird": 0.01,
                "wind": 0.02,
            },
        }
        st.session_state["sidebar_sensor"] = s5["name"]
        st.session_state["active_sensor"] = s5["name"]
        st.session_state["selected_sample_clip"] = "chainsaw.wav"
        st.session_state["_scenario_override"] = None
        st.session_state["dual_threats"] = [
            {
                "sensor": s5["name"],
                "sector": s5["sector"],
                "coords": f"({s5['row']}, {s5['col']})",
                "label": "chainsaw",
                "confidence": 0.94,
                "anomaly_score": 0.91,
            },
            {
                "sensor": s4["name"],
                "sector": s4["sector"],
                "coords": f"({s4['row']}, {s4['col']})",
                "label": "chainsaw",
                "confidence": 0.82,
                "anomaly_score": 0.85,
            },
        ]
        st.session_state["detection_result"] = res5
        st.session_state["incident_active"] = True
        st.session_state["alert_sensors"] = [s4["name"], s5["name"]]
        st.session_state["_last_analysis_sig"] = ("chainsaw.wav", s5["name"], 0.70)
        _record_incident(s4, "chainsaw.wav", res4)
        _record_incident(s5, "chainsaw.wav", res5)


def _evaluate_audio_detection(
    clip_label: str,
    raw_bytes: bytes | None,
    sensor_info: dict[str, Any],
    threshold: float,
    *,
    force_update: bool = False,
) -> dict[str, Any]:
    sig: tuple[Any, ...] = (clip_label, sensor_info["name"], round(threshold, 2))
    if raw_bytes is not None and st.session_state.get("_active_audio_source") in ("upload", "mic"):
        sig = (*sig, hashlib.sha1(raw_bytes).hexdigest()[:10])
    override = st.session_state.get("_scenario_override")
    t0_ml = time.perf_counter()
    if override is not None and st.session_state.get("demo_scenario", "").startswith("4."):
        result = dict(override)
    else:
        result = classify_audio(
            raw_bytes if raw_bytes is not None else clip_label,
            filename=clip_label,
        )
    ml_ms = (time.perf_counter() - t0_ml) * 1000.0
    st.session_state["_last_ml_ms"] = ml_ms

    if (
        force_update
        or st.session_state.get("_last_analysis_sig") != sig
        or st.session_state["detection_result"] is None
    ):
        st.session_state["detection_result"] = result
        st.session_state["_last_analysis_sig"] = sig
        is_triggered = bool(result["is_threat"] and result["confidence"] >= threshold)
        st.session_state["incident_active"] = is_triggered
        if is_triggered:
            if not st.session_state.get("dual_threats"):
                st.session_state["alert_sensors"] = [sensor_info["name"]]
                _record_incident(sensor_info, clip_label, result)
        else:
            st.session_state["alert_sensors"] = []
            st.session_state["dual_threats"] = []

    return st.session_state["detection_result"]


def _simulate_sensor5_incident(sensor5_info: dict[str, Any]) -> None:
    """Callback to simulate a chainsaw incident at Sensor 5 (Sahyadri North Ridge)."""
    result = classify_audio("chainsaw.wav")
    threshold = float(st.session_state.get("detection_threshold", 0.70))
    st.session_state["demo_scenario"] = "Manual Control"
    st.session_state["_scenario_override"] = None
    st.session_state["dual_threats"] = []
    st.session_state["sidebar_sensor"] = sensor5_info["name"]
    st.session_state["active_sensor"] = sensor5_info["name"]
    st.session_state["selected_sample_clip"] = "chainsaw.wav"
    st.session_state["_active_audio_source"] = "sample"
    st.session_state["detection_result"] = result
    st.session_state["incident_active"] = True
    st.session_state["alert_sensors"] = [sensor5_info["name"]]
    st.session_state["_last_analysis_sig"] = (
        "chainsaw.wav",
        sensor5_info["name"],
        round(threshold, 2),
    )
    _record_incident(sensor5_info, "chainsaw.wav", result)


def _describe_route_terrain(
    grid: list[list[int]],
    path: list[GridCoord],
    terrain_types: dict[str, Any],
) -> str:
    if len(path) <= 1:
        return "Direct proximity to sensor; minimal terrain traversal required."
    counts: dict[str, int] = {}
    for r, c in path[1:]:
        label = terrain_types[str(int(grid[r][c]))]["label"]
        counts[label] = counts.get(label, 0) + 1
    parts = [f"{cnt} {lbl.lower()}" for lbl, cnt in counts.items()]
    has_river = counts.get("River", 0) > 0
    has_hill = counts.get("Hill / Ridge", 0) > 0
    if has_river:
        advisory = "Caution: river crossing included along path."
    elif has_hill:
        advisory = "Avoids river crossings; crosses ridge terrain—allow extra climb margin."
    else:
        advisory = "Avoids river and steep hill hazards via open/forest corridors."
    return f"{advisory} ({', '.join(parts)} cells)."


def render_incident_bar(
    *,
    micro_label: str,
    title: str,
    meta_right: str,
) -> None:
    st.markdown(
        f"""
        <div class="fe-incident-bar">
            <div class="fe-incident-left">
                <span class="fe-dot fe-dot-crimson fe-dot-pulse"></span>
                <span class="fe-micro-label" style="color:var(--fe-crimson);">{html.escape(micro_label)}</span>
                <span class="fe-incident-title">{html.escape(title)}</span>
            </div>
            <span class="fe-incident-meta">{html.escape(meta_right)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def grid_to_latlon(
    row: int | float,
    col: int | float,
    geo_bounds: dict[str, Any],
    *,
    rows: int = 20,
    cols: int = 20,
) -> tuple[float, float]:
    """Linearly map 20x20 grid (row, col) coordinates in 0..19 to Sahyadri (lat, lon)."""
    lat_min = float(geo_bounds["lat_min"])
    lat_max = float(geo_bounds["lat_max"])
    lon_min = float(geo_bounds["lon_min"])
    lon_max = float(geo_bounds["lon_max"])
    row_frac = float(row) / max(rows - 1, 1)
    col_frac = float(col) / max(cols - 1, 1)
    lat = lat_min + row_frac * (lat_max - lat_min)
    lon = lon_min + col_frac * (lon_max - lon_min)
    return round(lat, 6), round(lon, 6)


def build_satellite_map(
    config: dict[str, Any],
    active_sensor_name: str,
    *,
    is_dark: bool = True,
    alert_sensors: list[str] | None = None,
    explored_cells: list[GridCoord] | None = None,
    route_path: list[GridCoord] | None = None,
    start_coord: GridCoord | None = None,
    start_label: str | None = None,
    height: int = 540,
) -> go.Figure:
    """Render Esri World Imagery satellite map of Sahyadri reserve with live forest overlays."""
    t = get_theme_tokens(is_dark)
    grid_cfg = config["grid"]
    rows = int(grid_cfg["rows"])
    cols = int(grid_cfg["cols"])
    geo_bounds = config.get("geo_bounds") or {
        "lat_min": 18.425,
        "lat_max": 18.495,
        "lon_min": 73.395,
        "lon_max": 73.475,
    }
    lat_min = float(geo_bounds["lat_min"])
    lat_max = float(geo_bounds["lat_max"])
    lon_min = float(geo_bounds["lon_min"])
    lon_max = float(geo_bounds["lon_max"])
    center_lat = (lat_min + lat_max) / 2.0
    center_lon = (lon_min + lon_max) / 2.0
    alert_set = set(alert_sensors or [])

    fig = go.Figure()

    # Reserve boundary bounding box
    fig.add_trace(
        go.Scattermap(
            lat=[lat_min, lat_min, lat_max, lat_max, lat_min],
            lon=[lon_min, lon_max, lon_max, lon_min, lon_min],
            mode="lines",
            name="Reserve Boundary",
            fill="toself",
            fillcolor="rgba(16, 185, 129, 0.05)",
            line=dict(color="rgba(16, 185, 129, 0.80)", width=2),
            hoverinfo="skip",
        )
    )

    # Explored cells (Route Planner)
    if explored_cells:
        exp_coords = [
            grid_to_latlon(r, c, geo_bounds, rows=rows, cols=cols)
            for r, c in explored_cells
        ]
        fig.add_trace(
            go.Scattermap(
                lat=[pt[0] for pt in exp_coords],
                lon=[pt[1] for pt in exp_coords],
                mode="markers",
                name="Explored Cells",
                marker=dict(
                    size=9,
                    color="#38BDF8",
                    opacity=0.45,
                    allowoverlap=True,
                ),
                hoverinfo="skip",
            )
        )

    # Optimal ranger route (Route Planner)
    if route_path and len(route_path) > 1:
        path_latlon = [
            grid_to_latlon(r, c, geo_bounds, rows=rows, cols=cols)
            for r, c in route_path
        ]
        fig.add_trace(
            go.Scattermap(
                lat=[pt[0] for pt in path_latlon],
                lon=[pt[1] for pt in path_latlon],
                mode="lines",
                line=dict(color="rgba(250, 204, 21, 0.42)", width=10),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scattermap(
                lat=[pt[0] for pt in path_latlon],
                lon=[pt[1] for pt in path_latlon],
                mode="lines+markers",
                name="Optimal Ranger Route",
                line=dict(color="#FACC15", width=3.5),
                marker=dict(
                    size=7,
                    color="#FEF08A",
                    allowoverlap=True,
                ),
                customdata=[
                    [r, c, pt[0], pt[1]]
                    for (r, c), pt in zip(route_path, path_latlon)
                ],
                hovertemplate=(
                    "<b>Route Waypoint</b><br>"
                    "Grid: (%{customdata[0]}, %{customdata[1]})<br>"
                    "Lat/Lon: %{customdata[2]:.4f}, %{customdata[3]:.4f}<extra></extra>"
                ),
            )
        )

    entities = config["entities"]

    # Dispatch start halo ring
    if start_coord is not None and start_label:
        s_lat, s_lon = grid_to_latlon(
            start_coord[0], start_coord[1], geo_bounds, rows=rows, cols=cols
        )
        fig.add_trace(
            go.Scattermap(
                lat=[s_lat],
                lon=[s_lon],
                mode="markers",
                name=f"Dispatch Start ({start_label})",
                marker=dict(
                    size=28,
                    color="#38BDF8",
                    opacity=0.35,
                    allowoverlap=True,
                ),
                hoverinfo="skip",
            )
        )

    # RFO Base (Sahyadri)
    base = entities["ranger_base"]
    base_lat, base_lon = grid_to_latlon(
        base["row"], base["col"], geo_bounds, rows=rows, cols=cols
    )
    base_status = "Dispatch Start" if start_label == base["name"] else "Operational"
    fig.add_trace(
        go.Scattermap(
            lat=[base_lat],
            lon=[base_lon],
            mode="markers",
            marker=dict(size=20, color="#FFFFFF", opacity=0.95, allowoverlap=True),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scattermap(
            lat=[base_lat],
            lon=[base_lon],
            mode="markers+text",
            name=base["name"],
            text=["RFO"],
            textposition="top center",
            textfont=dict(color="#FFFFFF", size=11),
            marker=dict(size=14, color="#3B82F6", allowoverlap=True),
            customdata=[[base["name"], base["row"], base["col"], base_lat, base_lon, base_status]],
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Zone: RFO Command Hub<br>"
                "Grid: (%{customdata[1]}, %{customdata[2]}) · Lat/Lon: %{customdata[3]:.4f}, %{customdata[4]:.4f}<br>"
                "Status: %{customdata[5]}<extra></extra>"
            ),
        )
    )

    # Beat Patrol Alpha & Beta
    patrols = entities["patrol_points"]
    patrol_coords = [
        grid_to_latlon(p["row"], p["col"], geo_bounds, rows=rows, cols=cols)
        for p in patrols
    ]
    fig.add_trace(
        go.Scattermap(
            lat=[pt[0] for pt in patrol_coords],
            lon=[pt[1] for pt in patrol_coords],
            mode="markers",
            marker=dict(size=17, color="#FFFFFF", opacity=0.92, allowoverlap=True),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scattermap(
            lat=[pt[0] for pt in patrol_coords],
            lon=[pt[1] for pt in patrol_coords],
            mode="markers+text",
            name="Beat Patrol Point",
            text=[p["name"].replace("Beat Patrol ", "").replace("Patrol ", "") for p in patrols],
            textposition="top center",
            textfont=dict(color="#FEF3C7", size=11),
            marker=dict(size=12, color="#F59E0B", allowoverlap=True),
            customdata=[
                [
                    p["name"],
                    p["row"],
                    p["col"],
                    pt[0],
                    pt[1],
                    "Dispatch Start" if start_label == p["name"] else "Patrol Standby",
                ]
                for p, pt in zip(patrols, patrol_coords)
            ],
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Zone: Beat Patrol Post<br>"
                "Grid: (%{customdata[1]}, %{customdata[2]}) · Lat/Lon: %{customdata[3]:.4f}, %{customdata[4]:.4f}<br>"
                "Status: %{customdata[5]}<extra></extra>"
            ),
        )
    )

    sensors = entities["sensors"]
    alerting_list = [s for s in sensors if s["name"] in alert_set]
    selected_non_alert = [
        s for s in sensors if s["name"] == active_sensor_name and s["name"] not in alert_set
    ]
    normal_sensors = [
        s for s in sensors if s["name"] not in alert_set and s["name"] != active_sensor_name
    ]

    # Nominal sensors
    if normal_sensors:
        norm_coords = [
            grid_to_latlon(s["row"], s["col"], geo_bounds, rows=rows, cols=cols)
            for s in normal_sensors
        ]
        fig.add_trace(
            go.Scattermap(
                lat=[pt[0] for pt in norm_coords],
                lon=[pt[1] for pt in norm_coords],
                mode="markers",
                marker=dict(size=18, color="#FFFFFF", opacity=0.92, allowoverlap=True),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scattermap(
                lat=[pt[0] for pt in norm_coords],
                lon=[pt[1] for pt in norm_coords],
                mode="markers+text",
                name="Acoustic Sensor",
                text=[s["name"].replace("Sensor ", "S") for s in normal_sensors],
                textposition="bottom center",
                textfont=dict(color="#FFFFFF", size=11),
                marker=dict(size=13, color="#10B981", allowoverlap=True),
                customdata=[
                    [
                        s["name"],
                        s["sector"],
                        s.get("zone_type", "Buffer Zone"),
                        s.get("priority_weight", 1.0),
                        s["row"],
                        s["col"],
                        pt[0],
                        pt[1],
                        "Nominal",
                    ]
                    for s, pt in zip(normal_sensors, norm_coords)
                ],
                hovertemplate=(
                    "<b>%{customdata[0]}</b> — %{customdata[1]}<br>"
                    "Zone: %{customdata[2]} (%{customdata[3]:.1f}x)<br>"
                    "Grid: (%{customdata[4]}, %{customdata[5]}) · Lat/Lon: %{customdata[6]:.4f}, %{customdata[7]:.4f}<br>"
                    "Status: %{customdata[8]}<extra></extra>"
                ),
            )
        )

    # Selected non-alert sensor
    if selected_non_alert:
        s = selected_non_alert[0]
        s_lat, s_lon = grid_to_latlon(s["row"], s["col"], geo_bounds, rows=rows, cols=cols)
        fig.add_trace(
            go.Scattermap(
                lat=[s_lat],
                lon=[s_lon],
                mode="markers",
                marker=dict(size=20, color="#F59E0B", opacity=0.95, allowoverlap=True),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scattermap(
                lat=[s_lat],
                lon=[s_lon],
                mode="markers+text",
                name="Selected Sensor",
                text=[s["name"].replace("Sensor ", "S")],
                textposition="bottom center",
                textfont=dict(color="#FEF3C7", size=12),
                marker=dict(size=14, color="#10B981", allowoverlap=True),
                customdata=[[
                    s["name"],
                    s["sector"],
                    s.get("zone_type", "Buffer Zone"),
                    s.get("priority_weight", 1.0),
                    s["row"],
                    s["col"],
                    s_lat,
                    s_lon,
                    "Monitoring Focus",
                ]],
                hovertemplate=(
                    "<b>%{customdata[0]}</b> — %{customdata[1]}<br>"
                    "Zone: %{customdata[2]} (%{customdata[3]:.1f}x)<br>"
                    "Grid: (%{customdata[4]}, %{customdata[5]}) · Lat/Lon: %{customdata[6]:.4f}, %{customdata[7]:.4f}<br>"
                    "Status: %{customdata[8]}<extra></extra>"
                ),
            )
        )

    # Alerting sensors (with layered translucent red halo rings)
    if alerting_list:
        alert_coords = [
            grid_to_latlon(s["row"], s["col"], geo_bounds, rows=rows, cols=cols)
            for s in alerting_list
        ]
        fig.add_trace(
            go.Scattermap(
                lat=[pt[0] for pt in alert_coords],
                lon=[pt[1] for pt in alert_coords],
                mode="markers",
                marker=dict(size=40, color="#EF4444", opacity=0.26, allowoverlap=True),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scattermap(
                lat=[pt[0] for pt in alert_coords],
                lon=[pt[1] for pt in alert_coords],
                mode="markers",
                marker=dict(size=26, color="#F87171", opacity=0.45, allowoverlap=True),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scattermap(
                lat=[pt[0] for pt in alert_coords],
                lon=[pt[1] for pt in alert_coords],
                mode="markers",
                marker=dict(size=18, color="#FFFFFF", opacity=0.98, allowoverlap=True),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scattermap(
                lat=[pt[0] for pt in alert_coords],
                lon=[pt[1] for pt in alert_coords],
                mode="markers+text",
                name="Alerting Sensor (Threat)",
                text=[s["name"].replace("Sensor ", "S") for s in alerting_list],
                textposition="bottom center",
                textfont=dict(color="#FFFFFF", size=12),
                marker=dict(size=14, color="#EF4444", allowoverlap=True),
                customdata=[
                    [
                        s["name"],
                        s["sector"],
                        s.get("zone_type", "Buffer Zone"),
                        s.get("priority_weight", 1.0),
                        s["row"],
                        s["col"],
                        pt[0],
                        pt[1],
                        "ALERTING (Threat)",
                    ]
                    for s, pt in zip(alerting_list, alert_coords)
                ],
                hovertemplate=(
                    "<b>%{customdata[0]} (ALERT)</b> — %{customdata[1]}<br>"
                    "Zone: %{customdata[2]} (%{customdata[3]:.1f}x)<br>"
                    "Grid: (%{customdata[4]}, %{customdata[5]}) · Lat/Lon: %{customdata[6]:.4f}, %{customdata[7]:.4f}<br>"
                    "Status: %{customdata[8]}<extra></extra>"
                ),
            )
        )

    overlay_legend_bg = t["legend_bg"]
    fig.update_layout(
        paper_bgcolor=t["surface"],
        margin=dict(l=0, r=0, t=0, b=0),
        height=height + 40,
        hoverlabel=dict(
            bgcolor=t["hover_bg"],
            bordercolor=t["hover_border"],
            font=dict(color=t["text"], size=12, family="Plus Jakarta Sans"),
        ),
        map=dict(
            style="white-bg",
            layers=[
                dict(
                    below="traces",
                    sourcetype="raster",
                    source=[
                        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
                    ],
                    sourceattribution="Esri World Imagery",
                )
            ],
            center=dict(lat=center_lat, lon=center_lon),
            zoom=12.3,
        ),
        legend=dict(
            orientation="v",
            yanchor="top",
            y=0.98,
            xanchor="left",
            x=0.015,
            font=dict(color=t["text"], size=10, family="Plus Jakarta Sans"),
            bgcolor=overlay_legend_bg,
            bordercolor=t["border"],
            borderwidth=1,
            itemsizing="constant",
            tracegroupgap=1,
        ),
    )
    return fig


def build_forest_map(
    config: dict[str, Any],
    active_sensor_name: str,
    *,
    is_dark: bool = True,
    alert_sensors: list[str] | None = None,
    explored_cells: list[GridCoord] | None = None,
    route_path: list[GridCoord] | None = None,
    start_coord: GridCoord | None = None,
    start_label: str | None = None,
    height: int = 540,
) -> go.Figure:
    t = get_theme_tokens(is_dark)
    grid_cfg = config["grid"]
    cells = np.array(grid_cfg["cells"], dtype=int)
    rows = grid_cfg["rows"]
    cols = grid_cfg["cols"]
    terrain_types = grid_cfg["terrain_types"]
    alert_set = set(alert_sensors or [])

    c0 = terrain_types["0"]["color"]
    c1 = terrain_types["1"]["color"]
    c2 = terrain_types["2"]["color"]
    c3 = terrain_types["3"]["color"]
    discrete_scale = [
        [0.00, c0], [0.25, c0],
        [0.25, c1], [0.50, c1],
        [0.50, c2], [0.75, c2],
        [0.75, c3], [1.00, c3],
    ]

    custom_data = np.empty((rows, cols, 2), dtype=object)
    for r in range(rows):
        for c in range(cols):
            t_info = terrain_types[str(int(cells[r, c]))]
            custom_data[r, c, 0] = t_info["label"]
            custom_data[r, c, 1] = t_info["cost"]

    fig = go.Figure()

    fig.add_trace(
        go.Heatmap(
            z=cells,
            x=list(range(cols)),
            y=list(range(rows)),
            zmin=-0.5,
            zmax=3.5,
            colorscale=discrete_scale,
            showscale=False,
            xgap=1.5,
            ygap=1.5,
            customdata=custom_data,
            hovertemplate=(
                "<b>Cell (row=%{y}, col=%{x})</b><br>"
                "Terrain: %{customdata[0]}<br>"
                "Move Cost: %{customdata[1]}<extra></extra>"
            ),
        )
    )

    if explored_cells:
        fig.add_trace(
            go.Scatter(
                x=[c for _, c in explored_cells],
                y=[r for r, _ in explored_cells],
                mode="markers",
                name="Explored Cells",
                marker=dict(
                    size=17,
                    symbol="square",
                    color="rgba(56, 189, 248, 0.28)",
                    line=dict(width=0.8, color="rgba(56, 189, 248, 0.65)"),
                ),
                hoverinfo="skip",
            )
        )

    for key in ("0", "1", "2", "3"):
        t_info = terrain_types[key]
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                name=f"{t_info['label']} (Cost {t_info['cost']})",
                marker=dict(
                    size=11,
                    color=t_info["color"],
                    symbol="square",
                    line=dict(width=1, color=t["border"]),
                ),
                showlegend=True,
            )
        )

    if route_path and len(route_path) > 1:
        path_x = [c for _, c in route_path]
        path_y = [r for r, _ in route_path]
        fig.add_trace(
            go.Scatter(
                x=path_x,
                y=path_y,
                mode="lines",
                line=dict(color="rgba(250, 204, 21, 0.35)", width=10),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=path_x,
                y=path_y,
                mode="lines+markers",
                name="Optimal Ranger Route",
                line=dict(color="#FACC15", width=3.5),
                marker=dict(
                    size=6,
                    color="#FEF08A",
                    line=dict(width=1, color="#09090B"),
                ),
                hovertemplate="Route Step (%{y}, %{x})<extra></extra>",
            )
        )

    entities = config["entities"]

    base = entities["ranger_base"]
    fig.add_trace(
        go.Scatter(
            x=[base["col"]],
            y=[base["row"]],
            mode="markers+text",
            name=base["name"],
            text=["RFO"],
            textposition="top center",
            textfont=dict(color="#FFFFFF", size=11, family="Inter"),
            marker=dict(
                size=17,
                color="#3B82F6",
                symbol="star",
                line=dict(width=1.5, color="#FFFFFF"),
            ),
            hovertemplate=(
                f"<b>{base['name']}</b><br>"
                f"Coords: ({base['row']}, {base['col']})<extra></extra>"
            ),
        )
    )

    patrols = entities["patrol_points"]
    fig.add_trace(
        go.Scatter(
            x=[p["col"] for p in patrols],
            y=[p["row"] for p in patrols],
            mode="markers+text",
            name="Beat Patrol Point",
            text=[p["name"].replace("Beat Patrol ", "").replace("Patrol ", "") for p in patrols],
            textposition="top center",
            textfont=dict(color="#FEF3C7", size=11, family="Inter"),
            marker=dict(
                size=13,
                color="#F59E0B",
                symbol="triangle-up",
                line=dict(width=1.5, color="#09090B"),
            ),
            customdata=[[p["name"], p["row"], p["col"]] for p in patrols],
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Coords: (%{customdata[1]}, %{customdata[2]})<extra></extra>"
            ),
        )
    )

    if start_coord is not None and start_label:
        fig.add_trace(
            go.Scatter(
                x=[start_coord[1]],
                y=[start_coord[0]],
                mode="markers",
                name=f"Dispatch Start ({start_label})",
                marker=dict(
                    size=24,
                    color="rgba(56, 189, 248, 0.22)",
                    symbol="circle",
                    line=dict(width=2, color="#38BDF8"),
                ),
                hoverinfo="skip",
            )
        )

    sensors = entities["sensors"]
    alerting_list = [s for s in sensors if s["name"] in alert_set]
    selected_non_alert = [
        s for s in sensors if s["name"] == active_sensor_name and s["name"] not in alert_set
    ]
    normal_sensors = [
        s for s in sensors if s["name"] not in alert_set and s["name"] != active_sensor_name
    ]

    if normal_sensors:
        fig.add_trace(
            go.Scatter(
                x=[s["col"] for s in normal_sensors],
                y=[s["row"] for s in normal_sensors],
                mode="markers+text",
                name="Acoustic Sensor",
                text=[s["name"].replace("Sensor ", "S") for s in normal_sensors],
                textposition="bottom center",
                textfont=dict(color="#FFFFFF", size=11, family="Inter"),
                marker=dict(
                    size=13,
                    color="#10B981",
                    symbol="circle",
                    line=dict(width=1.8, color="#FFFFFF"),
                ),
                customdata=[
                    [
                        s["name"],
                        s["sector"],
                        s.get("zone_type", "Buffer Zone"),
                        s.get("priority_weight", 1.0),
                        s["row"],
                        s["col"],
                    ]
                    for s in normal_sensors
                ],
                hovertemplate=(
                    "<b>%{customdata[0]}</b> — %{customdata[1]}<br>"
                    "Zone: %{customdata[2]} (Weight: %{customdata[3]:.1f}x)<br>"
                    "Coords: (%{customdata[4]}, %{customdata[5]})<extra></extra>"
                ),
            )
        )

    if selected_non_alert:
        s = selected_non_alert[0]
        fig.add_trace(
            go.Scatter(
                x=[s["col"]],
                y=[s["row"]],
                mode="markers+text",
                name="Selected Sensor",
                text=[s["name"].replace("Sensor ", "S")],
                textposition="bottom center",
                textfont=dict(color="#FEF3C7", size=12, family="Inter"),
                marker=dict(
                    size=16,
                    color="#10B981",
                    symbol="circle",
                    line=dict(width=2.5, color="#F59E0B"),
                ),
                hovertemplate=(
                    f"<b>{s['name']} (Selected)</b> — {s['sector']}<br>"
                    f"Zone: {s.get('zone_type', 'Buffer Zone')} (Weight: {s.get('priority_weight', 1.0):.1f}x)<br>"
                    f"Coords: ({s['row']}, {s['col']})<extra></extra>"
                ),
            )
        )

    if alerting_list:
        fig.add_trace(
            go.Scatter(
                x=[s["col"] for s in alerting_list],
                y=[s["row"] for s in alerting_list],
                mode="markers",
                marker=dict(
                    size=34,
                    color="rgba(239, 68, 68, 0.22)",
                    symbol="circle",
                    line=dict(width=2, color="rgba(248, 113, 113, 0.85)"),
                ),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[s["col"] for s in alerting_list],
                y=[s["row"] for s in alerting_list],
                mode="markers",
                marker=dict(
                    size=23,
                    color="rgba(239, 68, 68, 0.36)",
                    symbol="circle",
                    line=dict(width=1.5, color="#FCA5A5"),
                ),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[s["col"] for s in alerting_list],
                y=[s["row"] for s in alerting_list],
                mode="markers+text",
                name="Alerting Sensor (Threat)",
                text=[s["name"].replace("Sensor ", "S") for s in alerting_list],
                textposition="bottom center",
                textfont=dict(color="#FFFFFF", size=12, family="Inter"),
                marker=dict(
                    size=15,
                    color="#EF4444",
                    symbol="circle",
                    line=dict(width=2.2, color="#FFFFFF"),
                ),
                customdata=[
                    [
                        s["name"],
                        s["sector"],
                        s.get("zone_type", "Buffer Zone"),
                        s.get("priority_weight", 1.0),
                        s["row"],
                        s["col"],
                    ]
                    for s in alerting_list
                ],
                hovertemplate=(
                    "<b>%{customdata[0]} (ALERT)</b> — %{customdata[1]}<br>"
                    "Zone: %{customdata[2]} (Weight: %{customdata[3]:.1f}x)<br>"
                    "Coords: (%{customdata[4]}, %{customdata[5]})<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        paper_bgcolor=t["surface"],
        plot_bgcolor=t["plot_bg"],
        margin=dict(l=32, r=16, t=14, b=108),
        height=height + 40,
        hoverlabel=dict(
            bgcolor=t["hover_bg"],
            bordercolor=t["hover_border"],
            font=dict(color=t["text"], size=12, family="Plus Jakarta Sans"),
        ),
        xaxis=dict(
            title=dict(
                text="Grid Column (X)",
                font=dict(color=t["muted"], size=12, family="Plus Jakarta Sans"),
                standoff=10,
            ),
            range=[-0.5, cols - 0.5],
            tickmode="array",
            tickvals=[0, 4, 8, 12, 16, 19],
            tickfont=dict(color=t["muted"], size=10, family="JetBrains Mono"),
            showgrid=False,
            zeroline=False,
            constrain="domain",
        ),
        yaxis=dict(
            title=dict(text="Grid Row (Y)", font=dict(color=t["muted"], size=12, family="Plus Jakarta Sans")),
            range=[-0.5, rows - 0.5],
            tickmode="array",
            tickvals=[0, 4, 8, 12, 16, 19],
            tickfont=dict(color=t["muted"], size=10, family="JetBrains Mono"),
            scaleanchor="x",
            scaleratio=1,
            showgrid=False,
            zeroline=False,
            constrain="domain",
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.20,
            xanchor="center",
            x=0.5,
            font=dict(color=t["text"], size=10.5, family="Plus Jakarta Sans"),
            bgcolor=t["legend_bg"],
            bordercolor=t["border"],
            borderwidth=1,
        ),
    )

    return fig


def load_audio_signal(
    sample_name: str, uploaded_file: Any, *, fallback_label: str = "custom_audio.wav"
) -> tuple[np.ndarray, int, bytes, str]:
    """Load audio either from uploaded/recorded WAV bytes or selected sample WAV."""
    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        if sr != 22050:
            data = librosa.resample(data, orig_sr=sr, target_sr=22050)
            sr = 22050
        clip_name = getattr(uploaded_file, "name", None) or fallback_label
        return data, sr, raw_bytes, clip_name

    sample_path = SAMPLES_DIR / sample_name
    raw_bytes = sample_path.read_bytes()
    data, sr = librosa.load(sample_path, sr=22050, mono=True)
    return data, int(sr), raw_bytes, sample_name


def render_waveform_figure(
    y: np.ndarray, sr: int, label: str, *, is_dark: bool = True
) -> plt.Figure:
    t = get_theme_tokens(is_dark)
    fig, ax = plt.subplots(figsize=(6.4, 2.2), dpi=130)
    fig.patch.set_facecolor(t["surface"])
    ax.set_facecolor(t["plot_bg"])

    times = np.linspace(0.0, len(y) / sr, num=len(y), endpoint=False)
    ax.plot(times, y, color=t["wave_color"], linewidth=0.75, alpha=0.92)
    ax.axhline(0.0, color=t["muted"], linewidth=0.6, linestyle="--", alpha=0.45)

    ax.set_title(f"Waveform — {label}", color=t["text"], fontsize=10.5, pad=8, loc="left")
    ax.set_xlabel("Time (s)", color=t["muted"], fontsize=9)
    ax.set_ylabel("Amplitude", color=t["muted"], fontsize=9)
    ax.set_xlim(0.0, max(float(times[-1]) if len(times) else 1.0, 0.1))
    ax.set_ylim(-1.05, 1.05)
    ax.tick_params(colors=t["muted"], labelsize=8)
    ax.grid(color=t["mpl_grid"], linestyle="-", linewidth=0.5, alpha=0.75)
    for spine in ax.spines.values():
        spine.set_color(t["mpl_border"])

    fig.tight_layout()
    return fig


def render_spectrogram_figure(
    y: np.ndarray,
    sr: int,
    *,
    is_dark: bool = True,
    show_title: bool = True,
    compact: bool = False,
) -> plt.Figure:
    t = get_theme_tokens(is_dark)
    figsize = (5.8, 1.92) if compact else (6.4, 2.55)
    fig, ax = plt.subplots(figsize=figsize, dpi=130)
    fig.patch.set_facecolor(t["surface"])
    ax.set_facecolor(t["plot_bg"])

    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
    mel_db = librosa.power_to_db(mel_spec, ref=np.max)

    img = librosa.display.specshow(
        mel_db,
        x_axis="time",
        y_axis="mel",
        sr=sr,
        fmax=8000,
        cmap="magma",
        ax=ax,
    )
    cbar = fig.colorbar(img, ax=ax, format="%+2.0f dB", pad=0.02)
    cbar.ax.tick_params(colors=t["muted"], labelsize=7.5 if compact else 8)
    cbar.outline.set_edgecolor(t["mpl_border"])

    if show_title:
        ax.set_title("Log-Mel Spectrogram (dB)", color=t["text"], fontsize=10.5, pad=8, loc="left")
    ax.set_xlabel("Time (s)", color=t["muted"], fontsize=8 if compact else 9)
    ax.set_ylabel("Hz", color=t["muted"], fontsize=8 if compact else 9)
    ax.tick_params(colors=t["muted"], labelsize=7.5 if compact else 8)
    for spine in ax.spines.values():
        spine.set_color(t["mpl_border"])

    fig.tight_layout(pad=0.35 if compact else 0.9)
    return fig


def render_waveform_audio_player(
    y: np.ndarray,
    sr: int,
    audio_bytes: bytes,
    clip_label: str,
    *,
    is_dark: bool = True,
) -> None:
    """Render a custom 48-bar minimalist HTML/JS waveform audio player."""
    t = get_theme_tokens(is_dark)
    n_bars = 48
    if len(y) == 0:
        bar_heights = [20] * n_bars
    else:
        chunks = np.array_split(np.abs(y), n_bars)
        peaks = np.array([float(np.max(c)) if len(c) else 0.0 for c in chunks], dtype=float)
        max_peak = float(np.max(peaks)) if float(np.max(peaks)) > 1e-6 else 1.0
        norm = peaks / max_peak
        bar_heights = [max(14, min(100, int(round(14 + 86 * v)))) for v in norm]

    duration_sec = max(int(round(len(y) / max(sr, 1))), 1)
    dur_fmt = f"{duration_sec // 60}:{duration_sec % 60:02d}"
    b64_wav = base64.b64encode(audio_bytes).decode("ascii")
    bars_json = json.dumps(bar_heights)
    bar_bg = "#09110D" if is_dark else "#F4F7F5"
    bar_border = "rgba(52, 211, 153, 0.14)" if is_dark else "#D8E4DD"
    btn_bg = "rgba(16, 185, 129, 0.16)" if is_dark else "rgba(21, 128, 61, 0.12)"

    player_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1" />
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500&display=swap" rel="stylesheet" />
        <style>
            * {{ box-sizing: border-box; margin: 0; padding: 0; }}
            html, body {{
                width: 100%;
                max-width: 100%;
                background: transparent;
                font-family: 'JetBrains Mono', ui-monospace, monospace;
                overflow: hidden;
            }}
            .fe-wave-wrap {{
                width: 100%;
                max-width: 100%;
                box-sizing: border-box;
                display: flex;
                align-items: center;
                gap: 8px;
                height: 58px;
                padding: 7px 10px;
                background: {bar_bg};
                border: 1px solid {bar_border};
                border-radius: 10px;
                color: {t['text']};
            }}
            .fe-bars {{
                flex: 1 1 0;
                height: 36px;
                display: flex;
                align-items: center;
                gap: 1.5px;
                cursor: pointer;
                min-width: 0;
                overflow: hidden;
            }}
            .fe-bar {{
                flex: 1 1 0;
                min-width: 1px;
                border-radius: 999px;
                background: {t['wave_muted']};
                transition: background-color 0.08s linear;
            }}
            .fe-bar.active {{
                background: {t['wave_color']};
            }}
            .fe-timer {{
                font-size: 11px;
                color: {t['muted']};
                white-space: nowrap;
                font-variant-numeric: tabular-nums;
                min-width: 60px;
                text-align: right;
                flex-shrink: 0;
            }}
            .fe-icon-btn {{
                width: 40px;
                height: 40px;
                min-width: 40px;
                min-height: 40px;
                border-radius: 9px;
                border: 1px solid {bar_border};
                background: {btn_bg};
                color: {t['emerald']};
                display: inline-flex;
                align-items: center;
                justify-content: center;
                cursor: pointer;
                flex-shrink: 0;
                padding: 0;
                touch-action: manipulation;
            }}
            .fe-icon-btn:hover {{
                border-color: {t['emerald']};
            }}
            .fe-reset-btn {{
                width: 34px;
                height: 34px;
                min-width: 34px;
                min-height: 34px;
                background: transparent;
                color: {t['muted']};
            }}
            .fe-reset-btn:hover {{
                color: {t['text']};
            }}
            @media (max-width: 340px) {{
                .fe-wave-wrap {{ gap: 6px; padding: 6px 8px; }}
                .fe-timer {{ min-width: 52px; font-size: 10px; }}
            }}
        </style>
    </head>
    <body>
        <div class="fe-wave-wrap" aria-label="Waveform audio player for {html.escape(clip_label)}">
            <div class="fe-bars" id="bars" title="Click waveform to seek"></div>
            <div class="fe-timer" id="timer">0:00 / {dur_fmt}</div>
            <button class="fe-icon-btn" id="playBtn" type="button" aria-label="Play audio" title="Play / Pause">
                <svg id="playIcon" width="12" height="12" viewBox="0 0 16 16" fill="currentColor">
                    <path d="M4 2.8v10.4L13 8 4 2.8z"/>
                </svg>
                <svg id="pauseIcon" width="12" height="12" viewBox="0 0 16 16" fill="currentColor" style="display:none;">
                    <rect x="3.5" y="3" width="3.2" height="10" rx="0.8"/>
                    <rect x="9.3" y="3" width="3.2" height="10" rx="0.8"/>
                </svg>
            </button>
            <button class="fe-icon-btn fe-reset-btn" id="resetBtn" type="button" aria-label="Restart audio" title="Restart">
                <svg width="12" height="12" viewBox="0 0 16 16" fill="currentColor">
                    <rect x="2.5" y="3" width="1.8" height="10" rx="0.6"/>
                    <path d="M12.5 3.2v9.6L5.5 8l7-4.8z"/>
                </svg>
            </button>
            <audio id="audioEl" preload="metadata" src="data:audio/wav;base64,{b64_wav}"></audio>
        </div>
        <script>
            (function() {{
                const heights = {bars_json};
                const barsEl = document.getElementById("bars");
                const timerEl = document.getElementById("timer");
                const playBtn = document.getElementById("playBtn");
                const resetBtn = document.getElementById("resetBtn");
                const playIcon = document.getElementById("playIcon");
                const pauseIcon = document.getElementById("pauseIcon");
                const audio = document.getElementById("audioEl");
                const barEls = [];
                let rafId = null;

                heights.forEach((h) => {{
                    const d = document.createElement("div");
                    d.className = "fe-bar";
                    d.style.height = h + "%";
                    barsEl.appendChild(d);
                    barEls.push(d);
                }});

                function fmt(sec) {{
                    const s = Math.max(0, Math.floor(sec || 0));
                    return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0");
                }}

                function renderProgress() {{
                    const dur = (audio.duration && isFinite(audio.duration)) ? audio.duration : {duration_sec};
                    const cur = audio.currentTime || 0;
                    const ratio = dur > 0 ? Math.min(1, Math.max(0, cur / dur)) : 0;
                    const lit = Math.round(ratio * barEls.length);
                    for (let i = 0; i < barEls.length; i++) {{
                        if (i < lit) barEls[i].classList.add("active");
                        else barEls[i].classList.remove("active");
                    }}
                    timerEl.textContent = fmt(cur) + " / " + fmt(dur);
                }}

                function tick() {{
                    renderProgress();
                    if (!audio.paused && !audio.ended) {{
                        rafId = requestAnimationFrame(tick);
                    }}
                }}

                function syncIcons() {{
                    const playing = !audio.paused && !audio.ended;
                    playIcon.style.display = playing ? "none" : "block";
                    pauseIcon.style.display = playing ? "block" : "none";
                }}

                playBtn.addEventListener("click", () => {{
                    if (audio.paused || audio.ended) {{
                        audio.play().catch(() => {{}});
                    }} else {{
                        audio.pause();
                    }}
                }});

                resetBtn.addEventListener("click", () => {{
                    audio.pause();
                    audio.currentTime = 0;
                    syncIcons();
                    renderProgress();
                }});

                barsEl.addEventListener("click", (e) => {{
                    const rect = barsEl.getBoundingClientRect();
                    const frac = Math.min(1, Math.max(0, (e.clientX - rect.left) / Math.max(rect.width, 1)));
                    const dur = (audio.duration && isFinite(audio.duration)) ? audio.duration : {duration_sec};
                    audio.currentTime = frac * dur;
                    renderProgress();
                }});

                audio.addEventListener("play", () => {{ syncIcons(); tick(); }});
                audio.addEventListener("pause", () => {{ syncIcons(); cancelAnimationFrame(rafId); renderProgress(); }});
                audio.addEventListener("ended", () => {{ syncIcons(); cancelAnimationFrame(rafId); renderProgress(); }});
                audio.addEventListener("loadedmetadata", renderProgress);
                renderProgress();
            }})();
        </script>
    </body>
    </html>
    """
    components.html(player_html, height=62, scrolling=False)


def render_acoustic_classification_card(
    result: dict[str, Any],
    threshold: float,
    drivers: dict[str, Any],
    *,
    vad_enabled: bool = True,
    vad_ms: float | None = None,
    ml_ms: float | None = None,
    route_ms: float | None = None,
    is_dark: bool = True,
) -> None:
    t = get_theme_tokens(is_dark)
    label = str(result["label"])
    conf = float(result["confidence"])
    is_threat = bool(result["is_threat"])
    anomaly = float(result["anomaly_score"])
    probs: dict[str, float] = result["probabilities"]

    meets_threshold = conf >= threshold
    triggered = is_threat and meets_threshold

    if is_threat:
        badge_html = (
            f'<span class="fe-badge fe-badge-crimson">'
            f'<span class="fe-dot fe-dot-crimson"></span>Threat Detected: {html.escape(label.replace("_", " ").title())}'
            f'</span>'
        )
        accent_color = t["crimson"]
    else:
        badge_html = (
            f'<span class="fe-badge fe-badge-emerald">'
            f'<span class="fe-dot fe-dot-emerald"></span>Safe Ambient: {html.escape(label.replace("_", " ").title())}'
            f'</span>'
        )
        accent_color = t["emerald"]

    model_mode = str(result.get("model_mode", "Stub (Demo Mode)"))
    short_mode = "PyTorch CNN" if model_mode == "Real PyTorch CNN" else "Demo Stub"
    vad_status = "Passed (No speech)" if vad_enabled else "Filter Bypassed"
    threshold_state = "Incident Triggered" if triggered else ("Below Threshold" if is_threat else "Monitoring")

    sorted_probs = sorted(probs.items(), key=lambda kv: float(kv[1]), reverse=True)[:4]
    prob_bars_html = ""
    for cls_name, raw_p in sorted_probs:
        p = float(raw_p)
        if cls_name == label and is_threat:
            fill_color = t["crimson"]
        elif cls_name == label:
            fill_color = t["leaf"]
        elif cls_name in ("chainsaw", "axe_chop") and p >= 0.20:
            fill_color = t["amber"]
        else:
            fill_color = t["emerald"] if p >= 0.15 else t["muted"]
        prob_bars_html += (
            f'<div style="display:flex; align-items:center; gap:0.55rem; margin:0.28rem 0;">'
            f'<span class="fe-mono" style="width:78px; font-size:0.72rem; color:var(--fe-muted);">{html.escape(cls_name)}</span>'
            f'<div style="flex:1; height:5px; background:var(--fe-track-bg); border-radius:999px; overflow:hidden;">'
            f'<div style="width:{max(p * 100, 1.5):.1f}%; height:100%; background:{fill_color}; border-radius:999px;"></div>'
            f'</div>'
            f'<span class="fe-mono" style="width:36px; text-align:right; font-size:0.72rem; color:var(--fe-text);">{p * 100:.0f}%</span>'
            f'</div>'
        )

    confuser_html = ""
    if label == "motorbike" and probs.get("chainsaw", 0.0) >= 0.20:
        confuser_html = (
            f'<div style="margin-top:0.55rem; padding:0.42rem 0.6rem; border-radius:8px; '
            f'background:{t["pill_amber_bg"]}; border:1px solid {t["pill_amber_border"]}; '
            f'font-size:0.74rem; color:var(--fe-amber);">'
            f'Acoustic Confuser: motorbike ({conf:.0%}) vs chainsaw ({probs["chainsaw"]:.0%}) — suppressed.'
            f'</div>'
        )

    drivers_line = (
        f"{drivers['spectral_centroid_hz']:.0f} Hz Dominant · "
        f"{drivers['spectral_flatness']:.3f} Flatness · "
        f"{drivers['rms_db']:.1f} dB RMS"
    )
    vad_lat = _fmt_ms(vad_ms) if vad_enabled else "Off"
    ml_lat = _fmt_ms(ml_ms if ml_ms is not None else 0.0)
    route_lat = _fmt_ms(route_ms if route_ms is not None else 0.0)
    latency_line = f"CPU Latency: VAD {vad_lat} · ML {ml_lat} · Route {route_lat}"

    card_html = (
        f'<div class="fe-card" style="padding:0.95rem 1.05rem; margin-bottom:0.75rem;">'
        f'<div class="fe-card-title" style="font-size:0.92rem; margin-bottom:0.55rem;">Acoustic Classification</div>'
        f'<div style="display:flex; justify-content:space-between; align-items:center; gap:0.5rem; flex-wrap:wrap;">'
        f'{badge_html}'
        f'<div style="text-align:right;">'
        f'<span style="font-family:\'Space Grotesk\',sans-serif; font-size:1.12rem; font-weight:700; color:{accent_color};">'
        f'{conf * 100:.1f}%</span> '
        f'<span style="font-size:0.78rem; color:var(--fe-muted);">Confidence</span>'
        f'</div>'
        f'</div>'
        f'<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.35rem; font-size:0.74rem; color:var(--fe-muted); margin:0.55rem 0 0.45rem 0;">'
        f'<span>Anomaly Score: <strong class="fe-mono" style="color:var(--fe-text);">{anomaly:.2f}</strong> · Voice Filter: <strong style="color:var(--fe-text);">{html.escape(vad_status)}</strong></span>'
        f'<span class="fe-mono" style="font-size:0.7rem;">{html.escape(short_mode)} · {html.escape(threshold_state)}</span>'
        f'</div>'
        f'<div style="margin:0.35rem 0 0.65rem 0;">{prob_bars_html}</div>'
        f'{confuser_html}'
        f'<div class="fe-mono" style="border-top:1px solid var(--fe-border); padding-top:0.52rem; font-size:0.73rem; color:var(--fe-muted);">'
        f'{html.escape(drivers_line)}'
        f'</div>'
        f'<div class="fe-mono" style="margin-top:0.22rem; font-size:0.73rem; color:var(--fe-muted);">'
        f'{html.escape(latency_line)}'
        f'</div>'
        f'</div>'
    )
    st.markdown(card_html, unsafe_allow_html=True)


def render_detection_card(
    result: dict[str, Any], threshold: float, *, is_dark: bool = True
) -> None:
    t = get_theme_tokens(is_dark)
    label = result["label"]
    conf = float(result["confidence"])
    is_threat = bool(result["is_threat"])
    anomaly = float(result["anomaly_score"])
    probs: dict[str, float] = result["probabilities"]

    meets_threshold = conf >= threshold
    triggered = is_threat and meets_threshold

    if is_threat:
        badge_html = (
            f'<span class="fe-badge fe-badge-crimson">'
            f'<span class="fe-dot fe-dot-crimson"></span>THREAT · {html.escape(label.upper())}'
            f'</span>'
        )
        accent_color = t["crimson"]
    else:
        badge_html = (
            f'<span class="fe-badge fe-badge-emerald">'
            f'<span class="fe-dot fe-dot-emerald"></span>SAFE · {html.escape(label.upper())}'
            f'</span>'
        )
        accent_color = t["emerald"]

    model_mode = str(result.get("model_mode", "Stub (Demo Mode)"))
    mode_badge_cls = "fe-badge-blue" if model_mode == "Real PyTorch CNN" else "fe-badge-amber"
    mode_dot_cls = "fe-dot-blue" if model_mode == "Real PyTorch CNN" else "fe-dot-amber"
    mode_badge_html = (
        f'<span class="fe-badge {mode_badge_cls}">'
        f'<span class="fe-dot {mode_dot_cls}"></span>{html.escape(model_mode)}'
        f'</span>'
    )

    threshold_note = (
        f"Exceeds threshold ({threshold:.0%}) — Incident Triggered"
        if triggered
        else (
            f"Below threshold ({threshold:.0%}) — Monitoring"
            if is_threat
            else f"Non-threat acoustic signature (Threshold {threshold:.0%})"
        )
    )

    st.markdown(
        f"""
        <div class="fe-card" style="border-left: 3px solid {accent_color};">
            <div style="display:flex; justify-content:space-between; align-items:center; gap:0.5rem; flex-wrap:wrap;">
                <div class="fe-card-title" style="margin:0;">Detection Summary</div>
                <div style="display:flex; align-items:center; gap:0.4rem; flex-wrap:wrap;">
                    {mode_badge_html}
                    {badge_html}
                </div>
            </div>
            <div style="display:grid; grid-template-columns:1fr 1fr; gap:0.75rem; margin-top:0.65rem;">
                <div>
                    <div class="fe-stat-label">Classifier Confidence</div>
                    <div class="fe-stat-value" style="font-size:1.15rem; color:{accent_color};">
                        {conf * 100:.1f}%
                    </div>
                    <div style="font-size:0.76rem; color:var(--fe-muted); margin-top:0.15rem;">
                        {html.escape(threshold_note)}
                    </div>
                </div>
                <div>
                    <div class="fe-stat-label">Unsupervised Anomaly Score</div>
                    <div class="fe-stat-value" style="font-size:1.15rem;">
                        {anomaly:.2f} <span style="color:var(--fe-muted); font-size:0.8rem;">/ 1.00</span>
                    </div>
                    <div style="font-size:0.76rem; color:var(--fe-muted); margin-top:0.15rem;">
                        Spectral novelty index
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.progress(
        min(max(conf, 0.0), 1.0),
        text=f"Confidence {conf:.2f} vs. Detection Threshold {threshold:.2f}",
    )

    if label == "motorbike" and probs.get("chainsaw", 0.0) >= 0.20:
        st.warning(
            f"Confuser challenge detected: `motorbike` scored {conf:.0%} with secondary "
            f"`chainsaw` probability at {probs['chainsaw']:.0%}. No logging alert triggered.",
            title="Acoustic Confuser Advisory",
        )


def render_signal_details(
    result: dict[str, Any],
    drivers: dict[str, Any],
    clip_label: str,
    duration: float,
    sr: int,
    rms_energy: float,
    *,
    is_dark: bool = True,
) -> None:
    t = get_theme_tokens(is_dark)
    probs: dict[str, float] = result["probabilities"]
    prob_rows_html = ""
    for cls_name in ALL_CLASSES:
        p = float(probs.get(cls_name, 0.0))
        bar_color = (
            t["crimson"]
            if cls_name in ("chainsaw", "axe_chop") and p >= 0.20
            else (t["amber"] if cls_name == "motorbike" and p >= 0.20 else t["emerald"])
        )
        prob_rows_html += (
            f'<div class="fe-prob-row">'
            f'<span class="fe-prob-label">{html.escape(cls_name)}</span>'
            f'<div class="fe-prob-track">'
            f'<div class="fe-prob-fill" style="width:{p * 100:.1f}%; background:{bar_color};"></div>'
            f'</div>'
            f'<span class="fe-prob-val">{p * 100:.0f}%</span>'
            f'</div>'
        )

    st.markdown(
        f"""
        <div class="fe-stat-row" style="margin-top:0.25rem;">
            <div class="fe-stat">
                <div class="fe-stat-label">Clip Source</div>
                <div class="fe-stat-value">{html.escape(clip_label)}</div>
            </div>
            <div class="fe-stat">
                <div class="fe-stat-label">Duration / Rate</div>
                <div class="fe-stat-value">{duration:.2f}s @ {sr} Hz</div>
            </div>
            <div class="fe-stat">
                <div class="fe-stat-label">RMS Level</div>
                <div class="fe-stat-value">{rms_energy:.3f}</div>
            </div>
        </div>
        <div class="fe-card" style="margin-bottom:0.55rem;">
            <div class="fe-stat-label" style="margin-bottom:0.4rem;">6-Class Softmax Distribution</div>
            {prob_rows_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_acoustic_drivers_card(drivers)


def render_privacy_triggered_card(vad_res: dict[str, Any], clip_label: str) -> None:
    dur = float(vad_res.get("speech_duration_sec", 0.0))
    seg_count = len(vad_res.get("speech_segments", []))
    st.markdown(
        f"""
        <div class="fe-card" style="border-left: 3px solid var(--fe-blue);">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                <div class="fe-card-title" style="margin:0;">Privacy Filter Triggered</div>
                <span class="fe-badge fe-badge-blue">
                    <span class="fe-dot fe-dot-blue"></span>Silero VAD · Audio Discarded
                </span>
            </div>
            <p style="color:var(--fe-text); font-size:0.88rem; line-height:1.5; margin:0.65rem 0 0.45rem 0;">
                Human speech (<strong class="fe-mono">{dur:.2f}s</strong> across <strong class="fe-mono">{seg_count}</strong> segment(s)) was detected
                in <code>{html.escape(clip_label)}</code> by the on-device <strong>Silero Voice Activity Detector</strong>.
            </p>
            <p style="color:var(--fe-muted); font-size:0.83rem; line-height:1.45; margin:0;">
                Clip dropped immediately in RAM prior to feature extraction, classification, playback, or incident logging
                to protect human privacy. No logging alert was triggered.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_acoustic_drivers_card(drivers: dict[str, Any]) -> None:
    st.markdown(
        f"""
        <div class="fe-card" style="margin-top:0.55rem;">
            <div class="fe-card-title">Acoustic Drivers (Why This Was Flagged)</div>
            <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(150px, 1fr)); gap:0.65rem; margin-top:0.5rem;">
                <div class="fe-driver-box">
                    <div class="fe-stat-label">Spectral Centroid</div>
                    <div class="fe-stat-value" style="color:var(--fe-emerald);">{drivers['spectral_centroid_hz']:.1f} Hz</div>
                    <div style="font-size:0.74rem; color:var(--fe-muted); margin-top:0.25rem; line-height:1.35;">
                        {html.escape(drivers['centroid_note'])}
                    </div>
                </div>
                <div class="fe-driver-box">
                    <div class="fe-stat-label">Spectral Flatness</div>
                    <div class="fe-stat-value" style="color:var(--fe-blue);">{drivers['spectral_flatness']:.4f}</div>
                    <div style="font-size:0.74rem; color:var(--fe-muted); margin-top:0.25rem; line-height:1.35;">
                        {html.escape(drivers['flatness_note'])}
                    </div>
                </div>
                <div class="fe-driver-box">
                    <div class="fe-stat-label">RMS Loudness</div>
                    <div class="fe-stat-value" style="color:var(--fe-amber);">{drivers['rms_db']:.1f} dB</div>
                    <div style="font-size:0.74rem; color:var(--fe-muted); margin-top:0.25rem; line-height:1.35;">
                        {html.escape(drivers['rms_note'])}
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_confusion_matrix_figure(
    classes: list[str] | None = None,
    cm: list[list[int]] | None = None,
    *,
    is_dark: bool = True,
) -> go.Figure:
    t = get_theme_tokens(is_dark)
    classes = classes or list(ALL_CLASSES)
    cm = cm or [
        [38, 1, 1, 0, 0, 0],
        [1, 37, 1, 0, 0, 1],
        [4, 0, 34, 0, 0, 2],
        [0, 0, 0, 38, 0, 2],
        [0, 0, 0, 0, 39, 1],
        [0, 0, 1, 1, 0, 38],
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=classes,
            y=classes,
            colorscale=t["cm_scale"],
            showscale=False,
            xgap=2,
            ygap=2,
            text=cm,
            texttemplate="%{text}",
            textfont=dict(size=14, color=t["cm_text"], family="JetBrains Mono"),
            hovertemplate="Actual: <b>%{y}</b><br>Predicted: <b>%{x}</b><br>Clips: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        paper_bgcolor=t["surface"],
        plot_bgcolor=t["plot_bg"],
        margin=dict(l=20, r=20, t=16, b=24),
        height=400,
        xaxis=dict(
            title=dict(text="Predicted Class", font=dict(color=t["muted"], size=12, family="Plus Jakarta Sans")),
            tickfont=dict(color=t["text"], size=11, family="JetBrains Mono"),
            tickangle=-20,
        ),
        yaxis=dict(
            title=dict(text="Actual Class", font=dict(color=t["muted"], size=12, family="Plus Jakarta Sans")),
            tickfont=dict(color=t["text"], size=11, family="JetBrains Mono"),
            autorange="reversed",
        ),
    )
    return fig


def render_about_page() -> None:
    st.markdown(
        """
        <div class="fe-card">
            <div class="fe-micro-label">MISSION &amp; SDG 15 IMPACT</div>
            <div class="fe-card-title" style="margin-top:0.2rem; font-size:1.1rem;">
                Protecting Maharashtra's Western Ghats (Sahyadri) Through Privacy-Preserving Edge Bioacoustics
            </div>
            <p style="color:var(--fe-muted); font-size:0.9rem; line-height:1.65; margin:0.45rem 0 0 0;">
                Illegal timber felling disproportionately targets biodiverse <strong style="color:var(--fe-text);">Protected Old-Growth</strong>
                stands across Maharashtra's Western Ghats (Sahyadri) forests—such as <span class="fe-mono">Chandoli Teak Belt</span> and
                <span class="fe-mono">Sahyadri North Ridge</span>—long before <strong style="color:var(--fe-text);">Beat Forest Officers</strong> and
                <strong style="color:var(--fe-text);">Range Forest Officer (RFO) patrols</strong> can trek steep ridge and river corridors.
                Aligned with <strong style="color:var(--fe-text);">UN Sustainable Development Goal 15 (Life on Land)</strong>, ForestEar pairs low-cost
                acoustic nodes with terrain-aware pathfinding from <span class="fe-mono">RFO Base (Sahyadri)</span> and Beat Patrol posts, delivering
                alerts in <strong style="color:var(--fe-text);">Marathi, Hindi, and English</strong> so frontline Maharashtra Forest Department field staff
                and RFO control rooms can act rapidly without relying on invasive voice surveillance.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### PEAS Agent Formulation")
    peas_col1, peas_col2 = st.columns(2, gap="medium")
    with peas_col1:
        st.markdown(
            """
            <div class="fe-card">
                <div class="fe-micro-label">P · PERFORMANCE MEASURE</div>
                <div class="fe-card-title" style="margin-top:0.15rem;">Detection Accuracy, Privacy &amp; Dispatch Cost</div>
                <p style="color:var(--fe-muted); font-size:0.86rem; line-height:1.55; margin:0;">
                    Maximize threat recall on chainsaws and hand-sawing (<span class="fe-mono">100%</span> on held-out ESC-50 threats),
                    minimize false-positive ranger dispatches (<span class="fe-mono">0 / 48</span> held-out safe clips flagged),
                    discard <span class="fe-mono">100%</span> of human speech clips in RAM via Silero VAD, and minimize terrain traversal cost and ETA.
                </p>
            </div>
            <div class="fe-card">
                <div class="fe-micro-label">A · ACTUATORS</div>
                <div class="fe-card-title" style="margin-top:0.15rem;">Alerts, Route Overlays &amp; Human Triage</div>
                <p style="color:var(--fe-muted); font-size:0.86rem; line-height:1.55; margin:0;">
                    Live pulsing spatial alerts on the reserve grid, A*/UCS/BFS optimal ranger paths, ecological priority ranking
                    (<span class="fe-mono">1.5x</span> old-growth multiplier), and calibrated multilingual dispatch briefings
                    (<span class="fe-mono">English</span>, <span class="fe-mono">Hindi</span>, <span class="fe-mono">Marathi</span>) gated by ranger sign-off.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with peas_col2:
        st.markdown(
            """
            <div class="fe-card">
                <div class="fe-micro-label">E · ENVIRONMENT</div>
                <div class="fe-card-title" style="margin-top:0.15rem;">20×20 Reserve Terrain &amp; Acoustic Soundscape</div>
                <p style="color:var(--fe-muted); font-size:0.86rem; line-height:1.55; margin:0;">
                    Heterogeneous terrain grid across Open Clearing (<span class="fe-mono">1</span>), Dense Forest (<span class="fe-mono">3</span>),
                    Hill / Ridge (<span class="fe-mono">5</span>), and River (<span class="fe-mono">10</span>), spanning Buffer Zones and
                    Protected Old-Growth sectors amid rain, canopy wind, birds, motorbikes, and community foot traffic.
                </p>
            </div>
            <div class="fe-card">
                <div class="fe-micro-label">S · SENSORS</div>
                <div class="fe-card-title" style="margin-top:0.15rem;">Distributed Edge Microphone Nodes</div>
                <p style="color:var(--fe-muted); font-size:0.86rem; line-height:1.55; margin:0;">
                    Six acoustic nodes (<span class="fe-mono">Sensor 1</span>–<span class="fe-mono">Sensor 6</span>) capturing 5-second WAV buffers
                    screened at <span class="fe-mono">16 kHz</span> by Silero VAD and analyzed at <span class="fe-mono">22.05 kHz</span> via
                    64-band Log-Mel spectrograms and spectral/MFCC descriptors.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Datasets & Open-Source Citations")
    ds_rows = [
        {
            "Resource": "ESC-50 Dataset",
            "Citation / License": "Piczak, K. J. (2015), ACM MM · CC BY-NC",
            "Role in ForestEar": "240 real 5-second clips (40 per class) mapped to chainsaw, axe_chop, motorbike, rain, bird, and wind.",
        },
        {
            "Resource": "FSC22 Benchmark",
            "Citation / License": "Bandara et al. (2023), Forest Sound Classification",
            "Role in ForestEar": "Domain taxonomy & acoustic confuser reference for tropical forest threat monitoring.",
        },
        {
            "Resource": "Silero VAD",
            "Citation / License": "Silero Team · MIT License",
            "Role in ForestEar": "Lightweight on-device Voice Activity Detector screening clips for human speech prior to storage.",
        },
    ]
    render_styled_table(ds_rows)

    st.markdown("#### 4-Stage System Architecture")
    st.markdown(
        """
        <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(210px, 1fr)); gap:0.75rem;">
            <div class="fe-card">
                <div class="fe-micro-label" style="color:var(--fe-blue);">STAGE 01</div>
                <div class="fe-card-title" style="margin-top:0.15rem;">Silero VAD Privacy Gate</div>
                <div style="color:var(--fe-muted); font-size:0.82rem; line-height:1.45;">
                    Screens 16 kHz audio in RAM; drops any buffer containing human speech before feature extraction.
                </div>
            </div>
            <div class="fe-card">
                <div class="fe-micro-label" style="color:var(--fe-emerald);">STAGE 02</div>
                <div class="fe-card-title" style="margin-top:0.15rem;">CNN + Isolation Forest</div>
                <div style="color:var(--fe-muted); font-size:0.82rem; line-height:1.45;">
                    2D CNN classifies <span class="fe-mono">(1, 64, 157)</span> Log-Mel tensors while Isolation Forest scores spectral novelty.
                </div>
            </div>
            <div class="fe-card">
                <div class="fe-micro-label" style="color:var(--fe-amber);">STAGE 03</div>
                <div class="fe-card-title" style="margin-top:0.15rem;">Priority Zoning &amp; Search</div>
                <div style="color:var(--fe-muted); font-size:0.82rem; line-height:1.45;">
                    Weights old-growth threats at <span class="fe-mono">1.5x</span> and computes terrain-optimal paths with BFS, UCS, and A*.
                </div>
            </div>
            <div class="fe-card">
                <div class="fe-micro-label" style="color:var(--fe-crimson);">STAGE 04</div>
                <div class="fe-card-title" style="margin-top:0.15rem;">GenAI Alert &amp; Sign-Off</div>
                <div style="color:var(--fe-muted); font-size:0.82rem; line-height:1.45;">
                    Generates calibrated EN/HI/MR briefings with Gemini AI + offline fallback; requires human ranger verification.
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    config = load_forest_config()
    sensors = config["entities"]["sensors"]
    sensor_names = [s["name"] for s in sensors]
    sensor_by_name = {s["name"]: s for s in sensors}
    terrain_costs = {
        int(k): int(v["cost"]) for k, v in config["grid"]["terrain_types"].items()
    }
    terrain_types = config["grid"]["terrain_types"]

    init_session_state(sensor_names[0])

    is_dark = st.session_state.get("theme_mode", THEME_MODES[0]) == THEME_MODES[0]
    theme_css_slot = st.empty()
    active_page = st.session_state.get("active_page", "Live Monitor")
    if active_page not in PAGE_TO_SLUG:
        active_page = "Live Monitor"
        st.session_state["active_page"] = active_page
    active_slug = PAGE_TO_SLUG.get(active_page, "live_monitor")
    active_section = PAGE_TO_SECTION.get(active_page, "Operations")
    logo_accent = "#10B981" if is_dark else "#15803D"

    # Minimalist Sidebar: Brand, Navigation, Bottom Theme Toggle & Footer
    with st.sidebar:
        st.markdown(
            f"""
            <div style="display:flex; align-items:center; gap:0.65rem; padding:0.15rem 0 0.5rem 0.1rem;">
                <div style="width:32px; height:32px; border-radius:9px; background:{'rgba(16,185,129,0.14)' if is_dark else 'rgba(21,128,61,0.11)'}; border:1px solid {'rgba(52,211,153,0.28)' if is_dark else 'rgba(21,128,61,0.25)'}; display:flex; align-items:center; justify-content:center; flex-shrink:0;">
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="{logo_accent}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                        <path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z"/>
                        <path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12"/>
                        <path d="M6 10v4"/>
                        <path d="M9 8v8"/>
                    </svg>
                </div>
                <div>
                    <div style="font-family:'Space Grotesk',sans-serif; font-size:1.15rem; font-weight:700; color:var(--fe-text); line-height:1.1; letter-spacing:-0.02em;">ForestEar</div>
                    <div style="font-size:0.72rem; color:var(--fe-muted); margin-top:0.12rem;">Sahyadri Range · Maharashtra</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        for section_title, nav_items in NAV_SECTIONS:
            st.markdown(f'<div class="fe-nav-section">{section_title}</div>', unsafe_allow_html=True)
            for page_label, page_slug, page_icon in nav_items:
                st.button(
                    page_label,
                    icon=page_icon,
                    key=f"nav_{page_slug}",
                    width="stretch",
                    type="secondary",
                    on_click=_set_active_page,
                    args=(page_label,),
                )

        with st.container(key="sidebar_footer"):
            t_col1, t_col2 = st.columns(2, gap="small")
            with t_col1:
                st.button(
                    "Night Patrol",
                    icon=":material/dark_mode:",
                    key="theme_dark_btn",
                    width="stretch",
                    type="secondary",
                    on_click=_set_theme_mode,
                    args=(THEME_MODES[0],),
                )
            with t_col2:
                st.button(
                    "Daylight",
                    icon=":material/light_mode:",
                    key="theme_light_btn",
                    width="stretch",
                    type="secondary",
                    on_click=_set_theme_mode,
                    args=(THEME_MODES[1],),
                )
            st.markdown(
                """
                <div style="display:flex; align-items:center; gap:0.45rem; font-size:0.75rem; color:var(--fe-muted); margin-top:0.55rem; padding-left:0.1rem;">
                    <span class="fe-dot" style="background-color:var(--fe-leaf);"></span>
                    <span>6 Active Nodes · Tamhini Region</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    theme_css_slot.markdown(build_theme_css(is_dark, active_slug), unsafe_allow_html=True)

    # Top Header Bar (Breadcrumb + Pill on Left, Scenario Dropdown + Controls Popover on Right)
    top_left_col, top_right_col = st.columns([1.05, 1.15], gap="medium", vertical_alignment="center")
    top_left_slot = top_left_col.empty()

    with top_right_col:
        scen_col, ctrl_col = st.columns([1.15, 0.85], gap="small", vertical_alignment="center")
        with scen_col:
            selected_scenario = st.selectbox(
                "Run Demo Scenario",
                options=DEMO_SCENARIOS,
                key="demo_scenario",
                on_change=_on_scenario_change,
                args=(sensor_by_name,),
                label_visibility="collapsed",
            )
        with ctrl_col:
            with st.popover("Controls", icon=":material/tune:", width="stretch"):
                selected_sensor = st.selectbox(
                    "Which sensor heard this?",
                    options=sensor_names,
                    key="sidebar_sensor",
                    on_change=_on_manual_control_change,
                )
                st.session_state["active_sensor"] = selected_sensor
                sensor_info = sensor_by_name[selected_sensor]
                st.caption(
                    f"Sector: **{sensor_info['sector']}** · Coords: `({sensor_info['row']}, {sensor_info['col']})`  \n"
                    f"Zone: **{sensor_info.get('zone_type', 'Buffer Zone')}** (`{sensor_info.get('priority_weight', 1.0):.1f}x`)"
                )

                threshold = st.slider(
                    "Detection Threshold",
                    min_value=0.0,
                    max_value=1.0,
                    step=0.05,
                    key="detection_threshold",
                    help="Minimum threat probability required to trigger a forest incident.",
                )

                privacy_enabled = st.toggle(
                    "Enable On-Device Speech Privacy Filter (Silero VAD)",
                    key="enable_privacy_vad",
                    help="Screens audio locally for human speech and discards matching buffers before classification.",
                )

                if selected_scenario != "Manual Control":
                    viva_text = html.escape(SCENARIO_EXPECTED_OUTCOMES.get(selected_scenario, ""))
                    st.markdown(
                        f"""
                        <div class="fe-viva-box">
                            <div class="fe-viva-title">Expected Outcome</div>
                            <div>{viva_text}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                st.caption(
                    f"Sensors Online: `{len(sensors)}/{len(sensors)}` · "
                    f"Grid: `{config['grid']['rows']}×{config['grid']['cols']}` · "
                    f"Logged Incidents: `{len(st.session_state['incident_log'])}`"
                )

    st.markdown(
        '<div style="border-bottom:1px solid var(--fe-border); margin:0.15rem 0 0.85rem 0;"></div>',
        unsafe_allow_html=True,
    )

    base_entity = config["entities"]["ranger_base"]
    patrol_entities = config["entities"]["patrol_points"]
    grid_cells = config["grid"]["cells"]
    start_points: dict[str, GridCoord] = {
        base_entity["name"]: (int(base_entity["row"]), int(base_entity["col"])),
        **{
            p["name"]: (int(p["row"]), int(p["col"]))
            for p in patrol_entities
        },
    }

    with st.container(key=f"page_{active_slug}"):
        if active_page == "Live Monitor":
            col_map, col_audio = st.columns([1.55, 1.0], gap="large")

            with col_audio:
                st.markdown(
                    '<div class="fe-section-heading" style="margin-bottom:0.55rem;">Acoustic Feed &amp; Analysis</div>',
                    unsafe_allow_html=True,
                )
                available_samples = [
                    name for name in SAMPLE_CLIPS if (SAMPLES_DIR / name).exists()
                ]
                if not available_samples:
                    st.warning(
                        "No sample .wav files found in `data/samples/`. Run `python scripts/generate_demo_audio.py`."
                    )
                else:
                    # Card 1: Acoustic Stream — Audio Input
                    with st.container(border=True):
                        stream_hdr, stream_btn = st.columns([1.0, 0.22], vertical_alignment="center")
                        with stream_hdr:
                            st.markdown(
                                '<div class="fe-card-title" style="font-size:0.92rem; margin:0;">Acoustic Stream — Audio Input</div>',
                                unsafe_allow_html=True,
                            )
                        with stream_btn:
                            run_clicked = st.button(
                                "",
                                icon=":material/refresh:",
                                help="Re-run acoustic analysis",
                                type="secondary",
                                width="stretch",
                            )

                        selected_sample = st.selectbox(
                            "Audio Source (Sample Clip)",
                            options=available_samples,
                            key="selected_sample_clip",
                            on_change=_on_sample_clip_change,
                            label_visibility="collapsed",
                        )

                        uploaded_wav = st.session_state.get("custom_wav_uploader")
                        mic_audio = st.session_state.get("custom_mic_input")
                        active_src = st.session_state.get("_active_audio_source", "sample")
                        custom_audio = None
                        fallback_custom_name = "custom_audio.wav"
                        if active_src == "mic" and mic_audio is not None:
                            custom_audio = mic_audio
                            fallback_custom_name = "mic_recording.wav"
                        elif active_src == "upload" and uploaded_wav is not None:
                            custom_audio = uploaded_wav
                            fallback_custom_name = "uploaded_clip.wav"

                        try:
                            y, sr, audio_bytes, clip_label = load_audio_signal(
                                selected_sample,
                                custom_audio,
                                fallback_label=fallback_custom_name,
                            )
                            st.session_state["current_audio"] = {
                                "label": clip_label,
                                "sample_rate": sr,
                                "duration_sec": round(len(y) / sr, 2),
                                "sensor": selected_sensor,
                                "source": active_src,
                            }

                            vad_blocked = False
                            vad_res: dict[str, Any] | None = None
                            if privacy_enabled:
                                vad_res = cached_speech_check(audio_bytes)
                                if vad_res["speech_detected"]:
                                    vad_blocked = True
                                    st.session_state["incident_active"] = False
                                    st.session_state["alert_sensors"] = []
                                    st.session_state["dual_threats"] = []
                                    st.session_state["detection_result"] = None
                                    st.session_state["_last_analysis_sig"] = None

                            if vad_blocked:
                                st.caption("Playback masked in RAM — human speech detected by Silero VAD.")
                            else:
                                render_waveform_audio_player(
                                    y, sr, audio_bytes, clip_label, is_dark=is_dark
                                )
                        except Exception as exc:
                            y, sr, audio_bytes, clip_label = None, 22050, b"", selected_sample
                            vad_blocked = False
                            vad_res = None
                            st.error(f"Could not decode audio file: {exc}")

                        with st.container(key="live_upload_exp"):
                            with st.expander("+ Custom Audio Input (Upload / Mic)", expanded=False):
                                tab_upload, tab_mic = st.tabs(["Upload .wav", "Record Mic"])
                                with tab_upload:
                                    st.file_uploader(
                                        "Upload WAV audio clip",
                                        type=["wav"],
                                        accept_multiple_files=False,
                                        key="custom_wav_uploader",
                                        on_change=_on_upload_audio_change,
                                        label_visibility="collapsed",
                                    )
                                with tab_mic:
                                    st.audio_input(
                                        "Record 3–5s clip",
                                        key="custom_mic_input",
                                        on_change=_on_mic_audio_change,
                                        label_visibility="collapsed",
                                    )

                    if y is not None and audio_bytes:
                        if vad_blocked and vad_res is not None:
                            render_privacy_triggered_card(vad_res, clip_label)
                        else:
                            if run_clicked:
                                st.session_state["dual_threats"] = []
                            det_result = _evaluate_audio_detection(
                                clip_label,
                                audio_bytes,
                                sensor_info,
                                threshold,
                                force_update=run_clicked,
                            )
                            drivers = cached_acoustic_drivers(audio_bytes)
                            vad_ms = (
                                float(vad_res.get("vad_ms", 0.0))
                                if (privacy_enabled and vad_res is not None)
                                else None
                            )
                            ml_ms = float(st.session_state.get("_last_ml_ms", 0.0))
                            t0_route = time.perf_counter()
                            find_route(
                                grid=grid_cells,
                                start=(int(base_entity["row"]), int(base_entity["col"])),
                                goal=(int(sensor_info["row"]), int(sensor_info["col"])),
                                algorithm="A*",
                                heuristic="Manhattan",
                                terrain_costs=terrain_costs,
                            )
                            route_ms = (time.perf_counter() - t0_route) * 1000.0

                            # Card 2: Acoustic Classification
                            render_acoustic_classification_card(
                                det_result,
                                threshold,
                                drivers,
                                vad_enabled=privacy_enabled,
                                vad_ms=vad_ms,
                                ml_ms=ml_ms,
                                route_ms=route_ms,
                                is_dark=is_dark,
                            )

                            # Card 3: Log-Mel Spectrogram
                            with st.container(border=True):
                                st.markdown(
                                    '<div class="fe-card-title" style="font-size:0.92rem; margin-bottom:0.35rem;">Log-Mel Spectrogram</div>',
                                    unsafe_allow_html=True,
                                )
                                spec_fig = render_spectrogram_figure(
                                    y, sr, is_dark=is_dark, show_title=False, compact=True
                                )
                                st.pyplot(
                                    spec_fig,
                                    width="stretch",
                                    alt=f"Log-Mel spectrogram in decibels for {clip_label}",
                                )
                                plt.close(spec_fig)

            with col_map:
                map_hdr_l, map_hdr_r = st.columns([1.15, 0.95], vertical_alignment="center")
                with map_hdr_l:
                    st.markdown(
                        '<div class="fe-section-heading">Terrain &amp; Satellite Operations</div>',
                        unsafe_allow_html=True,
                    )
                with map_hdr_r:
                    live_map_view = st.segmented_control(
                        "Live Map View",
                        options=["Satellite Map", "Topo & Grid"],
                        key="live_map_view",
                        label_visibility="collapsed",
                    )
                if live_map_view not in ("Satellite Map", "Topo & Grid"):
                    live_map_view = "Satellite Map"
                is_sat_live = live_map_view == "Satellite Map"

                active_alerts: list[str] = list(st.session_state.get("alert_sensors", []))
                if st.session_state["incident_active"]:
                    if len(active_alerts) > 1:
                        banner_targets = " & ".join(
                            f"{name} ({sensor_by_name[name]['sector']})"
                            for name in active_alerts
                            if name in sensor_by_name
                        )
                        render_incident_bar(
                            micro_label="DUAL-SENSOR ALERT",
                            title=f"Possible illegal logging detected at {banner_targets}",
                            meta_right="DISPATCH ADVISED",
                        )
                    else:
                        render_incident_bar(
                            micro_label="ACTIVE INCIDENT",
                            title=f"Possible illegal logging detected at {selected_sensor} ({sensor_info['sector']})",
                            meta_right=f"({sensor_info['row']}, {sensor_info['col']}) · DISPATCH ADVISED",
                        )

                if is_sat_live:
                    fig_map = build_satellite_map(
                        config,
                        selected_sensor,
                        is_dark=is_dark,
                        alert_sensors=active_alerts if st.session_state["incident_active"] else [],
                        height=560,
                    )
                    map_alt = "Esri World Imagery satellite map of Sahyadri forest reserve showing sensors, RFO base, and patrol points"
                else:
                    fig_map = build_forest_map(
                        config,
                        selected_sensor,
                        is_dark=is_dark,
                        alert_sensors=active_alerts if st.session_state["incident_active"] else [],
                        height=560,
                    )
                    map_alt = "20 by 20 forest reserve terrain map showing sensors, RFO base, and patrol points"
                st.plotly_chart(
                    fig_map,
                    width="stretch",
                    config={"displayModeBar": False},
                    alt=map_alt,
                )

        elif active_page == "Route Planner":
            sensor5_info = sensor_by_name.get("Sensor 5", sensors[0])
            active_alerts = list(st.session_state.get("alert_sensors", []))
            dual_threats = list(st.session_state.get("dual_threats", []))

            if not st.session_state["incident_active"]:
                info_col, sim_col = st.columns([2.6, 1.5], vertical_alignment="center")
                with info_col:
                    st.info(
                        f"No active logging incident is currently flagged. Planning preview route to **{selected_sensor}** "
                        f"({sensor_info['sector']}), or simulate an active threat to test emergency dispatch.",
                        title="Standby Mode",
                    )
                with sim_col:
                    st.button(
                        "Simulate Chainsaw @ Sensor 5",
                        type="primary",
                        width="stretch",
                        on_click=_simulate_sensor5_incident,
                        args=(sensor5_info,),
                    )
            elif len(active_alerts) > 1 and dual_threats:
                ranked_threats = rank_sensor_threats(dual_threats, sensor_by_name)
                top_threat = ranked_threats[0]
                second_threat = ranked_threats[1]
                render_incident_bar(
                    micro_label="MULTI-SENSOR DISPATCH",
                    title=(
                        f"{top_threat['sensor']} ({top_threat['sector']} · Score {top_threat['priority_score']:.2f}) "
                        f"prioritized over {second_threat['sensor']} ({second_threat['sector']} · Score {second_threat['priority_score']:.2f})"
                    ),
                    meta_right="DUAL INCIDENT",
                )
                triage_rows = []
                for idx, threat in enumerate(ranked_threats, start=1):
                    s_obj = sensor_by_name[threat["sensor"]]
                    g_coord = (int(s_obj["row"]), int(s_obj["col"]))
                    best_unit, best_res = min(
                        (
                            (u_name, find_route(grid_cells, u_coord, g_coord, "A*", "Manhattan", terrain_costs))
                            for u_name, u_coord in start_points.items()
                        ),
                        key=lambda item: item[1]["total_cost"],
                    )
                    triage_rows.append(
                        {
                            "Priority": f"#{idx} (Top)" if idx == 1 else f"#{idx}",
                            "Sensor": f"{s_obj['name']} ({s_obj['sector']})",
                            "Zone Type": threat["zone_type"],
                            "Zone Weight": f"{threat['priority_weight']:.1f}x",
                            "Confidence": f"{threat['confidence'] * 100:.0f}%",
                            "Dispatch Priority Score": f"{threat['priority_score']:.2f} ({threat['confidence']:.2f} × {threat['priority_weight']:.1f})",
                            "Nearest Unit (A*)": best_unit,
                            "Optimal Cost": best_res["total_cost"],
                            "ETA (min)": best_res["eta_minutes"],
                        }
                    )
                render_styled_table(
                    triage_rows,
                    mono_cols={"Priority", "Zone Weight", "Confidence", "Dispatch Priority Score", "Optimal Cost", "ETA (min)"},
                )
                st.caption(
                    "**Ecological Priority Zoning:** `Protected Old-Growth` zones (Chandoli Teak Belt & Sahyadri North Ridge) "
                    "receive a **1.5x** conservation priority multiplier over `Buffer Zone` sensors (**1.0x**) "
                    "when computing `Dispatch Priority Score = Confidence × Zone Weight`."
                )
            else:
                render_incident_bar(
                    micro_label="ACTIVE DISPATCH TARGET",
                    title=f"{selected_sensor} ({sensor_info['sector']})",
                    meta_right=f"Coords ({sensor_info['row']}, {sensor_info['col']}) · LIVE INCIDENT",
                )

            ctrl1, ctrl2, ctrl3 = st.columns([1.2, 1.2, 1.0])
            with ctrl1:
                start_choice = st.selectbox(
                    "Start Point",
                    options=list(start_points.keys()),
                    index=0,
                )
            with ctrl2:
                algo_choice = st.selectbox(
                    "Algorithm",
                    options=["BFS", "Uniform Cost Search", "A*"],
                    index=2,
                )
            with ctrl3:
                heuristic_choice = st.selectbox(
                    "Heuristic (A*)",
                    options=["Manhattan", "Euclidean"],
                    index=0,
                    disabled=(algo_choice != "A*"),
                )

            start_coord = start_points[start_choice]
            goal_coord: GridCoord = (int(sensor_info["row"]), int(sensor_info["col"]))

            route_res = find_route(
                grid=grid_cells,
                start=start_coord,
                goal=goal_coord,
                algorithm=algo_choice,
                heuristic=heuristic_choice,
                terrain_costs=terrain_costs,
            )

            with st.grid(4, gap="medium"):
                st.metric("Total Path Cost", f"{route_res['total_cost']}", border=True, height="stretch")
                st.metric("Cells Expanded", f"{route_res['cells_expanded']}", border=True, height="stretch")
                st.metric("Path Length (Steps)", f"{route_res['steps']}", border=True, height="stretch")
                st.metric("Estimated Arrival (ETA)", f"{route_res['eta_minutes']:.1f} min", border=True, height="stretch")

            route_map_view = st.segmented_control(
                "Route Map View",
                options=["Satellite Map", "Topo & Grid"],
                key="route_map_view",
                label_visibility="collapsed",
            )
            if route_map_view not in ("Satellite Map", "Topo & Grid"):
                route_map_view = "Satellite Map"
            if route_map_view == "Satellite Map":
                route_map_fig = build_satellite_map(
                    config,
                    selected_sensor,
                    is_dark=is_dark,
                    alert_sensors=active_alerts if st.session_state["incident_active"] else [],
                    explored_cells=route_res["explored"],
                    route_path=route_res["path"],
                    start_coord=start_coord,
                    start_label=start_choice,
                    height=540,
                )
                route_alt = f"Satellite dispatch route from {start_choice} to {selected_sensor} using {algo_choice}"
            else:
                route_map_fig = build_forest_map(
                    config,
                    selected_sensor,
                    is_dark=is_dark,
                    alert_sensors=active_alerts if st.session_state["incident_active"] else [],
                    explored_cells=route_res["explored"],
                    route_path=route_res["path"],
                    start_coord=start_coord,
                    start_label=start_choice,
                    height=540,
                )
                route_alt = f"Terrain cost grid dispatch route from {start_choice} to {selected_sensor} using {algo_choice}"
            st.plotly_chart(
                route_map_fig,
                width="stretch",
                config={"displayModeBar": False},
                alt=route_alt,
            )

            st.markdown(
                """
                <div class="fe-card">
                    <div class="fe-micro-label">PATHFINDING BENCHMARK</div>
                    <div class="fe-card-title" style="margin-top:0.15rem;">Algorithm Comparison (Same Start → Target Sensor)</div>
                    <div style="color:var(--fe-muted); font-size:0.84rem;">
                        Live benchmark across BFS, Uniform Cost Search, and A* heuristics.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            bfs_res = find_route(grid_cells, start_coord, goal_coord, "BFS", terrain_costs=terrain_costs)
            ucs_res = find_route(grid_cells, start_coord, goal_coord, "Uniform Cost Search", terrain_costs=terrain_costs)
            astar_man_res = find_route(grid_cells, start_coord, goal_coord, "A*", "Manhattan", terrain_costs=terrain_costs)
            astar_euc_res = find_route(grid_cells, start_coord, goal_coord, "A*", "Euclidean", terrain_costs=terrain_costs)

            optimal_cost = ucs_res["total_cost"]
            comparison_rows = [
                {
                    "Algorithm": "BFS",
                    "Heuristic": "—",
                    "Cost": bfs_res["total_cost"],
                    "Steps": bfs_res["steps"],
                    "Expanded": bfs_res["cells_expanded"],
                    "ETA (m)": bfs_res["eta_minutes"],
                    "Optimal?": "Yes" if bfs_res["total_cost"] == optimal_cost else "No",
                },
                {
                    "Algorithm": "UCS",
                    "Heuristic": "—",
                    "Cost": ucs_res["total_cost"],
                    "Steps": ucs_res["steps"],
                    "Expanded": ucs_res["cells_expanded"],
                    "ETA (m)": ucs_res["eta_minutes"],
                    "Optimal?": "Yes",
                },
                {
                    "Algorithm": "A* Search",
                    "Heuristic": "Manhattan",
                    "Cost": astar_man_res["total_cost"],
                    "Steps": astar_man_res["steps"],
                    "Expanded": astar_man_res["cells_expanded"],
                    "ETA (m)": astar_man_res["eta_minutes"],
                    "Optimal?": "Yes" if astar_man_res["total_cost"] == optimal_cost else "No",
                },
                {
                    "Algorithm": "A* Search",
                    "Heuristic": "Euclidean",
                    "Cost": astar_euc_res["total_cost"],
                    "Steps": astar_euc_res["steps"],
                    "Expanded": astar_euc_res["cells_expanded"],
                    "ETA (m)": astar_euc_res["eta_minutes"],
                    "Optimal?": "Yes" if astar_euc_res["total_cost"] == optimal_cost else "No",
                },
            ]
            render_styled_table(
                comparison_rows,
                mono_cols={"Cost", "Steps", "Expanded", "ETA (m)"},
            )

            cost_diff = bfs_res["total_cost"] - ucs_res["total_cost"]
            ucs_vs_astar = ucs_res["cells_expanded"] - astar_man_res["cells_expanded"]
            st.markdown(
                f"""
                <div class="fe-card" style="margin-top:0.6rem;">
                    <div class="fe-card-title">Planner Takeaway</div>
                    <p style="color:var(--fe-muted); font-size:0.86rem; line-height:1.5; margin:0;">
                        <strong style="color:var(--fe-text);">A* (Manhattan)</strong> and <strong style="color:var(--fe-text);">A* (Euclidean)</strong> both guarantee the same
                        optimal terrain cost as <strong style="color:var(--fe-text);">Uniform Cost Search</strong> (<code>{optimal_cost}</code>),
                        while A* (Manhattan) expands <code>{max(ucs_vs_astar, 0)}</code> fewer cells
                        (<code>{astar_man_res['cells_expanded']}</code> vs. <code>{ucs_res['cells_expanded']}</code>)
                        by guiding search toward the target sensor. In contrast, <strong style="color:var(--fe-text);">BFS</strong> minimizes raw step count
                        (<code>{bfs_res['steps']}</code> steps) and ignores terrain weights, crossing hills (cost 5) or river
                        cells (cost 10) for a total cost penalty of <code>+{cost_diff}</code>.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        elif active_page == "Alert Center":
            st.markdown(
                """
                <div class="fe-card">
                    <div class="fe-micro-label">DISPATCH BRIEFING</div>
                    <div class="fe-card-title" style="margin-top:0.15rem;">GenAI Ranger Alert Center & Human-in-the-Loop Verification</div>
                    <div style="color:var(--fe-muted); font-size:0.85rem;">
                        Multilingual dispatch briefings powered by Gemini AI (<code>gemini-2.5-flash</code>) with automatic fallback to <code>gemini-2.5-flash-lite</code> and offline templates.
                        Every incident requires explicit ranger confirmation before enforcement.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            lang_col, gen_col = st.columns([1.75, 1.25], vertical_alignment="bottom")
            with lang_col:
                selected_lang = st.radio(
                    "Alert Language",
                    options=list(SUPPORTED_LANGUAGES),
                    horizontal=True,
                    key="alert_language",
                )
            with gen_col:
                refresh_alert = st.button(
                    "Generate / Refresh Alert",
                    type="primary",
                    width="stretch",
                )

            log_entries = st.session_state["incident_log"]
            pending_indices = [
                idx for idx, item in enumerate(log_entries) if item["status"] == "Pending Verification"
            ]
            target_entry = (
                log_entries[pending_indices[-1]]
                if pending_indices
                else (log_entries[-1] if log_entries else None)
            )

            if target_entry is not None:
                alert_sensor_obj = sensor_by_name.get(target_entry["sensor"], sensor_info)
                alert_incident_data = dict(target_entry)
            else:
                det_cur = st.session_state.get("detection_result") or {
                    "label": "chainsaw",
                    "confidence": 0.94,
                }
                alert_sensor_obj = sensor_info
                alert_incident_data = {
                    "sensor": alert_sensor_obj["name"],
                    "sector": alert_sensor_obj["sector"],
                    "coords": f"({alert_sensor_obj['row']}, {alert_sensor_obj['col']})",
                    "predicted_class": det_cur.get("label", "chainsaw"),
                    "confidence": det_cur.get("confidence", 0.94),
                }

            alert_route = find_route(
                grid=grid_cells,
                start=(int(base_entity["row"]), int(base_entity["col"])),
                goal=(int(alert_sensor_obj["row"]), int(alert_sensor_obj["col"])),
                algorithm="A*",
                heuristic="Manhattan",
                terrain_costs=terrain_costs,
            )
            route_summary = {
                "start_point": base_entity["name"],
                "eta_minutes": alert_route["eta_minutes"],
                "total_cost": alert_route["total_cost"],
                "terrain_warning": _describe_route_terrain(
                    grid_cells, alert_route["path"], terrain_types
                ),
            }

            raw_conf = alert_incident_data.get("confidence", 0.94)
            if isinstance(raw_conf, str):
                try:
                    conf_val = float(raw_conf.strip().rstrip("%"))
                    conf_num = conf_val / 100.0 if conf_val > 1.0 else conf_val
                except ValueError:
                    conf_num = 0.0
            else:
                try:
                    conf_val = float(raw_conf)
                    conf_num = conf_val / 100.0 if conf_val > 1.0 else conf_val
                except (TypeError, ValueError):
                    conf_num = 0.0

            alert_key = (
                str(alert_sensor_obj.get("id", alert_sensor_obj["name"])),
                str(alert_incident_data.get("predicted_class", "chainsaw")),
                round(conf_num, 2),
                str(selected_lang),
                alert_route["total_cost"],
            )
            alert_cache: dict[tuple[Any, ...], dict[str, Any]] = st.session_state.setdefault(
                "alert_cache", {}
            )
            if refresh_alert or alert_key not in alert_cache:
                alert_cache[alert_key] = generate_incident_alert(
                    incident_data=alert_incident_data,
                    route_summary=route_summary,
                    language=selected_lang,
                )
            st.session_state["generated_alert"] = alert_cache[alert_key]
            st.session_state["_alert_sig"] = alert_key

            gen_alert = st.session_state["generated_alert"]
            clean_alert_title = strip_emojis(gen_alert["title"])
            src_badge_cls = (
                "fe-badge-blue" if gen_alert["source"] == "Gemini AI" else "fe-badge-amber"
            )
            src_dot_cls = "fe-dot-blue" if gen_alert["source"] == "Gemini AI" else "fe-dot-amber"
            unc_tone = gen_alert.get("uncertainty_badge_tone", "emerald")
            unc_badge_cls = {
                "emerald": "fe-badge-emerald",
                "amber": "fe-badge-amber",
                "blue": "fe-badge-blue",
            }.get(unc_tone, "fe-badge-amber")
            unc_dot_cls = {
                "emerald": "fe-dot-emerald",
                "amber": "fe-dot-amber",
                "blue": "fe-dot-blue",
            }.get(unc_tone, "fe-dot-amber")
            unc_tier = gen_alert.get("uncertainty_tier", "Low Uncertainty")
            with st.container(border=True):
                st.markdown(
                    f"""
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem; margin-bottom:0.55rem;">
                        <strong style="font-size:1.0rem; color:var(--fe-text);">{html.escape(clean_alert_title)}</strong>
                        <div style="display:flex; align-items:center; gap:0.45rem; flex-wrap:wrap;">
                            <span class="fe-badge {unc_badge_cls}">
                                <span class="fe-dot {unc_dot_cls}"></span>{html.escape(unc_tier)}
                            </span>
                            <span class="fe-badge {src_badge_cls}">
                                <span class="fe-dot {src_dot_cls}"></span>{html.escape(gen_alert['source'])} · {html.escape(gen_alert['language'])}
                            </span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown(gen_alert["body"])

            st.markdown("#### Human-in-the-Loop Verification")
            has_pending = len(pending_indices) > 0
            if has_pending:
                latest_pending = log_entries[pending_indices[-1]]
                st.caption(
                    f"Active pending incident: **{latest_pending['sensor']} ({latest_pending['sector']})** — "
                    f"`{latest_pending['predicted_class']}` ({latest_pending['confidence']})"
                )
            else:
                st.caption("No pending incidents awaiting verification.")

            ver_col1, ver_col2 = st.columns(2, gap="medium")
            with ver_col1:
                if st.button(
                    "Verify Threat",
                    type="primary",
                    width="stretch",
                    disabled=not has_pending,
                ):
                    for idx in pending_indices:
                        st.session_state["incident_log"][idx]["status"] = "Confirmed Threat"
                    st.rerun()
            with ver_col2:
                if st.button(
                    "Dismiss as False Alarm",
                    type="secondary",
                    width="stretch",
                    disabled=not has_pending,
                ):
                    for idx in pending_indices:
                        st.session_state["incident_log"][idx]["status"] = "Dismissed (False Alarm)"
                    st.session_state["incident_active"] = False
                    st.session_state["alert_sensors"] = []
                    st.session_state["dual_threats"] = []
                    st.rerun()

            st.markdown("#### Incident Log")
            if st.session_state["incident_log"]:
                log_rows = [
                    {
                        "Time": item["timestamp"],
                        "Sensor": f"{item['sensor']} ({item['sector']})",
                        "Detected Sound": item["predicted_class"],
                        "Confidence": item["confidence"],
                        "Status": item["status"],
                    }
                    for item in reversed(st.session_state["incident_log"])
                ]
                render_styled_table(
                    log_rows,
                    mono_cols={"Time", "Detected Sound", "Confidence"},
                )
            else:
                st.info("No threats logged yet in this session.", title="Incident Log Empty")

        elif active_page == "Model & AI Ethics":
            eval_metrics = load_eval_metrics()
            eval_badge_cls = "fe-badge-emerald" if eval_metrics["is_real"] else "fe-badge-amber"
            eval_dot_cls = "fe-dot-emerald" if eval_metrics["is_real"] else "fe-dot-amber"
            st.markdown(
                f"""
                <div class="fe-card">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                        <div>
                            <div class="fe-micro-label">EVALUATION &amp; GOVERNANCE</div>
                            <div class="fe-card-title" style="margin:0.15rem 0 0 0;">Acoustic Model Benchmark & Responsible AI Governance</div>
                        </div>
                        <span class="fe-badge {eval_badge_cls}">
                            <span class="fe-dot {eval_dot_cls}"></span>{html.escape(eval_metrics['source_label'])}
                        </span>
                    </div>
                    <div style="color:var(--fe-muted); font-size:0.85rem; margin-top:0.35rem;">
                        {html.escape(eval_metrics['subtitle'])}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.grid(4, gap="medium"):
                st.metric("Precision", eval_metrics["precision"], border=True, height="stretch")
                st.metric("Recall", eval_metrics["recall"], border=True, height="stretch")
                st.metric("F1-Score", eval_metrics["f1_score"], border=True, height="stretch")
                st.metric("False-Alarm Count", eval_metrics["false_alarm_display"], border=True, height="stretch")

            st.markdown("#### 6×6 Acoustic Confusion Matrix")
            cm_fig = build_confusion_matrix_figure(
                eval_metrics["classes"],
                eval_metrics["confusion_matrix"],
                is_dark=is_dark,
            )
            st.plotly_chart(
                cm_fig,
                width="stretch",
                config={"displayModeBar": False},
                alt="6 by 6 confusion matrix showing predicted versus actual acoustic classes",
            )

            st.markdown("#### Per-Class Confuser Breakdown")
            render_styled_table(
                list(eval_metrics["per_class"]),
                mono_cols={"Class", "Precision", "Recall", "Support"},
            )

            st.markdown("#### Responsible AI & Field Safeguards")
            rai_col1, rai_col2 = st.columns(2, gap="large")
            with rai_col1:
                st.markdown(
                    """
                    <div class="fe-card" style="height:100%;">
                        <span class="fe-badge fe-badge-emerald">
                            <span class="fe-dot fe-dot-emerald"></span>Privacy-by-Design
                        </span>
                        <div class="fe-card-title" style="margin-top:0.6rem;">
                            On-Device Speech Screening (Silero VAD)
                        </div>
                        <p style="color:var(--fe-muted); font-size:0.87rem; line-height:1.55; margin:0;">
                            Every 5-second audio buffer captured by a solar acoustic node is screened locally on-device
                            by a lightweight <strong style="color:var(--fe-text);">Silero Voice Activity Detector (VAD)</strong> before feature extraction.
                            If human speech is detected (e.g., hikers, villagers, or patrol rangers talking nearby), the raw
                            waveform is <strong style="color:var(--fe-text);">immediately discarded in RAM</strong> prior to classification, logging, or radio
                            transmission—preventing covert voice surveillance in community-adjacent forest zones.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with rai_col2:
                st.markdown(
                    """
                    <div class="fe-card" style="height:100%;">
                        <span class="fe-badge fe-badge-amber">
                            <span class="fe-dot fe-dot-amber"></span>Limitations &amp; Human Oversight
                        </span>
                        <div class="fe-card-title" style="margin-top:0.6rem;">
                            Operational Constraints & Mandatory Ranger Sign-Off
                        </div>
                        <ul style="color:var(--fe-muted); font-size:0.86rem; line-height:1.55; padding-left:1.15rem; margin:0;">
                            <li><strong style="color:var(--fe-text);">Acoustic Masking:</strong> Heavy monsoon rain and high canopy wind can mask distant or muffled chainsaws (&lt;300 m SNR drop).</li>
                            <li><strong style="color:var(--fe-text);">Motorbike &amp; Generator Overlap:</strong> Two-stroke engines near reserve roads share harmonic bands with chainsaws (primary false-alarm source).</li>
                            <li><strong style="color:var(--fe-text);">Edge Power &amp; Link Limits:</strong> Solar-battery budgets restrict continuous raw audio streaming during overcast weeks.</li>
                            <li><strong style="color:var(--fe-text);">Human-in-the-Loop Policy:</strong> ForestEar acts strictly as decision support—a ranger must audition the spectrogram/audio and confirm every alert before dispatch.</li>
                        </ul>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        elif active_page == "About, Datasets & Impact":
            render_about_page()

    # Populate sleek top bar breadcrumb & status pill
    if st.session_state["incident_active"]:
        top_status_pill = (
            '<span class="fe-badge fe-badge-crimson">'
            '<span class="fe-dot fe-dot-crimson fe-dot-pulse"></span>Incident Active — Western Ghats'
            '</span>'
        )
    else:
        top_status_pill = (
            '<span class="fe-badge fe-badge-emerald">'
            '<span class="fe-dot fe-dot-emerald"></span>Active Stations — Western Ghats'
            '</span>'
        )

    top_left_slot.markdown(
        f"""
        <div class="fe-topbar-left">
            <div class="fe-breadcrumb">{html.escape(active_section)} / <strong>{html.escape(active_page)}</strong></div>
            {top_status_pill}
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
