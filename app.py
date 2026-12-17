"""
AI-Based Ethiopian Birr Recognition System
==========================================
Streamlit application for recognising Ethiopian Birr denominations
(5, 10, 50, 100, 200 Birr) using a MobileNetV2 transfer-learning model.

Run with:
    streamlit run app.py
"""

import io
import os
import sys
import base64
import tempfile
import pathlib

import numpy as np
import streamlit as st
from PIL import Image

# Mandatory safety disclaimer (verbatim, single source of truth)
DISCLAIMER = ("This system provides experimental AI-based currency screening only. It does not officially authenticate Ethiopian Birr. Results may be incorrect. If a note is suspected to be counterfeit, seek verification from an authorized financial institution.")

# Authenticity-screening module (falls back safely if unavailable)
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "src"))
try:
    from authenticity import screen as authenticity_screen
    from authenticity import is_available as authenticity_available
    from authenticity import DATA_REQUIREMENTS as AUTH_DATA_REQUIREMENTS
except Exception:  # pragma: no cover
    authenticity_screen = None
    authenticity_available = None
    AUTH_DATA_REQUIREMENTS = []

# Two-stage presence detector (experimental — see src/presence.py for limits)
try:
    from presence import screen as presence_screen
    from presence import is_presence_available
    from presence import RESULT_NO_BIRR, RESULT_UNCERTAIN, RESULT_UNAVAILABLE
    _PRESENCE_IMPORTED = True
except Exception:  # pragma: no cover
    presence_screen = None
    is_presence_available = lambda: False
    RESULT_NO_BIRR     = "No Ethiopian Birr detected."
    RESULT_UNCERTAIN   = "Unable to determine. Please capture another image."
    RESULT_UNAVAILABLE = "Presence check unavailable."
    _PRESENCE_IMPORTED = False

# ---------------------------------------------------------------------------
# Page configuration — must be the very first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Ethiopian Birr Recognition",
    page_icon="💵",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Constants (duplicated here so app.py works standalone without src/ on path)
# ---------------------------------------------------------------------------
MODEL_PATH  = pathlib.Path("models/birr_five_class_ft_best.keras")
IMG_SIZE    = 224
# Class order matches the explicit class_names parameter passed during training
# in src/train_five_class.py and src/fine_tune_five_class.py.
# Both scripts called image_dataset_from_directory with:
#   class_names=["5", "10", "50", "100", "200"]
# so neuron 0="5", 1="10", 2="50", 3="100", 4="200".
CLASS_NAMES = ["5", "10", "50", "100", "200"]

# Ethiopian flag / currency colour palette
_C = {
    "green":  "#078930",
    "yellow": "#FCDD09",
    "red":    "#DA121A",
    "blue":   "#0F47AF",
    "dark":   "#1a1a2e",
    "white":  "#FFFFFF",
}

# ---------------------------------------------------------------------------
# Global CSS
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <style>
        /* Background */
        .stApp {{ background-color: #f0f2f6; }}

        /* Hero banner */
        .hero-banner {{
            background: linear-gradient(135deg,
                {_C['green']} 0%, {_C['blue']} 55%, {_C['dark']} 100%);
            border-radius: 16px;
            padding: 36px 32px 28px;
            margin-bottom: 6px;
            text-align: center;
            box-shadow: 0 6px 24px rgba(0,0,0,0.20);
        }}
        .hero-banner h1 {{
            color: {_C['yellow']};
            font-size: 2.0rem;
            font-weight: 800;
            margin: 0 0 6px;
            text-shadow: 1px 1px 4px rgba(0,0,0,0.5);
        }}
        .hero-banner p {{
            color: #d8e0ea;
            font-size: 0.95rem;
            margin: 0;
        }}

        /* Ethiopian flag stripe */
        .flag-stripe {{
            height: 7px;
            border-radius: 4px;
            background: linear-gradient(90deg,
                {_C['green']}  33.3%,
                {_C['yellow']} 33.3% 66.6%,
                {_C['red']}    66.6%);
            margin: 10px 0 24px;
        }}

        /* How-to instruction card */
        .howto-card {{
            background: #eef4ff;
            border: 1px solid #c3d9f7;
            border-radius: 12px;
            padding: 14px 20px;
            margin-bottom: 18px;
            font-size: 0.90rem;
            color: #1a3a5c;
            line-height: 1.6;
        }}
        .howto-card b {{ color: {_C['blue']}; }}

        /* Prediction result card */
        .result-card {{
            background: {_C['white']};
            border-radius: 14px;
            padding: 26px 30px 20px;
            border-left: 7px solid {_C['green']};
            box-shadow: 0 4px 18px rgba(0,0,0,0.11);
            margin: 18px 0 10px;
        }}
        .result-denom {{
            font-size: 2.6rem;
            font-weight: 800;
            color: {_C['dark']};
            margin: 0 0 2px;
            line-height: 1.1;
        }}
        .result-sublabel {{
            font-size: 0.95rem;
            color: #666;
            margin-bottom: 16px;
        }}
        .conf-row {{
            font-size: 0.95rem;
            font-weight: 700;
            color: #333;
            margin-bottom: 6px;
        }}

        /* Probability mini-bars in the expander */
        .prob-row {{
            display: flex;
            align-items: center;
            margin-bottom: 6px;
            gap: 10px;
        }}
        .prob-label {{
            width: 72px;
            font-size: 0.88rem;
            font-weight: 600;
            color: #444;
            text-align: right;
        }}
        .prob-bar-bg {{
            flex: 1;
            background: #e9ecef;
            border-radius: 6px;
            height: 14px;
            overflow: hidden;
        }}
        .prob-bar-fill {{
            height: 14px;
            border-radius: 6px;
            background: {_C['green']};
        }}
        .prob-pct {{
            width: 46px;
            font-size: 0.85rem;
            color: #555;
            text-align: right;
        }}

        /* Info and error boxes */
        .info-box {{
            background: #eaf4ff;
            border: 1px solid #aad4f5;
            border-radius: 10px;
            padding: 13px 18px;
            color: #1a5276;
            font-size: 0.90rem;
            margin-bottom: 16px;
        }}
        .warn-box {{
            background: #fffbea;
            border: 1px solid #f0d060;
            border-radius: 10px;
            padding: 13px 18px;
            color: #7a5c00;
            font-size: 0.90rem;
            margin-top: 10px;
        }}
        .error-box {{
            background: #fff5f5;
            border: 1px solid {_C['red']};
            border-radius: 10px;
            padding: 14px 20px;
            color: #c0392b;
            margin-top: 14px;
            font-size: 0.90rem;
        }}

        /* Upload placeholder */
        .upload-placeholder {{
            text-align: center;
            padding: 52px 16px;
            background: #fff;
            border-radius: 12px;
            border: 2px dashed #c8d0dc;
            color: #9aa5b4;
        }}

        /* Authenticity screening section */
        .auth-unavailable {{
            background: #f4f6f8;
            border: 1px solid #c8d0dc;
            border-radius: 12px;
            padding: 22px 26px;
            text-align: center;
            color: #5a6472;
        }}
        .auth-unavailable h3 {{
            color: #38424e;
            font-size: 1.15rem;
            margin: 0 0 8px;
        }}
        .auth-disclaimer {{
            background: #fff8f0;
            border: 1px solid #f0c060;
            border-radius: 10px;
            padding: 14px 20px;
            color: #7a5c00;
            font-size: 0.88rem;
            line-height: 1.55;
            margin: 16px 0;
        }}
        .auth-requirements {{
            background: #eef4ff;
            border: 1px solid #c3d9f7;
            border-radius: 10px;
            padding: 14px 20px;
            font-size: 0.85rem;
            color: #1a3a5c;
            line-height: 1.6;
            text-align: left;
        }}
        .auth-requirements ul {{ margin: 6px 0 0 18px; padding: 0; }}
        .auth-result-genuine {{
            background: #eef8ee;
            border-left: 6px solid {_C['green']};
            border-radius: 10px;
            padding: 16px 20px;
            margin: 12px 0;
        }}
        .auth-result-fake {{
            background: #fdf0f0;
            border-left: 6px solid {_C['red']};
            border-radius: 10px;
            padding: 16px 20px;
            margin: 12px 0;
        }}
        .auth-result-unsure {{
            background: #f7f4ec;
            border-left: 6px solid {_C['yellow']};
            border-radius: 10px;
            padding: 16px 20px;
            margin: 12px 0;
        }}

        /* Presence-detection result cards */
        .no-birr-box {{
            background: #f4f6f8;
            border: 2px solid #c8d0dc;
            border-radius: 12px;
            padding: 22px 26px;
            text-align: center;
            color: #3a4450;
            margin: 16px 0;
        }}
        .no-birr-box h3 {{
            font-size: 1.3rem;
            margin: 0 0 6px;
            color: #2c3e50;
        }}
        .uncertain-box {{
            background: #fffbf0;
            border: 2px solid #f0c060;
            border-radius: 12px;
            padding: 22px 26px;
            text-align: center;
            color: #7a5c00;
            margin: 16px 0;
        }}
        .uncertain-box h3 {{
            font-size: 1.3rem;
            margin: 0 0 6px;
        }}
        .experimental-banner {{
            background: #fff3cd;
            border: 1px solid #ffc107;
            border-radius: 8px;
            padding: 10px 16px;
            font-size: 0.82rem;
            color: #664d03;
            margin: 8px 0 14px;
            line-height: 1.5;
        }}

        /* Footer */
        .app-footer {{
            text-align: center;
            margin-top: 44px;
            color: #aab;
            font-size: 0.80rem;
            line-height: 1.8;
        }}

        /* Hide default Streamlit footer */
        footer {{ visibility: hidden; }}

        /* Tab styling */
        .stTabs [data-baseweb="tab-list"] {{ gap: 8px; }}
        .stTabs [data-baseweb="tab"] {{
            border-radius: 8px 8px 0 0;
            font-weight: 600;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# TTS helper — gTTS → base64 HTML audio (plays automatically in browser)
# ---------------------------------------------------------------------------
def _speak(text: str) -> bool:
    """
    Generate speech with gTTS and embed it as an autoplay audio element.
    Returns True on success, False if gTTS is unavailable or any error occurs.
    Voice errors never propagate to the caller.
    """
    try:
        from gtts import gTTS

        tts = gTTS(text=text, lang="en", slow=False)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as f:
            tmp_path = f.name
        tts.save(tmp_path)

        with open(tmp_path, "rb") as f:
            audio_bytes = f.read()
        os.unlink(tmp_path)

        b64 = base64.b64encode(audio_bytes).decode()
        st.markdown(
            f"""
            <audio autoplay style="display:none">
                <source src="data:audio/mpeg;base64,{b64}" type="audio/mpeg">
            </audio>
            """,
            unsafe_allow_html=True,
        )
        return True

    except Exception:
        return False


# ---------------------------------------------------------------------------
# Model loader — cached for the session lifetime
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def _load_model():
    """Return (model, error_string). error_string is None on success."""
    try:
        import tensorflow as tf

        if not MODEL_PATH.exists():
            return None, f"Model file not found: {MODEL_PATH.resolve()}"

        model = tf.keras.models.load_model(str(MODEL_PATH))
        return model, None

    except Exception as exc:
        return None, f"Could not load model: {exc}"


# ---------------------------------------------------------------------------
# Preprocessing — exact replica of the training pipeline
# (src/prepare_images.py  +  MobileNetV2 preprocess_input)
# ---------------------------------------------------------------------------
def _preprocess(pil_image: Image.Image) -> np.ndarray:
    """
    1. Convert to RGB.
    2. Resize to fit 224x224 preserving aspect ratio (PIL thumbnail).
    3. Centre on a white 224x224 canvas.
    4. Apply mobilenet_v2.preprocess_input  -> pixel range [-1, 1].
    5. Add batch dimension -> (1, 224, 224, 3).
    """
    import tensorflow as tf

    img = pil_image.convert("RGB")
    img = img.copy()
    img.thumbnail((IMG_SIZE, IMG_SIZE), Image.LANCZOS)

    canvas = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (255, 255, 255))
    canvas.paste(img, ((IMG_SIZE - img.width) // 2,
                       (IMG_SIZE - img.height) // 2))

    arr = np.array(canvas, dtype=np.float32)
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    return np.expand_dims(arr, axis=0)


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
def _predict(model, pil_image: Image.Image) -> tuple:
    """
    Returns (denomination: str, confidence: float, all_probs: dict).
    Raises on failure — callers should catch and display gracefully.
    """
    arr   = _preprocess(pil_image)
    probs = model.predict(arr, verbose=0)[0]           # shape (5,)

    top      = int(np.argmax(probs))
    denom    = CLASS_NAMES[top]
    conf     = float(probs[top])
    all_p    = {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}
    return denom, conf, all_p


# ---------------------------------------------------------------------------
# UI rendering helpers
# ---------------------------------------------------------------------------
def _render_hero():
    st.markdown(
        """
        <div class="hero-banner">
            <h1>&#x1F4B5; Ethiopian Birr Recognition</h1>
            <p>AI-powered denomination recognition &nbsp;&middot;&nbsp;
               MobileNetV2 transfer learning &nbsp;&middot;&nbsp;
               5 &middot; 10 &middot; 50 &middot; 100 &middot; 200 Birr</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="flag-stripe"></div>', unsafe_allow_html=True)


def _render_howto():
    st.markdown(
        """
        <div class="howto-card">
            <b>How to use:</b><br>
            1. Choose <b>Upload Image</b> to select a saved photo, or
               <b>Live Camera</b> to take a photo with your webcam.<br>
            2. Click <b>&#x1F50D; Identify Banknote</b> to run the AI.<br>
            3. The predicted denomination and confidence score will appear below.<br>
            4. Use the <b>&#x2699;&#xFE0F; sidebar</b> to enable voice announcement.<br>
            5. The <b>&#x1F6E1;&#xFE0F; Authenticity Screening</b> tab explains the
               (not-yet-available) counterfeit-screening feature and its limits.
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_image(pil_image: Image.Image, caption: str):
    col_l, col_c, col_r = st.columns([1, 4, 1])
    with col_c:
        st.image(pil_image, caption=caption, use_container_width=True)


def _render_result(denom: str, conf: float, all_probs: dict, enable_tts: bool):
    """Render the prediction result card, probability bars, and optional voice."""
    pct = conf * 100.0

    if pct >= 80:
        border_color = _C["green"]
        status_emoji = "&#x2705;"
    elif pct >= 55:
        border_color = _C["yellow"]
        status_emoji = "&#x26A0;&#xFE0F;"
    else:
        border_color = _C["red"]
        status_emoji = "&#x2753;"

    # Main result card
    st.markdown(
        f"""
        <div class="result-card" style="border-left-color:{border_color};">
            <div class="result-denom">{status_emoji}&nbsp; {denom} Birr</div>
            <div class="result-sublabel">Predicted denomination</div>
            <div class="conf-row">Confidence: {pct:.1f} %</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Streamlit progress bar (native widget)
    st.progress(min(conf, 1.0))

    # All-class probabilities (expandable)
    with st.expander("&#x1F4CA; All class probabilities", expanded=False):
        # Sort highest -> lowest for readability
        sorted_probs = sorted(all_probs.items(), key=lambda x: -x[1])
        for cls, prob in sorted_probs:
            fill_pct = int(prob * 100)
            bar_color = _C["green"] if cls == denom else "#adb5bd"
            st.markdown(
                f"""
                <div class="prob-row">
                    <div class="prob-label">{cls} Birr</div>
                    <div class="prob-bar-bg">
                        <div class="prob-bar-fill"
                             style="width:{fill_pct}%;background:{bar_color};"></div>
                    </div>
                    <div class="prob-pct">{prob*100:.1f} %</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Voice output
    if enable_tts:
        announcement = (
            f"The recognized banknote is {denom} Ethiopian Birr."
        )
        ok = _speak(announcement)
        if not ok:
            st.caption(
                "&#x1F507; Voice output failed. "
                "Check your internet connection or disable voice in the sidebar."
            )

    # Low-confidence advisory
    if pct < 55:
        st.markdown(
            '<div class="warn-box">'
            "&#x26A0; <b>Low confidence</b> — the image may be blurry, poorly lit, "
            "or not an Ethiopian Birr banknote. Try again with a clearer photo."
            "</div>",
            unsafe_allow_html=True,
        )


def _run_prediction(pil_image: Image.Image, model, enable_tts: bool,
                    image_caption: str = "Input image"):
    """
    Show the image, then the Identify button.
    When clicked: runs the two-stage presence + denomination pipeline.
    Falls back to plain denomination classification if presence.py
    is unavailable.
    """
    _render_image(pil_image, image_caption)

    # Use a stable key derived from the caption so upload and camera never share one
    btn_key = "predict_cam" if "Camera" in image_caption else "predict_upl"

    if st.button(
        "🔍 Identify Banknote",
        type="primary",
        use_container_width=True,
        key=btn_key,
    ):
        with st.spinner("Analysing image..."):
            # ── Two-stage path ──────────────────────────────────────────────
            if _PRESENCE_IMPORTED and is_presence_available():
                try:
                    result = presence_screen(pil_image)
                except Exception as exc:
                    st.markdown(
                        f'<div class="error-box">&#x274C; Pipeline error: {exc}</div>',
                        unsafe_allow_html=True,
                    )
                    return

                stage = result.get("stage", "error")

                # -- Presence rejected (image far outside note distribution) --
                if stage == "presence_rejected":
                    st.markdown(
                        '<div class="no-birr-box">'
                        "<h3>&#x1F6AB; No Ethiopian Birr detected.</h3>"
                        "<p style='margin:0'>The image does not appear to "
                        "contain an Ethiopian Birr banknote.</p>"
                        "</div>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        '<div class="experimental-banner">'
                        "&#x26A0;&#xFE0F; <b>Experimental:</b> This check "
                        "uses feature-space distance and has only been tested "
                        "on synthetic junk images, not real photographs. "
                        "White or near-white backgrounds may not be reliably "
                        "rejected. If you are holding a real note, try again "
                        "with the note filling more of the frame."
                        "</div>",
                        unsafe_allow_html=True,
                    )
                    return

                # -- Uncertain ------------------------------------------------
                if stage == "uncertain":
                    st.markdown(
                        '<div class="uncertain-box">'
                        "<h3>&#x2753; Unable to determine.</h3>"
                        "<p style='margin:0'>Please capture another image — "
                        "hold the note flat, in good light, filling most of "
                        "the frame.</p>"
                        "</div>",
                        unsafe_allow_html=True,
                    )
                    if result.get("warning"):
                        st.caption(result["warning"])
                    return

                # -- Classified (or fallback) ---------------------------------
                denom     = result.get("denom")
                conf      = result.get("confidence", 0.0)
                all_probs = result.get("all_probs", {})

                if not denom:
                    st.markdown(
                        f'<div class="error-box">&#x274C; '
                        f'{result.get("label", "Unexpected error")}</div>',
                        unsafe_allow_html=True,
                    )
                    return

                _render_result(denom, conf, all_probs, enable_tts)

                if stage == "fallback" and result.get("warning"):
                    st.caption(f"&#x26A0;&#xFE0F; {result['warning']}")

            # ── Plain fallback (no presence module) ─────────────────────────
            else:
                try:
                    denom, conf, all_probs = _predict(model, pil_image)
                except Exception as exc:
                    st.markdown(
                        f'<div class="error-box">&#x274C; Prediction failed: {exc}</div>',
                        unsafe_allow_html=True,
                    )
                    return
                _render_result(denom, conf, all_probs, enable_tts)


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------
def main():
    _render_hero()

    # ---- Load model + warm up JIT (once per session) ----
    with st.spinner("Loading AI model and warming up..."):
        model, model_error = _load_model()
        # Pre-warm the presence pipeline so the first real prediction
        # doesn't pay the TF JIT compile cost (~1.9 s).
        if _PRESENCE_IMPORTED and model_error is None:
            try:
                from presence import _ensure_loaded
                _ensure_loaded()   # loads combined model + runs dummy warmup
            except Exception:
                pass   # warmup failure is non-fatal

    if model_error:
        st.markdown(
            f'<div class="error-box">&#x274C; {model_error}</div>',
            unsafe_allow_html=True,
        )
        st.stop()

    st.success("Model loaded and ready.", icon="🤖")

    # ---- Sidebar ----
    with st.sidebar:
        st.header("&#x2699;&#xFE0F; Options")

        enable_tts = st.toggle(
            "&#x1F50A; Voice output",
            value=False,
            help=(
                "Announces the predicted denomination aloud using gTTS. "
                "Requires an internet connection."
            ),
        )

        st.markdown("---")
        st.markdown("**Model info**")
        st.markdown("- File: `birr_five_class_ft_best.keras`")
        st.markdown("- Architecture: MobileNetV2 (fine-tuned)")
        st.markdown("- Classes: 5 · 10 · 50 · 100 · 200 Birr")
        st.markdown("- Test accuracy: ~87.01 %")
        presence_ok = _PRESENCE_IMPORTED and is_presence_available()
        st.markdown(f"- Presence check: {'active (experimental)' if presence_ok else 'unavailable'}")
        st.markdown("---")
        st.caption(f"&#x26A0;&#xFE0F; {DISCLAIMER}")

    # ---- How-to instructions ----
    _render_howto()

    # ---- Tabs ----
    tab_upload, tab_camera, tab_auth = st.tabs(
        ["📁 Upload Image", "📷 Live Camera", "🛡️ Authenticity Screening"]
    )

    # ================================================================
    # TAB 1 — Upload
    # ================================================================
    with tab_upload:
        st.markdown(
            '<div class="info-box">'
            "&#x1F4CC; Upload a clear, well-lit photo of a single Ethiopian Birr banknote "
            "(JPG, JPEG, or PNG). Best results: flat surface, no glare, "
            "full note visible."
            "</div>",
            unsafe_allow_html=True,
        )

        uploaded = st.file_uploader(
            "Choose an image file",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
        )

        if uploaded is not None:
            try:
                pil_image = Image.open(uploaded).convert("RGB")
            except Exception as exc:
                st.markdown(
                    f'<div class="error-box">&#x274C; Could not open image: {exc}</div>',
                    unsafe_allow_html=True,
                )
            else:
                _run_prediction(
                    pil_image, model, enable_tts,
                    image_caption=f"Uploaded: {uploaded.name}",
                )
                st.markdown("---")
                if st.button(
                    "🔄 Upload a different image",
                    use_container_width=True,
                    key="reset_upload",
                ):
                    st.rerun()
        else:
            st.markdown(
                """
                <div class="upload-placeholder">
                    <div style="font-size:3.2rem">&#x1F3E6;</div>
                    <p style="margin-top:10px;font-size:0.95rem">
                        No image selected yet.<br>
                        Use the file picker above to choose a banknote photo.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ================================================================
    # TAB 2 — Camera
    # ================================================================
    with tab_camera:
        st.markdown(
            '<div class="info-box">'
            "&#x1F4CC; Click <b>Take photo</b>, hold the banknote flat in good light, "
            "then click <b>&#x1F50D; Identify Banknote</b>. "
            "Allow browser camera access when prompted. "
            "If no camera is detected, use the Upload tab instead."
            "</div>",
            unsafe_allow_html=True,
        )

        camera_frame = st.camera_input(
            "Take a photo of the banknote",
            key="denom_camera",
            help=(
                "Requires browser camera permission. If the preview is black "
                "or the widget reports no camera, check Chrome's camera "
                "permission for localhost, or use the Upload Image tab."
            ),
        )

        if camera_frame is not None:
            try:
                pil_image = Image.open(camera_frame).convert("RGB")
                if pil_image.width < 4 or pil_image.height < 4:
                    raise ValueError(f"Image too small ({pil_image.width}x{pil_image.height})")
            except Exception as exc:
                st.markdown(
                    f'<div class="error-box">&#x274C; Could not process camera image: {exc}<br>'
                    "Try retaking the photo with better lighting.</div>",
                    unsafe_allow_html=True,
                )
            else:
                _run_prediction(
                    pil_image, model, enable_tts,
                    image_caption="Camera capture",
                )
                st.markdown("---")
                if st.button(
                    "🔄 Retake photo",
                    use_container_width=True,
                    key="reset_camera",
                ):
                    # Clear the camera widget's stored value so a new photo
                    # can be taken — st.rerun() alone does NOT clear it.
                    st.session_state.pop("denom_camera", None)
                    st.rerun()
        else:
            st.markdown(
                """
                <div class="upload-placeholder">
                    <div style="font-size:3.2rem">📷</div>
                    <p style="margin-top:10px;font-size:0.95rem">
                        Waiting for a photo.<br>
                        If the camera preview doesn't appear:<br>
                        <span style="font-size:0.82rem">
                        1) Allow camera access when Chrome asks ·
                        2) Check the 🎥 icon in Chrome's address bar ·
                        3) Close other apps using the webcam (Zoom, Teams)<br>
                        Otherwise, use the <b>Upload Image</b> tab.</span>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ================================================================
    # TAB 3 — Authenticity Screening
    # ================================================================
    with tab_auth:
        # Mandatory disclaimer — always visible in this tab
        st.markdown(
            f'<div class="auth-disclaimer">'
            f"<b>&#9888;&#65039; Important:</b> {DISCLAIMER}"
            "</div>",
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="info-box">'
            "&#128218; <b>What this feature will do:</b> assess whether a note "
            "appears <i>likely genuine</i> or <i>potentially counterfeit</i>, or "
            "report <i>unable to determine</i> when evidence is insufficient. "
            "This is separate from denomination recognition."
            "</div>",
            unsafe_allow_html=True,
        )

        if authenticity_available is None or not authenticity_available():
            # ---- Honest "not yet available" state ----
            st.markdown(
                """
                <div class="auth-unavailable">
                    <h3>&#128737;&#65039; Authenticity screening is not yet available</h3>
                    <p style="margin:0">No trained authenticity-screening model exists,
                    because no reliably-labeled dataset of counterfeit Ethiopian Birr
                    notes was found for this project.</p>
                    <p style="margin:10px 0 0">All existing project images are genuine
                    notes labeled by denomination only, and they are being used exactly
                    for that purpose — nothing more.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.expander("📋 What data is required to enable this feature", expanded=False):
                st.markdown(
                    '<div class="auth-requirements"><ul>'
                    + "".join(f"<li>{r}</li>" for r in AUTH_DATA_REQUIREMENTS)
                    + "</ul></div>",
                    unsafe_allow_html=True,
                )
                st.caption(
                    "A separate screening model (independent from the "
                    "denomination model) will be trained only when such a dataset "
                    "is lawfully available, and only after independent evaluation "
                    "of per-denomination precision, recall, F1, and error rates."
                )

            st.caption(
                "No authenticity assessment is being made for any image in this "
                "version. The denomination-recognition tabs remain fully functional."
            )

        else:
            # ---- Screening path (active only when a screening model exists) ----
            st.markdown(
                '<div class="info-box">'
                "&#128247; Upload or capture a photo of the note to screen. "
                "The result is one of: <b>Likely genuine</b>, "
                "<b>Potentially counterfeit</b>, or <b>Unable to determine</b>."
                "</div>",
                unsafe_allow_html=True,
            )

            auth_mode = st.radio(
                "Image source",
                ["Upload image", "Camera capture"],
                horizontal=True,
                key="auth_mode",
            )

            auth_pil = None
            if auth_mode == "Upload image":
                auth_file = st.file_uploader(
                    "Choose a note image",
                    type=["jpg", "jpeg", "png"],
                    key="auth_uploader",
                    label_visibility="collapsed",
                )
                if auth_file is not None:
                    try:
                        auth_pil = Image.open(auth_file).convert("RGB")
                    except Exception as exc:
                        st.markdown(
                            f'<div class="error-box">&#10060; Could not open image: {exc}</div>',
                            unsafe_allow_html=True,
                        )
            else:
                auth_frame = st.camera_input(
                    "Take a photo of the note",
                    key="auth_camera",
                    label_visibility="collapsed",
                )
                if auth_frame is not None:
                    try:
                        auth_pil = Image.open(auth_frame).convert("RGB")
                    except Exception as exc:
                        st.markdown(
                            f'<div class="error-box">&#10060; Could not process camera image: {exc}</div>',
                            unsafe_allow_html=True,
                        )

            if auth_pil is not None:
                _render_image(auth_pil, "Note under screening (image is not stored)")
                if st.button(
                    "🛡️ Screen Authenticity",
                    type="primary",
                    use_container_width=True,
                    key="auth_screen_btn",
                ):
                    with st.spinner("Screening image..."):
                        try:
                            result = authenticity_screen(auth_pil)
                        except Exception as exc:
                            result = {
                                "available": False,
                                "label": "Unable to determine",
                                "confidence": 0.0,
                                "probs": {},
                                "note": f"Screening failed: {exc}. "
                                        "No authenticity assessment is being made.",
                            }

                    label = result.get("label", "Unable to determine")
                    conf  = result.get("confidence", 0.0)

                    if label == "Likely genuine":
                        st.markdown(
                            f'<div class="auth-result-genuine">'
                            f"<b>&#9989; {label}</b> (confidence {conf*100:.1f}%)<br>"
                            "<small>Experimental screening — not official "
                            "authentication.</small></div>",
                            unsafe_allow_html=True,
                        )
                    elif label == "Potentially counterfeit":
                        st.markdown(
                            f'<div class="auth-result-fake">'
                            f"<b>&#10071; {label}</b> (confidence {conf*100:.1f}%)<br>"
                            "<small>This is NOT a confirmation of counterfeiting. "
                            "Seek verification from an authorized financial "
                            "institution.</small></div>",
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f'<div class="auth-result-unsure">'
                            f"<b>&#10067; {label}</b><br>"
                            "<small>Evidence is insufficient. Try a clearer, "
                            "well-lit photo of the full note.</small></div>",
                            unsafe_allow_html=True,
                        )

                    if result.get("note"):
                        st.caption(result["note"])

    # ---- Footer ----
    st.markdown(
        """
        <div class="app-footer">
            AI-Based Ethiopian Birr Recognition System<br>
            MobileNetV2 Transfer Learning &nbsp;&middot;&nbsp;
            Built with Streamlit &amp; TensorFlow &nbsp;&middot;&nbsp;
            Classes: 5, 10, 50, 100, 200 Birr<br>
            <span style="color:#b8860b">Experimental screening only &mdash; not an
            official authentication of currency. For verification, consult an
            authorized financial institution.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()
