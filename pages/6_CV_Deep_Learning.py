"""
Objective 6 — CV Deep Learning Classification
Classifies a CV image as Dev / Data domain and Senior / Junior seniority
using a BiLSTM model trained on OCR-extracted text.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="CV Deep Learning",
    page_icon="🧠",
    layout="wide",
)

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).parent.parent          # D:\Jobs\FINAL
DL_DIR     = ROOT / "dl"
MODEL_DIR  = ROOT / "artifacts" / "lstm"
TESSERACT  = r"C:\Program Files\Tesseract-OCR"

# Make dl/ importable
if str(DL_DIR) not in sys.path:
    sys.path.insert(0, str(DL_DIR))

os.environ["PATH"] = os.environ.get("PATH", "") + f";{TESSERACT}"

# ── Lazy imports with clear error messages ─────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    """Load BiLSTM weights + vocab + meta once, cache for the session."""
    try:
        from lstm_model import CVTextLSTM, Vocabulary
        import torch

        with open(MODEL_DIR / "lstm_meta.json", encoding="utf-8") as f:
            meta = json.load(f)

        vocab = Vocabulary.load(MODEL_DIR / "lstm_vocab.json")
        model = CVTextLSTM(
            vocab_size=meta["vocab_size"],
            embed_dim=meta["embed_dim"],
            hidden_dim=meta["hidden_dim"],
            num_layers=meta["num_layers"],
            dropout=meta["dropout"],
        )
        model.load_state_dict(
            torch.load(MODEL_DIR / "lstm_weights.pt", map_location="cpu", weights_only=True)
        )
        model.eval()
        return model, vocab, meta, None
    except Exception as exc:
        return None, None, None, str(exc)


def run_ocr(image_path: Path) -> str:
    """Extract text from an image using Tesseract OCR."""
    from ocr_labeler import extract_text_ocr
    return extract_text_ocr(image_path)


def predict_domain(text: str, model, vocab, meta) -> dict:
    """Run BiLSTM inference. Returns prediction + probabilities."""
    import torch
    ids    = vocab.encode(text, meta["max_len"])
    tensor = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        prob_data = float(model(tensor).item())
    prob_dev  = 1.0 - prob_data
    predicted = "Data" if prob_data >= 0.5 else "Dev"
    return {
        "prediction": predicted,
        "confidence": round(max(prob_data, prob_dev), 4),
        "prob_data":  round(prob_data, 4),
        "prob_dev":   round(prob_dev, 4),
    }


def predict_seniority(text: str) -> dict:
    """Keyword-based seniority detection (Senior / Junior)."""
    from ocr_labeler import detect_seniority, SENIOR_KEYWORDS, JUNIOR_KEYWORDS
    lower         = text.lower()
    senior_hits   = sum(1 for kw in SENIOR_KEYWORDS if kw in lower)
    junior_hits   = sum(1 for kw in JUNIOR_KEYWORDS if kw in lower)
    label         = detect_seniority(text) or "Unknown"
    return {
        "label":        label,
        "senior_hits":  senior_hits,
        "junior_hits":  junior_hits,
    }


# ── Colour helpers ─────────────────────────────────────────────────────────────
DOMAIN_COLOR  = {"Dev": "#636EFA", "Data": "#00CC96"}
SENIORITY_COLOR = {"Senior": "#FFA15A", "Junior": "#19D3F3", "Unknown": "#AAAAAA"}


def confidence_gauge(value: float, label: str, color: str):
    fig = go.Figure(go.Indicator(
        mode  = "gauge+number",
        value = value * 100,
        title = {"text": label, "font": {"size": 16}},
        number = {"suffix": "%", "font": {"size": 28}},
        gauge = {
            "axis":      {"range": [0, 100], "tickwidth": 1},
            "bar":       {"color": color, "thickness": 0.3},
            "bgcolor":   "white",
            "steps": [
                {"range": [0,  50], "color": "#f0f0f0"},
                {"range": [50, 75], "color": "#e8f4e8"},
                {"range": [75, 100], "color": "#d4edda"},
            ],
            "threshold": {
                "line":  {"color": color, "width": 4},
                "thickness": 0.75,
                "value": value * 100,
            },
        },
    ))
    fig.update_layout(height=220, margin=dict(t=40, b=10, l=10, r=10))
    return fig


def domain_bar(prob_dev: float, prob_data: float):
    fig = go.Figure(go.Bar(
        x     = [prob_dev * 100, prob_data * 100],
        y     = ["Dev", "Data"],
        orientation = "h",
        marker_color = [DOMAIN_COLOR["Dev"], DOMAIN_COLOR["Data"]],
        text  = [f"{prob_dev*100:.1f}%", f"{prob_data*100:.1f}%"],
        textposition = "outside",
    ))
    fig.update_layout(
        title    = "Domain Probability",
        xaxis    = dict(range=[0, 115], title="Probability (%)"),
        height   = 200,
        margin   = dict(t=40, b=10, l=10, r=40),
    )
    return fig


# ── Page UI ────────────────────────────────────────────────────────────────────
st.title("🧠 Objective 6 — CV Deep Learning Classification")
st.markdown(
    "Upload a CV image (or paste raw text). The system will:\n"
    "1. **Extract text** via OCR (Tesseract)\n"
    "2. **Classify the domain** — *Dev* or *Data* — using a BiLSTM model\n"
    "3. **Detect seniority** — *Senior* or *Junior* — via keyword analysis"
)
st.divider()

# ── Load model ─────────────────────────────────────────────────────────────────
with st.spinner("Loading BiLSTM model…"):
    model, vocab, meta, load_error = load_model()

if load_error:
    st.error(f"**Model could not be loaded:** {load_error}")
    st.info(
        "Make sure the LSTM artifacts exist in `artifacts/lstm/` "
        "and that PyTorch is installed (`pip install torch`)."
    )
    st.stop()

st.success(
    f"Model ready — vocab {meta['vocab_size']:,} tokens · "
    f"best val acc **{meta['best_val_acc']:.1%}** · {meta['epochs']} epochs"
)
st.divider()

# ── Input section ──────────────────────────────────────────────────────────────
tab_image, tab_text = st.tabs(["📷 Upload CV Image", "📝 Paste Raw Text"])

extracted_text = ""
input_source   = ""

with tab_image:
    uploaded = st.file_uploader(
        "Upload a CV image (PNG, JPG, JPEG)",
        type=["png", "jpg", "jpeg"],
        help="The image will be preprocessed (CLAHE + Otsu) before OCR.",
    )

    if uploaded:
        col_img, col_info = st.columns([1, 1], gap="large")
        with col_img:
            st.image(uploaded, caption=uploaded.name, use_container_width=True)
        with col_info:
            st.markdown(f"**File:** `{uploaded.name}`")
            st.markdown(f"**Size:** {uploaded.size / 1024:.1f} KB")
            run_ocr_btn = st.button("🔍 Extract Text (OCR)", type="primary", use_container_width=True)

        if run_ocr_btn:
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix) as tmp:
                tmp.write(uploaded.read())
                tmp_path = Path(tmp.name)
            try:
                with st.spinner("Running OCR…"):
                    extracted_text = run_ocr(tmp_path)
                input_source = f"OCR from `{uploaded.name}`"
                st.session_state["ocr_text"] = extracted_text
                st.session_state["ocr_source"] = input_source
            except Exception as e:
                st.error(f"OCR failed: {e}")
                st.info("Make sure Tesseract is installed at `C:\\Program Files\\Tesseract-OCR`.")
            finally:
                tmp_path.unlink(missing_ok=True)

    # Persist OCR result across reruns
    if "ocr_text" in st.session_state and not extracted_text:
        extracted_text = st.session_state["ocr_text"]
        input_source   = st.session_state.get("ocr_source", "")

    if extracted_text:
        with st.expander("📄 Extracted OCR Text", expanded=False):
            st.text_area("Raw text", extracted_text, height=200, disabled=True)

with tab_text:
    manual_text = st.text_area(
        "Paste CV text directly",
        placeholder="e.g. Senior Data Scientist · Python · TensorFlow · 8 years experience…",
        height=180,
    )
    if manual_text.strip():
        extracted_text = manual_text.strip()
        input_source   = "Manual text input"

st.divider()

# ── Prediction ─────────────────────────────────────────────────────────────────
predict_btn = st.button(
    "🚀 Predict", type="primary", use_container_width=True,
    disabled=(not extracted_text),
)

if not extracted_text:
    st.info("Upload a CV image and click **Extract Text**, or paste text in the **Paste Raw Text** tab, then click **Predict**.")

if predict_btn and extracted_text:
    with st.spinner("Running BiLSTM inference…"):
        domain_result   = predict_domain(extracted_text, model, vocab, meta)
        seniority_result = predict_seniority(extracted_text)

    st.subheader("Prediction Results")
    if input_source:
        st.caption(f"Source: {input_source}")

    # ── Top result banner ──────────────────────────────────────────────────────
    domain_label   = domain_result["prediction"]
    seniority_label = seniority_result["label"]
    d_color = DOMAIN_COLOR.get(domain_label, "#888")
    s_color = SENIORITY_COLOR.get(seniority_label, "#888")

    col_d, col_s = st.columns(2)
    with col_d:
        st.markdown(
            f"""
            <div style="background:{d_color}22; border-left:6px solid {d_color};
                        border-radius:8px; padding:20px; text-align:center;">
              <p style="margin:0; font-size:13px; color:#555; text-transform:uppercase; letter-spacing:1px;">Domain</p>
              <h2 style="color:{d_color}; margin:4px 0;">{domain_label}</h2>
              <p style="margin:0; color:#555;">Confidence: <strong>{domain_result['confidence']:.1%}</strong></p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_s:
        st.markdown(
            f"""
            <div style="background:{s_color}22; border-left:6px solid {s_color};
                        border-radius:8px; padding:20px; text-align:center;">
              <p style="margin:0; font-size:13px; color:#555; text-transform:uppercase; letter-spacing:1px;">Seniority</p>
              <h2 style="color:{s_color}; margin:4px 0;">{seniority_label}</h2>
              <p style="margin:0; color:#555;">
                Senior keywords: <strong>{seniority_result['senior_hits']}</strong> &nbsp;·&nbsp;
                Junior keywords: <strong>{seniority_result['junior_hits']}</strong>
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()

    # ── Charts ─────────────────────────────────────────────────────────────────
    col_gauge, col_bar = st.columns([1, 1], gap="large")

    with col_gauge:
        st.plotly_chart(
            confidence_gauge(
                domain_result["confidence"],
                f"BiLSTM Confidence ({domain_label})",
                d_color,
            ),
            use_container_width=True,
        )

    with col_bar:
        st.plotly_chart(
            domain_bar(domain_result["prob_dev"], domain_result["prob_data"]),
            use_container_width=True,
        )

    # ── Seniority keyword detail ───────────────────────────────────────────────
    st.subheader("Seniority Keyword Analysis")
    from ocr_labeler import SENIOR_KEYWORDS, JUNIOR_KEYWORDS
    lower_text    = extracted_text.lower()
    matched_sr    = [kw for kw in SENIOR_KEYWORDS if kw in lower_text]
    matched_jr    = [kw for kw in JUNIOR_KEYWORDS if kw in lower_text]

    kw_col1, kw_col2 = st.columns(2)
    with kw_col1:
        st.metric("Senior Keywords Found", len(matched_sr))
        if matched_sr:
            st.markdown(" ".join(f"`{kw}`" for kw in matched_sr))
        else:
            st.caption("None found")
    with kw_col2:
        st.metric("Junior Keywords Found", len(matched_jr))
        if matched_jr:
            st.markdown(" ".join(f"`{kw}`" for kw in matched_jr))
        else:
            st.caption("None found")

    st.divider()

    # ── OCR text preview ──────────────────────────────────────────────────────
    with st.expander("📄 Text used for prediction"):
        st.text_area("", extracted_text[:3000], height=180, disabled=True,
                     help="First 3000 characters shown.")

# ── Model info ─────────────────────────────────────────────────────────────────
st.divider()
with st.expander("🔬 Model Information"):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Architecture", "BiLSTM")
    c2.metric("Val Accuracy", f"{meta['best_val_acc']:.1%}")
    c3.metric("Vocab Size", f"{meta['vocab_size']:,}")
    c4.metric("Max Seq Length", meta["max_len"])

    st.markdown(f"""
**Pipeline:**
```
CV Image → Tesseract OCR → clean_text() → BiLSTM → Dev / Data
                                        → keyword matching → Senior / Junior
```

| Layer | Detail |
|-------|--------|
| Embedding | {meta['vocab_size']:,} tokens → {meta['embed_dim']} dims |
| BiLSTM | {meta['embed_dim']} → {meta['hidden_dim']*2} (×{meta['num_layers']} layers, bidirectional) |
| Dropout | {meta['dropout']} |
| Linear | {meta['hidden_dim']*2} → 1 |
| Sigmoid | probability ∈ [0, 1] → threshold 0.5 |

**Task:** Binary classification — `Dev` (0) vs `Data` (1)  
**Loss:** BCEWithLogitsLoss with class-weight balancing  
**Seniority:** Keyword-based detection (no model required)
""")
