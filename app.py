"""Streamlit application — Email HAM/SPAM classifier.

Run locally with:
    streamlit run app.py

The app never invents predictions: if the trained model file is missing it
shows setup instructions instead of returning fabricated results.
"""

from __future__ import annotations

import html
from datetime import datetime

import streamlit as st

from src.prediction import (
    ModelNotFoundError,
    MessageValidationError,
    model_available,
    predict_message,
)

# --------------------------------------------------------------------------- #
# Page setup
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="HAM / SPAM — Email Classifier",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# --------------------------------------------------------------------------- #
# Swiss editorial styling
# --------------------------------------------------------------------------- #
st.markdown(
    """
    <style>
    /* ---------- palette ---------- */
    :root {
        --ivory: #F6F3EE;
        --ink: #141414;
        --accent: #D64500;
        --rule: rgba(20,20,20,.22);
    }
    .stApp, [data-testid="stAppViewContainer"] {
        background-color: var(--ivory);
    }
    .stApp {
        font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
    }

    /* ---------- headline block ---------- */
    .hero-label {
        font-family: ui-monospace, "SF Mono", "IBM Plex Mono", Menlo, monospace;
        font-size: .72rem;
        letter-spacing: .14em;
        text-transform: uppercase;
        color: var(--accent);
        margin-bottom: .6rem;
    }
    .hero-title {
        font-family: Georgia, "Times New Roman", serif;
        font-size: 3.2rem;
        line-height: 1.02;
        letter-spacing: -0.02em;
        color: var(--ink);
        margin: 0 0 .4rem 0;
        font-weight: 400;
    }
    .hero-title em { font-style: italic; }
    .hero-sub {
        font-size: .95rem;
        color: rgba(20,20,20,.72);
        max-width: 34rem;
        margin-top: .4rem;
        line-height: 1.55;
    }
    hr.rule {
        border: none;
        border-top: 1px solid var(--rule);
        margin: 1.4rem 0;
    }
    .section-label {
        font-family: ui-monospace, "SF Mono", "IBM Plex Mono", Menlo, monospace;
        font-size: .68rem;
        letter-spacing: .16em;
        text-transform: uppercase;
        color: var(--accent);
        margin: 1.6rem 0 .3rem 0;
    }

    /* ---------- widgets ---------- */
    [data-testid="stTextArea"] textarea {
        background: #FCFBF8;
        border: 1px solid var(--ink);
        border-radius: 0;
        color: var(--ink);
        font-size: 1.02rem;
        line-height: 1.5;
        min-height: 190px;
    }
    [data-testid="stTextArea"] textarea:focus {
        border-color: var(--accent);
        box-shadow: 0 0 0 1px var(--accent);
    }
    [data-testid="stButton"] button {
        border-radius: 0;
        border: 1px solid var(--ink);
        background: var(--ink);
        color: var(--ivory);
        font-family: ui-monospace, "SF Mono", Menlo, monospace;
        font-size: .8rem;
        letter-spacing: .14em;
        text-transform: uppercase;
        transition: background .12s ease, color .12s ease;
    }
    [data-testid="stButton"] button:hover {
        background: var(--accent);
        border-color: var(--accent);
        color: #fff;
    }
    [data-testid="stButton"] button[kind="secondary"],
    .stButton button[kind="secondary"] {
        background: transparent;
        color: var(--ink);
    }
    .stButton button[kind="secondary"]:hover {
        background: var(--ink);
        color: var(--ivory);
        border-color: var(--ink);
    }

    /* ---------- result card ---------- */
    .result-card {
        border: 1px solid var(--ink);
        background: #FCFBF8;
        padding: 1.4rem 1.5rem 1.3rem 1.5rem;
        margin-top: .4rem;
    }
    .result-card.spam { border-left: 6px solid var(--accent); }
    .result-card.ham  { border-left: 6px solid var(--ink); }
    .result-label {
        font-family: ui-monospace, "SF Mono", Menlo, monospace;
        font-size: .68rem;
        letter-spacing: .16em;
        text-transform: uppercase;
        color: var(--accent);
        margin-bottom: .45rem;
    }
    .result-verdict {
        font-family: Georgia, "Times New Roman", serif;
        font-size: 3rem;
        line-height: 1;
        letter-spacing: -0.02em;
        color: var(--ink);
        font-weight: 400;
    }
    .result-verdict em { font-style: italic; }
    .result-conf {
        font-family: ui-monospace, "SF Mono", Menlo, monospace;
        font-size: .8rem;
        color: var(--ink);
        margin-top: .55rem;
        letter-spacing: .04em;
    }
    .conf-track {
        height: 6px;
        background: rgba(20,20,20,.12);
        margin-top: .45rem;
        position: relative;
    }
    .conf-fill {
        height: 6px;
        background: var(--ink);
    }
    .conf-fill.spam { background: var(--accent); }
    .prob-row {
        display: flex;
        justify-content: space-between;
        font-family: ui-monospace, "SF Mono", Menlo, monospace;
        font-size: .72rem;
        color: rgba(20,20,20,.75);
        margin-top: .5rem;
        letter-spacing: .06em;
    }
    .explain {
        margin-top: .95rem;
        padding-top: .85rem;
        border-top: 1px solid var(--rule);
        font-size: .93rem;
        line-height: 1.6;
        color: rgba(20,20,20,.82);
    }

    /* ---------- history ---------- */
    .hist-item {
        border-top: 1px solid var(--rule);
        padding: .65rem 0 .55rem 0;
        display: flex;
        gap: .9rem;
        align-items: baseline;
    }
    .hist-idx {
        font-family: ui-monospace, "SF Mono", Menlo, monospace;
        font-size: .68rem;
        color: var(--accent);
        letter-spacing: .1em;
        min-width: 2.2rem;
    }
    .hist-body { flex: 1; }
    .hist-msg {
        font-size: .88rem;
        color: var(--ink);
        line-height: 1.45;
        word-break: break-word;
    }
    .hist-meta {
        font-family: ui-monospace, "SF Mono", Menlo, monospace;
        font-size: .66rem;
        letter-spacing: .1em;
        text-transform: uppercase;
        color: rgba(20,20,20,.6);
        margin-top: .2rem;
    }
    .hist-meta b { color: var(--ink); font-weight: 600; }
    .hist-meta b.sp { color: var(--accent); }

    /* ---------- misc ---------- */
    .foot-note {
        font-family: ui-monospace, "SF Mono", Menlo, monospace;
        font-size: .68rem;
        letter-spacing: .08em;
        color: rgba(20,20,20,.55);
        line-height: 1.7;
        margin-top: 1.2rem;
    }
    .foot-note a { color: var(--accent); text-decoration: none; }
    [data-testid="stAlert"] { border-radius: 0; }
    @media (max-width: 640px) {
        .hero-title { font-size: 2.3rem; }
        .result-verdict { font-size: 2.3rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #
if "history" not in st.session_state:
    st.session_state.history = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "last_error" not in st.session_state:
    st.session_state.last_error = None
if "msg_input" not in st.session_state:
    st.session_state.msg_input = ""

MODEL_READY = model_available()


def _use_example(text: str) -> None:
    """Fill the input box with a canned example (runs before rerender)."""
    st.session_state.msg_input = text
    st.session_state.last_result = None
    st.session_state.last_error = None


def _clear_all() -> None:
    st.session_state.msg_input = ""
    st.session_state.last_result = None
    st.session_state.last_error = None
    st.session_state.history = []


def _classify() -> None:
    """Validate input, run the model, store the result for rendering."""
    text = st.session_state.msg_input
    st.session_state.last_result = None
    st.session_state.last_error = None
    try:
        if not isinstance(text, str) or not text.strip():
            raise MessageValidationError(
                "Please enter a message before classifying."
            )
        with st.spinner("Analysing message…"):
            result = predict_message(text)
    except MessageValidationError as exc:
        st.session_state.last_error = str(exc)
        return
    except ModelNotFoundError:
        st.session_state.last_error = "MODEL_MISSING"
        return
    except Exception:  # unexpected failure — never fabricate a result
        st.session_state.last_error = (
            "Something went wrong while classifying. Please try again."
        )
        return

    st.session_state.last_result = {"message": text.strip(), **result}
    st.session_state.history.append(
        {
            "message": text.strip(),
            "label": result["label"],
            "confidence": result["confidence"],
            "time": datetime.now().strftime("%H:%M:%S"),
        }
    )


def _pct(value: float) -> str:
    """Format a 0–100 percentage without ever claiming a round 100.00 %.

    Naive-Bayes probabilities can reach 0.99999…; printing that as
    ``100.00 %`` would overstate certainty, so boundary values are shown
    as honest inequalities instead.
    """
    if value >= 99.995:
        return "&gt;99.99%"
    if value < 0.005:
        return "&lt;0.01%"
    return f"{value:.2f}%"


def _verdict_html(result: dict) -> str:
    """Render the classified message as an editorial result card."""
    label = result["label"]
    verdict_em = "<em>Spam</em>" if label == "spam" else "<em>Ham</em>"
    cls = "spam" if label == "spam" else "ham"
    conf = result["confidence"] * 100
    p_ham = result["probabilities"]["ham"] * 100
    p_spam = result["probabilities"]["spam"] * 100
    preview = html.escape(result["message"][:140])
    if len(result["message"]) > 140:
        preview += "…"

    if label == "spam":
        explanation = (
            "The model found statistical patterns commonly associated with "
            "unsolicited messages — for example prize/urgency wording, "
            "bulk-promotion phrasing or links. It is a probabilistic "
            "judgement, not a guarantee that the message is fraudulent."
        )
    else:
        explanation = (
            "The message reads like an ordinary, expected conversation: its "
            "wording does not match the patterns the model learned from "
            "known spam. No classifier is perfect — stay alert for "
            "suspicious links or requests."
        )

    return f"""
    <div class="result-card {cls}">
        <div class="result-label">Verdict — classification result</div>
        <div class="result-verdict">{verdict_em}</div>
        <div class="result-conf">CONFIDENCE {_pct(conf)}</div>
        <div class="conf-track">
            <div class="conf-fill {cls}" style="width:{conf:.2f}%"></div>
        </div>
        <div class="prob-row">
            <span>P(HAM) {_pct(p_ham)}</span>
            <span>P(SPAM) {_pct(p_spam)}</span>
        </div>
        <div class="explain">
            <strong>Message:</strong> “{preview}”<br><br>
            {explanation}
        </div>
    </div>
    """


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.markdown(
    '<div class="hero-label">01 / Text classification &nbsp;·&nbsp; '
    'ham vs spam</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<h1 class="hero-label" style="display:none"></h1>'
    '<div class="hero-title">Is it <em>ham</em><br>or <em>spam</em>?</div>'
    '<div class="hero-sub">Paste an email or SMS message below. The '
    'classifier will read it and give you a verdict with a confidence '
    'score — entirely in your browser session, nothing is stored.</div>',
    unsafe_allow_html=True,
)
st.markdown('<hr class="rule">', unsafe_allow_html=True)

if not MODEL_READY:
    st.error(
        "Trained model not found — predictions are disabled until you "
        "train one."
    )
    st.code(
        "pip install -r requirements.txt\npython train.py",
        language="bash",
    )
    st.info("Then reload this page. No predictions are shown without a real model.")

# --------------------------------------------------------------------------- #
# Input
# --------------------------------------------------------------------------- #
st.markdown(
    '<div class="section-label">02 / Message input</div>',
    unsafe_allow_html=True,
)
st.text_area(
    "Message text",
    key="msg_input",
    height=200,
    placeholder="Paste your e-mail or SMS text here…",
    label_visibility="collapsed",
)

col_action, col_reset = st.columns([3, 1], gap="small")
with col_action:
    classify_clicked = st.button(
        "Classify message",
        type="primary",
        disabled=not MODEL_READY,
        use_container_width=True,
    )
with col_reset:
    st.button(
        "Clear",
        on_click=_clear_all,
        disabled=not (st.session_state.msg_input or st.session_state.history),
        use_container_width=True,
    )

if classify_clicked:
    _classify()

# --------------------------------------------------------------------------- #
# Examples
# --------------------------------------------------------------------------- #
st.markdown(
    '<div class="section-label">03 / Try an example</div>',
    unsafe_allow_html=True,
)
EXAMPLES = [
    ("HAM", "Hey, are we still meeting for lunch at 1pm?"),
    ("SPAM", "FREE entry! You have won a £1000 cash prize. "
             "Click http://win-now.biz to claim within 24 hours!"),
    ("HAM", "Team standup moved to 10:30 — please update your calendars."),
    ("SPAM", "Dear customer, your parcel could not be delivered. "
             "Pay a £1.99 fee at http://parcels-redelivery.co.uk "
             "to reschedule now."),
]
cols = st.columns(2, gap="small")
for i, (kind, text) in enumerate(EXAMPLES):
    with cols[i % 2]:
        st.button(
            f"{kind} · example {i + 1}",
            key=f"ex_{i}",
            on_click=_use_example,
            args=(text,),
            disabled=not MODEL_READY,
            use_container_width=True,
        )

st.markdown('<hr class="rule">', unsafe_allow_html=True)

# --------------------------------------------------------------------------- #
# Result
# --------------------------------------------------------------------------- #
st.markdown(
    '<div class="section-label">04 / Result</div>',
    unsafe_allow_html=True,
)

if st.session_state.last_error == "MODEL_MISSING":
    st.error(
        "The trained model file is missing. Run `python train.py` to "
        "create it, then reload this page."
    )
elif st.session_state.last_error:
    st.warning(st.session_state.last_error)
elif st.session_state.last_result:
    st.markdown(
        _verdict_html(st.session_state.last_result),
        unsafe_allow_html=True,
    )
else:
    st.caption(
        "No classification yet — paste a message or pick an example, "
        "then press “Classify message”."
    )

# --------------------------------------------------------------------------- #
# History (current session only)
# --------------------------------------------------------------------------- #
if st.session_state.history:
    st.markdown('<hr class="rule">', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-label">05 / Session history</div>',
        unsafe_allow_html=True,
    )
    for i, item in enumerate(reversed(st.session_state.history), start=1):
        idx = len(st.session_state.history) - i + 1
        label = item["label"].upper()
        sp_class = "sp" if item["label"] == "spam" else ""
        preview = html.escape(item["message"][:110])
        if len(item["message"]) > 110:
            preview += "…"
        st.markdown(
            f"""
            <div class="hist-item">
                <div class="hist-idx">{idx:02d}</div>
                <div class="hist-body">
                    <div class="hist-msg">{preview}</div>
                    <div class="hist-meta">
                        <b class="{sp_class}">{label}</b>
                        &nbsp;·&nbsp; confidence {_pct(item['confidence'] * 100)}
                        &nbsp;·&nbsp; {item['time']}
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# --------------------------------------------------------------------------- #
# Footer
# --------------------------------------------------------------------------- #
st.markdown('<hr class="rule">', unsafe_allow_html=True)
st.markdown(
    """
    <div class="foot-note">
    DEMONSTRATION PROJECT — this classifier is a statistical model trained on
    a public SMS-spam dataset. It cannot guarantee detection of phishing,
    fraud or other malicious messages; do not rely on it as your only line of
    defence.<br>
    <a href="https://github.com/aKmsdfhjb/Email-ham-spam-classifier"
       target="_blank">GitHub repository</a>
    &nbsp;·&nbsp; model: Multinomial Naive Bayes + TF-IDF
    &nbsp;·&nbsp; session history clears when you reload.
    </div>
    """,
    unsafe_allow_html=True,
)
