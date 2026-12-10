"""MedDelta - AI-assisted health & medication relief companion.

Run locally:   streamlit run app.py
Secrets:       GROQ_API_KEY in .streamlit/secrets.toml (local) or the
               Streamlit Community Cloud "Secrets" box (deployed), or as an
               environment variable.

MedDelta is an informational tool. It does not diagnose or prescribe.
"""

from __future__ import annotations

import os
from datetime import datetime

import pandas as pd
import streamlit as st

try:
    from groq import Groq
except ImportError:  # keeps the UI alive if the dependency is missing
    Groq = None

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
APP_NAME = "MedDelta"
DEFAULT_MODEL = "openai/gpt-oss-120b"
# Used only if the live model list can't be fetched.
MODEL_CHOICES = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
# Skip non-chat models when listing what the API key can access.
NON_CHAT_HINTS = ("whisper", "tts", "guard", "orpheus", "embed", "compound")

EMERGENCY_TERMS = [
    "chest pain", "can't breathe", "cannot breathe", "trouble breathing",
    "shortness of breath", "stroke", "face drooping", "slurred speech",
    "unconscious", "seizure", "severe bleeding", "anaphylaxis",
    "throat closing", "overdose", "suicidal", "kill myself", "want to die",
    "self-harm", "poisoning",
]

SYSTEM_PROMPT = """You are MedDelta, a calm, caring health and medication-relief \
companion. You give general, educational information only.

Rules:
- You are not a doctor. Never diagnose, never prescribe, never give a personal \
dose. When dosing comes up, tell the user to follow the product label or their \
prescriber/pharmacist.
- Prefer well-established, low-risk self-care options and over-the-counter \
guidance, and mention common cautions (interactions, pregnancy, kidney/liver \
disease, age, alcohol, driving).
- Always name warning signs ("red flags") that mean the user should seek \
urgent care, and recommend a clinician when symptoms are severe, worsening, \
persistent, or unusual.
- If the message suggests an emergency or self-harm, tell the user to contact \
local emergency services (or a crisis line) immediately, before anything else.
- Be concise: short paragraphs or brief bullets. Plain language. No hype.
- If you are unsure, say so."""

DISCLAIMER = (
    "MedDelta provides general information only and is not a substitute for "
    "professional medical advice, diagnosis, or treatment. In an emergency, "
    "call your local emergency number."
)

# --------------------------------------------------------------------------
# Page + styling
# --------------------------------------------------------------------------
st.set_page_config(page_title=APP_NAME, page_icon="💊", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1100px;}
      .md-hero {
        background: linear-gradient(135deg, #0f766e 0%, #0ea5a4 55%, #38bdf8 100%);
        color: #fff; padding: 1.6rem 1.8rem; border-radius: 18px;
        margin-bottom: 1.2rem; box-shadow: 0 8px 24px rgba(14,165,164,.25);
      }
      .md-hero h1 {margin: 0; font-size: 2.1rem; letter-spacing: -.5px; color:#fff;}
      .md-hero p  {margin: .25rem 0 0; opacity: .92; font-size: 1.02rem;}
      .md-card {
        border: 1px solid rgba(128,128,128,.25); border-radius: 14px;
        padding: 1rem 1.2rem; background: rgba(14,165,164,.06);
      }
      .md-warn {
        border-left: 4px solid #f59e0b; background: rgba(245,158,11,.10);
        padding: .7rem 1rem; border-radius: 8px; font-size: .9rem;
      }
      .md-emerg {
        border-left: 4px solid #dc2626; background: rgba(220,38,38,.10);
        padding: .8rem 1rem; border-radius: 8px; font-weight: 600;
      }
      div[data-testid="stMetric"] {
        background: rgba(14,165,164,.07); border-radius: 12px; padding: .7rem 1rem;
      }
    </style>
    <div class="md-hero">
      <h1>💊 MedDelta</h1>
      <p>Track how you feel, see what actually brings relief, and ask questions
      with AI-assisted guidance.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# Secrets + Groq client
# --------------------------------------------------------------------------


def get_secret(name: str, default: str | None = None) -> str | None:
    """Read from Streamlit secrets first, then environment variables."""
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:  # no secrets.toml present
        pass
    return os.environ.get(name, default)


@st.cache_resource(show_spinner=False)
def get_client(api_key: str):
    return Groq(api_key=api_key)


API_KEY = get_secret("GROQ_API_KEY")


@st.cache_data(ttl=3600, show_spinner=False)
def list_chat_models(api_key: str) -> list[str]:
    """Ask Groq which models this key can use right now."""
    try:
        ids = [m.id for m in get_client(api_key).models.list().data]
    except Exception:
        return []
    return sorted(i for i in ids if not any(h in i.lower() for h in NON_CHAT_HINTS))


live_models = list_chat_models(API_KEY) if (API_KEY and Groq) else []
preferred = get_secret("GROQ_MODEL", DEFAULT_MODEL)
pool = live_models or MODEL_CHOICES
# Put the preferred model first only if it is actually available.
models = ([preferred] if preferred in pool else []) + [m for m in pool if m != preferred]


def ask_groq(messages: list[dict], model: str, temperature: float = 0.3) -> str:
    if Groq is None:
        return "The `groq` package is not installed. Check requirements.txt."
    if not API_KEY:
        return (
            "No Groq API key found. Add `GROQ_API_KEY` to Streamlit secrets "
            "or your environment."
        )
    try:
        resp = get_client(API_KEY).chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}] + messages,
            temperature=temperature,
            max_tokens=2500,  # headroom for reasoning models
        )
        return resp.choices[0].message.content or ""
    except Exception as exc:  # network, auth, rate limit, bad model name
        return f"Sorry, the AI service returned an error: `{type(exc).__name__}: {exc}`"


def has_emergency_terms(text: str) -> bool:
    t = text.lower()
    return any(term in t for term in EMERGENCY_TERMS)


EMERGENCY_BANNER = (
    '<div class="md-emerg">⚠️ This may be an emergency. Call your local emergency '
    "number now, or go to the nearest emergency department. If you are thinking "
    "about harming yourself, contact a crisis line in your country right away.</div>"
)

# --------------------------------------------------------------------------
# Session state (data lives only for the browser session; export to keep it)
# --------------------------------------------------------------------------
LOG_COLS = [
    "time", "symptom", "before", "remedy", "after", "relief", "notes",
]
if "log" not in st.session_state:
    st.session_state.log = pd.DataFrame(columns=LOG_COLS)
if "meds" not in st.session_state:
    st.session_state.meds = []  # list of dicts: name, dose, schedule, taken
if "chat" not in st.session_state:
    st.session_state.chat = []

# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    model = st.selectbox("AI model", models, index=0)
    if API_KEY:
        st.success("Groq API key loaded", icon="🔑")
    else:
        st.error("No GROQ_API_KEY found", icon="🔒")
    st.markdown(f'<div class="md-warn">{DISCLAIMER}</div>', unsafe_allow_html=True)
    st.caption(
        "Your entries are kept only for this browser session. Use the export "
        "buttons to save them. Chat messages are sent to Groq to generate replies, "
        "so avoid entering names or other identifying details."
    )
    if st.button("Clear all data", width="stretch"):
        for k in ("log", "meds", "chat"):
            st.session_state.pop(k, None)
        st.rerun()

tab_log, tab_meds, tab_insights, tab_chat = st.tabs(
    ["📝 Relief check-in", "💊 Medications", "📈 Insights", "💬 Ask MedDelta"]
)

# --------------------------------------------------------------------------
# Tab 1: Relief check-in
# --------------------------------------------------------------------------
with tab_log:
    st.subheader("How are you feeling?")
    st.caption(
        "Rate severity before and after trying something. The difference is "
        "your relief **delta**."
    )
    with st.form("checkin", clear_on_submit=True):
        c1, c2 = st.columns(2)
        symptom = c1.text_input("Symptom", placeholder="e.g. headache, heartburn, back pain")
        remedy = c2.text_input(
            "What did you try?", placeholder="e.g. ibuprofen per label, rest, hot pack"
        )
        s1, s2 = st.columns(2)
        before = s1.slider("Severity before (0 none – 10 worst)", 0, 10, 6)
        after = s2.slider("Severity after (0 none – 10 worst)", 0, 10, 3)
        notes = st.text_area("Notes (optional)", height=80)
        submitted = st.form_submit_button("Save check-in", type="primary")

    if submitted:
        if not symptom.strip():
            st.warning("Please enter a symptom.")
        else:
            row = {
                "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "symptom": symptom.strip(),
                "before": before,
                "remedy": remedy.strip() or "—",
                "after": after,
                "relief": before - after,
                "notes": notes.strip(),
            }
            st.session_state.log = pd.concat(
                [st.session_state.log, pd.DataFrame([row])], ignore_index=True
            )
            st.success(f"Saved. Relief delta: **{before - after:+d}**")
            if has_emergency_terms(f"{symptom} {notes}") or before >= 9:
                st.markdown(EMERGENCY_BANNER, unsafe_allow_html=True)

    if not st.session_state.log.empty:
        st.markdown("#### History")
        st.dataframe(
            st.session_state.log.iloc[::-1], width="stretch", hide_index=True
        )
        st.download_button(
            "Download history (CSV)",
            st.session_state.log.to_csv(index=False).encode(),
            "meddelta_history.csv",
            "text/csv",
        )

# --------------------------------------------------------------------------
# Tab 2: Medications
# --------------------------------------------------------------------------
with tab_meds:
    st.subheader("Medication list")
    with st.form("add_med", clear_on_submit=True):
        m1, m2, m3 = st.columns([2, 2, 2])
        name = m1.text_input("Medication")
        dose = m2.text_input("Dose (as prescribed / on label)")
        sched = m3.text_input("When", placeholder="e.g. 8am & 8pm")
        add = st.form_submit_button("Add medication", type="primary")
    if add:
        if name.strip():
            st.session_state.meds.append(
                {"name": name.strip(), "dose": dose.strip(), "schedule": sched.strip(),
                 "taken": False}
            )
        else:
            st.warning("Enter a medication name.")

    if not st.session_state.meds:
        st.info("No medications added yet.")
    else:
        for i, med in enumerate(st.session_state.meds):
            a, b, c = st.columns([5, 2, 1])
            med["taken"] = a.checkbox(
                f"**{med['name']}** · {med['dose'] or 'dose n/a'} · "
                f"{med['schedule'] or 'no schedule'}",
                value=med["taken"],
                key=f"taken_{i}",
            )
            if b.button("Safety info", key=f"info_{i}"):
                with st.spinner("Asking MedDelta..."):
                    st.session_state[f"info_text_{i}"] = ask_groq(
                        [{"role": "user", "content": (
                            f"Give brief general safety info for {med['name']}: common "
                            "uses, common side effects, major interaction and "
                            "caution categories, and when to call a clinician. "
                            "No dosing advice."
                        )}],
                        model,
                    )
            if c.button("✕", key=f"del_{i}", help="Remove"):
                st.session_state.meds.pop(i)
                st.rerun()
            if f"info_text_{i}" in st.session_state:
                st.markdown(
                    f'<div class="md-card">{st.session_state[f"info_text_{i}"]}</div>',
                    unsafe_allow_html=True,
                )
        done = sum(m["taken"] for m in st.session_state.meds)
        st.progress(done / len(st.session_state.meds),
                    text=f"{done}/{len(st.session_state.meds)} taken today")

        if len(st.session_state.meds) >= 2 and st.button("Check combination (AI)"):
            names = ", ".join(m["name"] for m in st.session_state.meds)
            with st.spinner("Reviewing..."):
                st.markdown(
                    ask_groq([{"role": "user", "content": (
                        f"I take: {names}. Point out any commonly known interaction "
                        "concerns between these in plain language, and remind me "
                        "to confirm with a pharmacist."
                    )}], model)
                )

# --------------------------------------------------------------------------
# Tab 3: Insights
# --------------------------------------------------------------------------
with tab_insights:
    st.subheader("What's working?")
    log = st.session_state.log
    if log.empty:
        st.info("Save a few check-ins to see your relief trends.")
    else:
        log = log.copy()
        log["before"] = log["before"].astype(int)
        log["after"] = log["after"].astype(int)
        log["relief"] = log["relief"].astype(int)
        m1, m2, m3 = st.columns(3)
        m1.metric("Check-ins", len(log))
        m2.metric("Average relief delta", f"{log['relief'].mean():+.1f}")
        best = log.groupby("remedy")["relief"].mean().sort_values(ascending=False)
        m3.metric("Top remedy so far", best.index[0] if len(best) else "—")

        st.markdown("##### Severity over time")
        st.line_chart(log.set_index("time")[["before", "after"]])
        st.markdown("##### Average relief by remedy")
        st.bar_chart(best)

        if st.button("Summarize my patterns (AI)", type="primary"):
            with st.spinner("Analyzing..."):
                table = log[["time", "symptom", "before", "remedy", "after", "notes"]]
                st.markdown(
                    ask_groq([{"role": "user", "content": (
                        "Here is my symptom/relief log (severity 0-10):\n"
                        f"{table.to_csv(index=False)}\n"
                        "Summarize patterns in 4-6 bullets: which remedies seem to "
                        "help, any recurring symptoms or timing, and what I might "
                        "discuss with a clinician. Do not diagnose."
                    )}], model)
                )

# --------------------------------------------------------------------------
# Tab 4: Chat
# --------------------------------------------------------------------------
with tab_chat:
    st.subheader("Ask MedDelta")
    st.caption("General guidance on symptoms, OTC options, and self-care.")

    for msg in st.session_state.chat:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Describe what you're experiencing or ask a question..."):
        st.session_state.chat.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            if has_emergency_terms(prompt):
                st.markdown(EMERGENCY_BANNER, unsafe_allow_html=True)
            with st.spinner("Thinking..."):
                reply = ask_groq(st.session_state.chat[-12:], model)
            st.markdown(reply)
        st.session_state.chat.append({"role": "assistant", "content": reply})

st.divider()
st.caption(DISCLAIMER)
