import re

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI Resume Analyzer", page_icon="🚀", layout="wide")

# Other spellings that should count as the same skill
ALIASES = {
    "machine learning": ["ml"], "deep learning": ["dl"], "scikit-learn": ["sklearn", "scikit learn"],
    "power bi": ["powerbi"], "node.js": ["node", "nodejs"], "react": ["reactjs", "react.js"],
    "javascript": ["js"], "nlp": ["natural language processing"], "rest api": ["rest apis", "restful"],
    "cnn": ["convolutional neural network", "convolutional neural networks"],
    "neural networks": ["neural network"], "aws": ["amazon web services"], "ci/cd": ["cicd"],
    "gd&t": ["gdt"], "fea": ["finite element analysis"], "cfd": ["computational fluid dynamics"],
    "llm": ["large language models", "llms"], "data visualization": ["data visualisation"],
}
SAMPLE = ("Mechanical engineering student. Skills: Python, machine learning, pandas, NumPy, scikit-learn, "
          "deep learning, TensorFlow, Streamlit, Git, SolidWorks, AutoCAD, manufacturing.")

st.markdown("""
<style>
[data-testid="stAppViewContainer"] {background:
  radial-gradient(circle at 10% 0%, rgba(124,58,237,.34), transparent 38%),
  radial-gradient(circle at 92% 12%, rgba(244,114,182,.26), transparent 34%),
  radial-gradient(circle at 60% 100%, rgba(251,146,60,.14), transparent 40%),
  #0A0818;}
[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 1150px; padding-top: 3rem;}
.hero {text-align: center; padding: 1rem 0 2rem;}
.pill {display: inline-block; padding: .3rem .9rem; border-radius: 99px; font-size: .78rem; color: #FBCFE8;
       border: 1px solid rgba(244,114,182,.45); background: rgba(244,114,182,.10);}
.hero h1 {font-size: clamp(2.1rem, 5.5vw, 3.8rem); line-height: 1.1; margin: .9rem 0 .7rem; color: #fff;}
.hero h1 span {background: linear-gradient(90deg, #A78BFA, #F472B6, #FB923C);
               -webkit-background-clip: text; -webkit-text-fill-color: transparent;}
.hero p {color: #B5AED6; max-width: 620px; margin: 0 auto; font-size: 1.05rem;}
.grid {display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: .9rem; margin: .8rem 0 1.4rem;}
.card {background: rgba(23,19,46,.78); border: 1px solid rgba(167,139,250,.22); border-radius: 18px;
       padding: 1.2rem; transition: transform .2s, border-color .2s;}
.card:hover {transform: translateY(-4px); border-color: #F472B6;}
.card small {color: #B5AED6; letter-spacing: .08em; font-size: .7rem;}
.card b {display: block; font-size: 1.15rem; color: #fff; margin: .2rem 0;}
.card strong {display: block; font-size: 2.5rem; color: #F9A8D4; line-height: 1.2;}
.card span {color: #B5AED6; font-size: .85rem;}
.track {height: 8px; border-radius: 8px; background: rgba(167,139,250,.18); margin: .5rem 0;}
.fill {height: 8px; border-radius: 8px; background: linear-gradient(90deg, #A78BFA, #F472B6, #FB923C);}
.chip {display: inline-block; padding: .28rem .75rem; margin: 0 .35rem .45rem 0; border-radius: 99px; font-size: .83rem;}
.have {color: #A7F3D0; background: rgba(52,211,153,.13); border: 1px solid rgba(52,211,153,.4);}
.need {color: #FED7AA; background: rgba(251,146,60,.12); border: 1px solid rgba(251,146,60,.4);}
.footer {text-align: center; color: #8E87B3; font-size: .85rem; padding-top: 2.5rem;}
.footer a {color: #F9A8D4;}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_jobs():
    jobs = pd.read_csv("jobs.csv")
    jobs["skills"] = jobs["skills"].str.split(";")
    return jobs


jobs = load_jobs()
VOCAB = sorted({skill for skills in jobs["skills"] for skill in skills} | {"streamlit"})


def find_skills(text):
    text = " ".join(text.lower().split())
    return [skill for skill in VOCAB
            if any(re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9+#])", text)
                   for term in [skill, *ALIASES.get(skill, [])])]


def rank(found):
    """TF-IDF + cosine similarity between the resume's skills and each role's skills."""
    vectorizer = TfidfVectorizer(analyzer=lambda skills: skills)
    matrix = vectorizer.fit_transform(jobs["skills"])
    scores = cosine_similarity(vectorizer.transform([found]), matrix)[0]
    return jobs.assign(score=scores * 100).sort_values("score", ascending=False)


def chips(skills, kind):
    html = "".join(f'<span class="chip {kind}">{s}</span>' for s in skills)
    st.markdown(html or "<span style='color:#B5AED6'>None</span>", unsafe_allow_html=True)


def read_pdf(file):
    return " ".join(page.extract_text() or "" for page in PdfReader(file).pages)


st.markdown("""
<div class="hero">
  <div class="pill">✦ NLP · TF-IDF · Cosine similarity</div>
  <h1>Find the role your<br><span>resume is built for</span></h1>
  <p>Upload your resume to see your best-matching roles, the skills you already have and what to learn next.</p>
</div>
""", unsafe_allow_html=True)


def use_sample():
    st.session_state.typed = SAMPLE


tab_pdf, tab_text = st.tabs(["📄 Upload PDF resume", "⌨️ Type your skills"])
with tab_pdf:
    file = st.file_uploader("Resume (PDF)", type="pdf")
    st.caption("The app reads your file to analyze it and does not save it to a database.")
with tab_text:
    typed = st.text_area("Your skills or resume text", key="typed", height=130,
                         placeholder="e.g. python, machine learning, data analysis")
    st.button("✨ Try a sample profile", on_click=use_sample)

text = typed
if file:
    try:
        pdf_text = read_pdf(file)
    except Exception:  # pypdf raises several error types for damaged files
        st.error("This PDF could not be read. Try another file or type your skills.")
    else:
        if pdf_text.strip():
            text = f"{pdf_text} {typed}"
        else:
            st.warning("No text found. This looks like a scanned PDF, so type your skills instead.")

found = find_skills(text)

if not text.strip():
    st.markdown('<div class="grid">'
                '<div class="card"><small>STEP 1</small><b>Share your resume</b><span>Upload a PDF or type your skills.</span></div>'
                '<div class="card"><small>STEP 2</small><b>Get matched</b><span>Your skills are compared with '
                f'{len(jobs)} roles.</span></div>'
                '<div class="card"><small>STEP 3</small><b>Close the gap</b><span>See exactly which skills to learn next.</span></div>'
                '</div>', unsafe_allow_html=True)
elif not found:
    st.info("No recognised skills yet. Add specific tools such as Python, SQL, SolidWorks or React.")
else:
    ranked = rank(found)
    ranked = ranked[ranked["score"] > 0]

    st.subheader(f"✅ {len(found)} skills detected")
    chips(found, "have")

    st.subheader("🏆 Your top matches")
    if ranked.empty:
        st.info("None of these skills belong to the listed roles yet.")
    else:
        html = ""
        for medal, row in zip(["🥇 BEST MATCH", "🥈 SECOND", "🥉 THIRD"], ranked.head(3).itertuples()):
            have = len(set(row.skills) & set(found))
            html += (f'<div class="card"><small>{medal}</small><b>{row.role}</b><strong>{row.score:.0f}%</strong>'
                     f'<div class="track"><div class="fill" style="width:{row.score:.0f}%"></div></div>'
                     f'<span>{have} of {len(row.skills)} key skills</span></div>')
        st.markdown(f'<div class="grid">{html}</div>', unsafe_allow_html=True)

        left, right = st.columns([1, 1], gap="large")
        with left:
            st.subheader("🔍 Skill gap explorer")
            role = st.selectbox("Choose a target role", jobs["role"], index=int(ranked.index[0]))
            needed = jobs.loc[jobs["role"] == role, "skills"].iloc[0]
            have = [s for s in needed if s in found]
            missing = [s for s in needed if s not in found]
            st.write("**You have**")
            chips(have, "have")
            st.write("**Learn next**")
            chips(missing, "need")
        with right:
            st.subheader("📊 Role comparison")
            top = ranked.head(7).iloc[::-1]
            fig = go.Figure(go.Bar(x=top["score"], y=top["role"], orientation="h",
                                   marker=dict(color=top["score"], colorscale=["#7C3AED", "#F472B6", "#FB923C"]),
                                   text=[f"{v:.0f}%" for v in top["score"]], textposition="outside", cliponaxis=False))
            fig.update_layout(height=360, margin=dict(l=10, r=40, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#EEEAFB"))
            fig.update_xaxes(visible=False, range=[0, 105])
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

        report = ranked.assign(
            matched=ranked["skills"].map(lambda s: ", ".join(x for x in s if x in found)),
            missing=ranked["skills"].map(lambda s: ", ".join(x for x in s if x not in found)),
            score=ranked["score"].round(1))[["role", "score", "matched", "missing"]]
        st.download_button("⬇️ Download my report (CSV)", report.to_csv(index=False), "resume_report.csv", "text/csv")
        st.caption("Scores measure skill-keyword overlap. They are not an ATS score or a hiring prediction.")

st.markdown('<div class="footer">Built by <b>Ojas Savkar</b> · '
            '<a href="https://github.com/Ojas4git/resume-analyzer">Source on GitHub</a></div>', unsafe_allow_html=True)
