
import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
from datetime import datetime
import os

st.set_page_config(page_title="TruthLens AI", page_icon="📰", layout="wide")

# Load CSS
if os.path.exists("style.css"):
    with open("style.css","r",encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

model = joblib.load("model/model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

os.makedirs("history", exist_ok=True)
history_file="history/history.csv"

if not os.path.exists(history_file):
    pd.DataFrame(columns=["Date","Prediction","Confidence","News"]).to_csv(history_file,index=False)

with st.sidebar:
    st.title("📰 TruthLens AI")
    st.success("🟢 System Ready")
    st.markdown("---")
    st.markdown("""
### 📖 How to Use

1. Paste a news article.
2. Click **Analyze News**
3. View the prediction and confidence.
""")

st.title("📰 TruthLens AI")
st.markdown(
"<h4 style='text-align:center;color:#64748B;'>Detect Fake & Real News Instantly</h4>",
unsafe_allow_html=True
)

news = st.text_area(
    "📝 Paste News Article",
    placeholder="Paste your news article here...",
    height=180
)

if st.button("🔍 Analyze News", use_container_width=True):

    if not news.strip():
        st.warning("Please paste a news article.")
        st.stop()

    vec = vectorizer.transform([news])
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0]

    fake = prob[0] * 100
    real = prob[1] * 100

    confidence = fake if pred == 0 else real
    label = "Fake" if pred == 0 else "Real"

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("## 🔍 Prediction Result")

        if pred == 0:
            st.error("🚨 Fake News")
        else:
            st.success("✅ Real News")

        st.metric("🎯 Confidence", f"{confidence:.2f}%")

    with col2:
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=confidence,
            title={"text":"Prediction Confidence"},
            gauge={
                "axis":{"range":[0,100]},
                "bar":{"color":"#2563EB"},
                "steps":[
                    {"range":[0,50],"color":"#FCA5A5"},
                    {"range":[50,80],"color":"#FCD34D"},
                    {"range":[80,100],"color":"#86EFAC"}
                ]
            }
        ))
        st.plotly_chart(fig, use_container_width=True)

    pd.DataFrame([{
        "Date": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
        "Prediction": label,
        "Confidence": f"{confidence:.2f}%",
        "News": news
    }]).to_csv(history_file, mode="a", header=False, index=False)

st.markdown("---")
st.markdown("## 📜 Recent Predictions")

hist = pd.read_csv(history_file)

if hist.empty:
    st.info("No predictions yet.")
else:
    st.dataframe(hist.iloc[::-1], use_container_width=True, hide_index=True)

st.markdown("---")
st.markdown("""
<div style='text-align:center;color:gray'>
<h4>TruthLens AI</h4>
<p>Machine Learning Based Fake News Detection System</p>
</div>
""", unsafe_allow_html=True)

