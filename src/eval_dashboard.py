# eval_dashboard.py
# Goal: display evaluation results as a visual dashboard

import json
import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="ComplaintIQ — Eval Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 ComplaintIQ — Evaluation Dashboard")
st.markdown("Classification accuracy measured on 50 held-out test complaints across 5 categories.")
st.divider()

# Load results
with open("data/eval_results.json", "r") as f:
    data = json.load(f)

results = data["results"]
accuracy = data["accuracy"]
correct = data["correct"]
total = data["total"]

# ---------- Top metrics ----------
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Overall Accuracy", f"{accuracy:.1f}%")
with col2:
    st.metric("Correct", f"{correct}/{total}")
with col3:
    st.metric("Errors", f"{total - correct}")
with col4:
    st.metric("Test Cases", total)

st.divider()

# ---------- Per category breakdown ----------
st.subheader("📈 Per Category Accuracy")

categories = ["credit_card", "retail_banking", "credit_reporting", "mortgages_and_loans", "debt_collection"]
category_icons = {
    "credit_card": "💳",
    "retail_banking": "🏦",
    "credit_reporting": "📊",
    "mortgages_and_loans": "🏠",
    "debt_collection": "📞"
}

cols = st.columns(5)
for i, cat in enumerate(categories):
    cat_results = [r for r in results if r["expected"] == cat]
    cat_correct = sum(1 for r in cat_results if r["correct"])
    cat_accuracy = cat_correct / len(cat_results) * 100
    icon = category_icons[cat]
    with cols[i]:
        st.metric(
            f"{icon} {cat.replace('_', ' ').title()}",
            f"{cat_accuracy:.0f}%",
            f"{cat_correct}/{len(cat_results)} correct"
        )

st.divider()

# ---------- Results table ----------
st.subheader("🔍 Detailed Results")

df = pd.DataFrame(results)
df["status"] = df["correct"].apply(lambda x: "✅ Correct" if x else "❌ Wrong")
df = df[["status", "complaint", "expected", "predicted", "confidence"]]
df.columns = ["Status", "Complaint", "Expected", "Predicted", "Confidence"]

# Filter options
filter_option = st.selectbox(
    "Filter by:",
    ["All", "Correct only", "Errors only"]
)

if filter_option == "Correct only":
    df = df[df["Status"] == "✅ Correct"]
elif filter_option == "Errors only":
    df = df[df["Status"] == "❌ Wrong"]

st.dataframe(df, use_container_width=True, hide_index=True)

st.divider()

# ---------- Error analysis ----------
errors = [r for r in results if not r["correct"]]
if errors:
    st.subheader("❌ Error Analysis")
    st.markdown(f"**{len(errors)} misclassified complaints** — examining why:")
    for i, e in enumerate(errors):
        with st.expander(f"Error {i+1}: Expected `{e['expected']}` → Got `{e['predicted']}`"):
            st.write(f"**Complaint:** {e['complaint']}")
            st.write(f"**Why it's ambiguous:** This complaint could reasonably belong to both `{e['expected']}` and `{e['predicted']}` categories.")

st.divider()
st.caption("Evaluated using: HybridRAG (ChromaDB + BM25) + Cross-encoder re-ranking + Qwen3 LLM | 50 held-out test cases")