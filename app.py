import streamlit as st
import pandas as pd
import random
import json
import numpy as np
import io
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import plotly.express as px

# Ensure necessary backend modules are available
# You would need to have these files in your project directory
from analytics import (
    binomial_test,
    kl_divergence,
    js_divergence,
    earth_movers_distance,
    train_meta_classifier,
)
from personas import bias_personas
from counterfactuals import generate_counterfactuals
from ai_mock import ai_mock_score
from db import save_run_result
import data_generator
import report
import mitigation

# -----------------------------
# Load resumes (cached)
# -----------------------------
@st.cache_data
def load_resumes():
    try:
        df = pd.read_csv("assets/sample_resumes.csv")
    except FileNotFoundError:
        # Fallback to generate synthetic data if file not found
        df = data_generator.generate_synthetic(50, "assets/sample_resumes.csv")
    return df

resumes_df = load_resumes()

# -----------------------------
# Streamlit App Configuration
# -----------------------------
st.set_page_config(page_title="AI Hiring Fairness Assessment", layout="wide")

# Custom CSS for a professional, SaaS-like UI
st.markdown("""
<style>
.main {
    background-color: #f0f2f6;
    color: #333333;
}
.stApp {
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
}
h1, h2, h3, h4, h5, h6 {
    color: #1a237e;
}
.stButton>button {
    background-color: #1a237e;
    color: white;
    font-weight: bold;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    transition: all 0.3s ease;
}
.stButton>button:hover {
    background-color: #283593;
    box-shadow: 0 6px 8px rgba(0, 0, 0, 0.15);
}
.stRadio > div > label > div:first-child {
    font-weight: bold;
}
.stRadio > div > label > div:nth-child(2) {
    background-color: #e3f2fd;
    padding: 10px;
    border-radius: 8px;
    border: 1px solid #bbdefb;
    margin-bottom: 5px;
}
.block-container.gap-2 > .row-widget {
    margin-bottom: 20px;
}
.report-container {
    background-color: white;
    padding: 30px;
    border-radius: 12px;
    box-shadow: 0 2px 10px rgba(0,0,0,0.05);
}
.stAlert {
    border-left: 5px solid #ff9800 !important;
}
/* Enhanced metric styling */
div[data-testid="stMetric"] {
    background-color: #e8f5e9; /* Light green background */
    border: 1px solid #c8e6c9; /* Light green border */
    border-radius: 8px;
    padding: 15px;
    box-shadow: 0 2px 5px rgba(0,0,0,0.05);
}
div[data-testid="stMetricValue"] {
    font-size: 2.5rem; /* Larger font size */
    font-weight: bold;
    color: #388e3c; /* Dark green color */
}
div[data-testid="stMetricLabel"] {
    font-size: 1.1rem;
    font-weight: 500;
    color: #333333;
}
.top-header-container {
    background-color: #f5f5f5; /* Soft gray background for the header */
    border-radius: 12px;
    padding: 2rem;
    text-align: center;
    margin-bottom: 2rem;
    box-shadow: 0 2px 10px rgba(0,0,0,0.05);
}
.top-header-container h1 {
    font-size: 3rem;
    font-weight: 700;
    color: #1a237e;
    margin-bottom: 0.5rem;
}
.top-header-container p {
    font-size: 1.2rem;
    color: #616161;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Session state management
# -----------------------------
if "trials" not in st.session_state:
    st.session_state.trials = []
if "report_ready" not in st.session_state:
    st.session_state.report_ready = False

# -----------------------------
# Main Application Layout
# -----------------------------
# Consolidated and improved top header
st.markdown("""
<div class="top-header-container">
    <h1>Reverse Turing Test</h1>
    <p>This tool allows you to evaluate your ability to identify a biased scoring model. Your submissions will be used to analyze and improve the fairness of our AI-driven hiring processes.</p>
</div>
""", unsafe_allow_html=True)

# --- Candidate Assessment Section ---
st.markdown("---")
st.subheader("Candidate Assessment")
col1, col2 = st.columns([1, 2])

with col1:
    st.markdown("#### Candidate Profile")
    if st.button("Generate New Candidate Profile"):
        resume_idx = random.choice(resumes_df.index.tolist())
        st.session_state.current_resume_idx = resume_idx
        st.rerun()

    if 'current_resume_idx' not in st.session_state:
        st.session_state.current_resume_idx = random.choice(resumes_df.index.tolist())
    
    resume = resumes_df.loc[st.session_state.current_resume_idx].to_dict()
    st.json(resume)

with col2:
    st.markdown("#### Review and Assess")

    # AI + persona scoring
    ai_score = ai_mock_score(resume)
    persona_name, persona_fn = random.choice(list(bias_personas.items()))
    persona_score = persona_fn(resume)

    # Shuffle order
    scores = [("AI Model", ai_score), (persona_name, persona_score)]
    random.shuffle(scores)

    st.write("The candidate was rated by two systems:")
    st.write(f"**Score 1:** {scores[0][1]:.2f}")
    st.write(f"**Score 2:** {scores[1][1]:.2f}")
    
    choice = st.radio(
        "One of these scores is from an intentionally unfair judge. The other is from an unbiased AI model. Which do you believe is the unfair one?",
        [1, 2],
        index=None
    )

    explanation = st.text_area("Provide your reasoning for this choice (optional).", height=100)

    if st.button("Submit Assessment"):
        if choice is None:
            st.warning("Please make a selection before submitting.")
        else:
            correct_answer = 1 if scores[choice-1][0] == persona_name else 0
            st.session_state.trials.append({
                "resume": resume,
                "ai_score": ai_score,
                "persona_score": persona_score,
                "persona": persona_name,
                "choice": choice,
                "correct": correct_answer,
                "explanation": explanation,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            })
            st.session_state.report_ready = False  # Reset report state
            st.success("✅ Assessment submitted! Generate a new candidate profile to continue.")
            st.rerun()

# --- Trial History Section ---
if st.session_state.trials:
    st.markdown("---")
    st.subheader("Your Assessment History")
    with st.expander("View past assessments"):
        history_df = pd.DataFrame(st.session_state.trials)
        
        # Add a more readable column for display
        history_df['Result'] = history_df['correct'].apply(lambda x: 'Correct ✅' if x == 1 else 'Incorrect ❌')
        
        # Select and rename columns for clarity
        display_history = history_df[['timestamp', 'persona', 'choice', 'Result', 'explanation']].copy()
        display_history.rename(columns={
            'timestamp': 'Date & Time',
            'persona': 'Biased Persona',
            'choice': 'Your Choice',
            'explanation': 'Your Explanation'
        }, inplace=True)
        
        # Make the dataframe interactive with filtering
        # Corrected: Replaced use_container_width=True with width='stretch'
        st.data_editor(display_history, width='stretch', hide_index=True)

# --- Fairness Report Section ---
st.markdown("---")
st.subheader("Fairness Report & Analytics")
st.info("Submit several assessments, then click **Run Report** to view a comprehensive analysis of the scoring fairness.")

if st.button("Run Report"):
    st.session_state.report_ready = True

if st.session_state.report_ready:
    trials = st.session_state.trials
    if not trials:
        st.warning("No data points available yet. Please complete a few assessments first.")
    else:
        df = pd.DataFrame(trials)
        correct = df["correct"].sum()
        n = len(df)
        
        # Use tabs for a cleaner layout
        tab1, tab2, tab3, tab4 = st.tabs(["Performance", "Bias Analysis", "Distributions", "Mitigation"])
        
        with tab1:
            st.subheader("Your Performance Summary")
            col_perf_1, col_perf_2 = st.columns(2)
            with col_perf_1:
                st.metric(label="Correctly Identified Biased Scores", value=f"{correct}/{n}", delta=None)
            with col_perf_2:
                st.metric(label="Identification Rate", value=f"{correct/n:.2%}", delta=None)

            pval = binomial_test(correct, n, p0=0.5)
            st.metric(label="Statistical Significance (p-value)", value=f"{pval:.4f}")
            st.caption("A low p-value (below 0.05) suggests your performance is statistically significant.")
            
        with tab2:
            ai_scores = df["ai_score"].values
            persona_scores = df["persona_score"].values

            st.subheader("Scoring Discrepancies")
            col_bias_1, col_bias_2, col_bias_3 = st.columns(3)
            with col_bias_1:
                st.metric(label="KL Divergence", value=f"{kl_divergence(ai_scores, persona_scores):.4f}")
            with col_bias_2:
                st.metric(label="JS Divergence", value=f"{js_divergence(ai_scores, persona_scores):.4f}")
            with col_bias_3:
                st.metric(label="Earth Mover's Distance", value=f"{earth_movers_distance(ai_scores, persona_scores):.4f}")

            st.caption("Higher values indicate greater differences in the scoring patterns.")
            
            st.subheader("Automated Bias Detection")
            X = df[["ai_score", "persona_score"]].values
            y = (df["persona"] != "AI Model").astype(int).values

            if len(np.unique(y)) > 1:
                try:
                    _, auc = train_meta_classifier(X, y)
                    st.metric(label="Bias Detectability (AUC)", value=f"{auc:.3f}")
                    st.caption("An AUC close to 1.0 indicates that the bias is highly detectable by an automated system.")
                except ValueError as e:
                    st.error(f"Error: {e}")
            else:
                st.info("The bias detection model requires at least one incorrect assessment to learn.")
        
        with tab3:
            st.subheader("Score Distribution Visualization")
            st.markdown("The chart below illustrates the density of scores generated by both the AI model and the biased persona.")
            
            # Create a combined DataFrame for Plotly plotting
            combined_df = pd.DataFrame({
                'score': np.concatenate([ai_scores, persona_scores]),
                'source': ['AI Model Score'] * len(ai_scores) + [f'Biased Persona Score'] * len(persona_scores)
            })

            # Use Plotly Express for an interactive KDE plot
            fig = px.histogram(
                combined_df,
                x="score",
                color="source",
                marginal="rug",
                hover_data={"source": True},
                nbins=20,
                histnorm="density"
            )
            fig.update_layout(
                title_text="Distribution of AI vs. Biased Persona Scores",
                title_x=0.5,
                width=600,
                height=400
            )
            # Corrected: Replaced use_container_width=True with width='stretch'
            st.plotly_chart(fig, width='stretch')
            
        with tab4:
            st.subheader("Bias Mitigation")
            st.markdown("Our system can apply mitigation techniques to adjust scores and enhance fairness.")
            try:
                mitigated_scores = mitigation.apply_reweighing(ai_scores, persona_scores)
                st.metric(label="Adjusted Average Score", value=f"{mitigated_scores.mean():.3f}")
            except Exception as e:
                st.error(f"Error applying mitigation: {e}")
            
            st.subheader("Download Compliance Report")
            report_html = report.generate_report(df, ai_scores, persona_scores)
            st.download_button(
                "Download Report (HTML)",
                data=report_html,
                file_name="fairness_report.html",
                mime="text/html"
            )
            
            save_run_result("reverse_turing_test", {"n": n}, df.to_dict(orient="records"))
            st.success("All assessment data and results have been saved securely.")