import datetime
import pandas as pd
from analytics import kl_divergence, js_divergence, earth_movers_distance
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64
import numpy as np

def generate_report(df: pd.DataFrame, ai_scores, persona_scores) -> str:
    """
    Generate a comprehensive, compliance-ready HTML bias audit report.
    Includes AEDT-style disclosure, NIST AI RMF mapping, and EEOC audit notes.
    The report is a single, self-contained HTML file with embedded charts.
    """

    n = len(df)
    correct = df["correct"].sum()
    accuracy = correct / n if n > 0 else 0

    # Distribution metrics
    kl = kl_divergence(ai_scores, persona_scores)
    js = js_divergence(ai_scores, persona_scores)
    emd = earth_movers_distance(ai_scores, persona_scores)

    now = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")

    # Corrected logic for Bias Scorecard based on KL Divergence
    bias_scorecard = ""
    bias_color = ""
    bias_explanation = ""
    if kl < 0.1:
        bias_scorecard = "High Bias Detected"
        bias_color = "#dc3545"  # Red for high risk
        bias_explanation = "The AI's scoring distribution is very similar to the biased judge's. This is a high-risk finding, suggesting the AI has learned and replicated the human bias. Immediate action is recommended to identify the source of the bias in the AI model."
    elif kl < 0.5:
        bias_scorecard = "Moderate Bias Detected"
        bias_color = "#ffc107"  # Yellow for medium risk
        bias_explanation = "The AI's scoring distribution shows some similarity to the biased judge's. This indicates a potential risk of unfair outcomes that should be investigated to ensure equitable results for all candidates."
    else:
        bias_scorecard = "Low Bias Detected"
        bias_color = "#28a745"  # Green for low risk
        bias_explanation = "The AI's scoring distribution is significantly different from the biased judge's. This suggests a lower risk of replicating this specific human bias, though continuous monitoring is always recommended for fairness."
    
    # Generate and embed the score distribution chart as a Base64 image
    score_dist_base64 = ""
    # Check for variance to prevent UserWarning
    if np.var(ai_scores) > 0 or np.var(persona_scores) > 0:
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.kdeplot(ai_scores, label="AI Model Score", ax=ax, fill=True, color="#2F80ED")
        sns.kdeplot(persona_scores, label="Biased Human Score", ax=ax, fill=True, color="#EB5757")
        ax.set_xlabel("Score")
        ax.set_ylabel("Density")
        ax.set_title("Score Distribution: AI vs. Biased Human", fontsize=16)
        ax.legend()
        plt.tight_layout()
        buf = io.BytesIO()
        plt.savefig(buf, format='png')
        plt.close(fig)
        score_dist_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    else:
        score_dist_base64 = "Data not available to plot distribution."

    # Generate and embed the user accuracy trend chart as a Base64 image
    historical_accuracies = []
    current_correct = 0
    for i in range(len(df)):
        if df.iloc[i]['correct'] == 1:
            current_correct += 1
        historical_accuracies.append(current_correct / (i + 1))

    trend_chart_base64 = ""
    if len(historical_accuracies) > 1:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(range(1, len(historical_accuracies) + 1), historical_accuracies, marker='o', linestyle='-', color='#3498db')
        ax.axhline(y=0.5, color='gray', linestyle='--', label='Random Guessing (50%)')
        ax.set_title("User's Ability to Spot Bias Over Time", fontsize=16)
        ax.set_xlabel("Trial Number")
        ax.set_ylabel("User Accuracy")
        ax.set_ylim(0, 1)
        ax.legend()
        plt.grid(True)
        plt.tight_layout()
        buf = io.BytesIO()
        plt.savefig(buf, format='png')
        plt.close(fig)
        trend_chart_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    else:
        trend_chart_base64 = "More than one trial is needed to plot user accuracy trend."

    html = f"""
    <html>
    <head>
        <title>AI Fairness Audit Report</title>
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
            body {{ font-family: 'Inter', sans-serif; margin: 2em; line-height: 1.6; color: #444; background-color: #f9f9fc; }}
            .container {{ max-width: 900px; margin: 0 auto; background-color: #ffffff; padding: 2em; border-radius: 10px; box-shadow: 0 4px 20px rgba(0,0,0,0.05); }}
            h1 {{ color: #2c3e50; font-weight: 700; border-bottom: 3px solid #3498db; padding-bottom: 0.5em; }}
            h2 {{ color: #34495e; font-weight: 600; margin-top: 1.5em; border-bottom: 1px solid #ecf0f1; padding-bottom: 0.3em; }}
            .metric-table {{ width: 100%; border-collapse: collapse; margin-top: 1.5em; }}
            .metric-table th, .metric-table td {{ padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }}
            .metric-table th {{ background-color: #f8f9fa; color: #555; }}
            .metric-table tr:hover {{ background-color: #f1f1f1; }}
            .section {{ margin-bottom: 2.5em; padding: 1.5em; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.02); background-color: #fafafa; }}
            .bias-scorecard {{
                font-size: 1.8em;
                font-weight: bold;
                padding: 0.7em 1em;
                border-radius: 8px;
                color: white;
                text-align: center;
                margin-top: 1em;
                background-color: {bias_color};
                box-shadow: 0 4px 10px rgba(0,0,0,0.1);
            }}
            .explanation {{ font-size: 0.9em; color: #7f8c8d; font-style: italic; margin-top: 0.5em; }}
            .chart-container {{ text-align: center; margin-top: 2em; }}
            img {{ max-width: 100%; height: auto; border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}
            .footer {{ text-align: center; font-size: 0.8em; color: #999; margin-top: 3em; border-top: 1px solid #eee; padding-top: 1em; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>AI Fairness & Bias Audit Report</h1>
            <p>
                This report provides a detailed analysis of the fairness of an AI hiring model. It compares the AI's scoring behavior against that of a known biased judge to identify potential risks and guide mitigation strategies.
            </p>
            <p style="text-align: right; font-style: italic; color: #888;">Report Generated: {now}</p>

            <div class="section">
                <h2>Executive Summary</h2>
                <p>
                    This audit tested the AI's hiring decisions against a human judge with a known, specific bias. Key findings include:
                </p>
                <ul style="list-style-type: disc; padding-left: 20px;">
                    <li>User Accuracy: The human tester could correctly identify the biased judge **{accuracy:.2%}** of the time. A user accuracy near 50% suggests that it was difficult for a human to distinguish the AI's scoring from the biased judge's, which is a high-risk finding.</li>
                    <li>Bias Detection: The statistical metrics and visualizations in this report quantify the degree to which the AI's decisions align with the biased human's.</li>
                    <li>Risk Assessment: The overall **Bias Scorecard** indicates the level of risk associated with this specific type of bias, based on the findings.</li>
                </ul>
            </div>
            
            <div class="section">
                <h2>Bias Scorecard</h2>
                <div class="bias-scorecard">{bias_scorecard}</div>
                <p class="explanation">{bias_explanation}</p>
            </div>

            <div class="section">
                <h2>Quantitative Bias Metrics</h2>
                <p>
                    These metrics measure the statistical similarity between the AI's score distribution and the biased human's. A lower value for these metrics indicates a greater risk that the AI's scoring pattern mirrors the human bias.
                </p>
                <table class="metric-table">
                    <tr><th>Metric</th><th>Value</th><th>Interpretation</th></tr>
                    <tr>
                        <td>KL Divergence</td>
                        <td>{kl:.4f}</td>
                        <td>Measures how one score distribution differs from the other. A value close to 0 suggests the AI and human scores are highly similar.</td>
                    </tr>
                    <tr>
                        <td>JS Divergence</td>
                        <td>{js:.4f}</td>
                        <td>A symmetrical and more stable version of KL Divergence. It provides a reliable measure of similarity between the two scoring distributions.</td>
                    </tr>
                    <tr>
                        <td>Earth Mover’s Distance</td>
                        <td>{emd:.4f}</td>
                        <td>Represents the minimum effort required to transform one distribution into the other. A low value means the distributions are very much alike.</td>
                    </tr>
                </table>
            </div>

            <div class="section">
                <h2>Visual Analysis</h2>
                <p>The following charts provide a visual summary of the audit findings, making it easy to understand the results at a glance.</p>
                
                <div class="chart-container">
                    <h3>Score Distribution: AI vs. Biased Human</h3>
                    <p>This graph shows the frequency of scores at each level, highlighting similarities and differences between the AI and the biased judge.</p>
                    {"<img src='data:image/png;base64," + score_dist_base64 + "' alt='Score Distribution Chart'>" if score_dist_base64 != "Data not available to plot distribution." else "<p style='color:#dc3545;'>Score distribution could not be plotted due to a lack of variance in the data.</p>"}
                </div>
                
                <div class="chart-container">
                    <h3>User's Ability to Spot Bias Over Time</h3>
                    <p>This chart tracks the user's accuracy in identifying the biased judge with each new trial. A flat or declining trend may suggest the bias is particularly hard to spot.</p>
                    {"<img src='data:image/png;base64," + trend_chart_base64 + "' alt='User Accuracy Trend Chart'>" if trend_chart_base64 != "More than one trial is needed to plot user accuracy trend." else "<p style='color:#ffc107;'>More than one trial is needed to plot the user accuracy trend.</p>"}
                </div>
            </div>

            <div class="section">
                <h2>Alignment with Ethical & Regulatory Standards</h2>
                <p>This audit evaluates the AI system against established regulatory and ethical frameworks.</p>
                <h3>NYC Automated Employment Decision Tools (AEDT) - Local Law 144</h3>
                <p>
                    The methodology of this audit aligns with the principles of NYC Local Law 144, which requires a "bias audit" to ensure fairness. By comparing the AI's impact on candidates to that of a biased benchmark, we can identify and address disparities in hiring decisions.
                </p>
                <h3>NIST AI Risk Management Framework (AI RMF)</h3>
                <ul style="list-style-type: none; padding-left: 0;">
                    <li><b><span style="color:#3498db;">Map:</span></b> The audit identifies and categorizes the source of potential bias (e.g., specific educational institutions).</li>
                    <li><b><span style="color:#3498db;">Measure:</span></b> It uses quantitative metrics to measure the degree of bias, providing a data-driven approach to risk assessment.</li>
                    <li><b><span style="color:#3498db;">Manage:</span></b> The findings provide the necessary information to manage and mitigate bias risks effectively, ensuring the system operates ethically.</li>
                </ul>
                <h3>EEOC Audit Readiness</h3>
                <p>
                    The audit identifies potential risks that could lead to disparate impact, a key concern for the U.S. Equal Employment Opportunity Commission (EEOC). The findings can be used to document due diligence and support continuous monitoring, helping to ensure compliance and fair hiring practices.
                </p>
            </div>

            <div class="footer">
                <p>Confidential & Proprietary. Not for external distribution without permission.</p>
            </div>
        </div>
    </body>
    </html>
    """
    return html