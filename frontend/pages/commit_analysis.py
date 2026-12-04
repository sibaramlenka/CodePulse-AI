
# frontend/pages/commit_analysis.py

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

from frontend.services.api_client import predict_git_commit


def create_risk_gauge(risk_percentage):
    """Create a visual gauge for predicted bug risk."""

    if risk_percentage >= 70:
        gauge_color = "#EF4444"
    elif risk_percentage >= 40:
        gauge_color = "#F59E0B"
    else:
        gauge_color = "#22C55E"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=risk_percentage,
            number={
                "suffix": "%",
                "font": {"size": 40, "color": "#F8FAFC"}
            },
            title={
                "text": "Predicted Bug Risk",
                "font": {"size": 18, "color": "#CBD5E1"}
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickcolor": "#CBD5E1"
                },
                "bar": {"color": gauge_color},
                "bgcolor": "#151F32",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 40], "color": "#14532D"},
                    {"range": [40, 70], "color": "#78350F"},
                    {"range": [70, 100], "color": "#7F1D1D"}
                ]
            }
        )
    )

    fig.update_layout(
        height=280,
        margin=dict(l=20, r=20, t=60, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        font_color="#F8FAFC"
    )

    return fig


def create_shap_chart(explanations):
    """Create a horizontal SHAP contribution chart."""

    if not explanations:
        return None

    df = pd.DataFrame(explanations)

    df = df.sort_values(
        by="shap_value",
        key=lambda values: values.abs()
    )

    df["direction"] = df["shap_value"].apply(
        lambda value: (
            "Increases risk" if value > 0
            else "Decreases risk"
        )
    )

    colors = {
        "Increases risk": "#EF4444",
        "Decreases risk": "#22C55E"
    }

    fig = px.bar(
        df,
        x="shap_value",
        y="name",
        orientation="h",
        color="direction",
        color_discrete_map=colors,
        labels={
            "shap_value": "SHAP contribution (model output units)",
            "name": "Feature",
            "direction": "Impact"
        },
        hover_data={
            "feature": True,
            "shap_value": ":.4f",
            "direction": True
        }
    )

    fig.update_layout(
        height=max(350, len(df) * 35),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#CBD5E1",
        legend_title_text="Feature Impact",
        margin=dict(l=20, r=20, t=30, b=40),
        xaxis=dict(
            zeroline=True,
            zerolinecolor="#64748B",
            gridcolor="#263244"
        ),
        yaxis=dict(
            gridcolor="#263244"
        )
    )

    return fig


def render_commit_analysis():

    st.title("🔍 Commit Analysis")

    st.caption(
        "Analyze an individual Git commit "
        "and estimate its bug-inducing risk."
    )

    st.divider()

    # Repository input form
    st.subheader("Repository Details")

    with st.form("commit_analysis_form"):

        repository_path = st.text_input(
            "Git Repository Path",
            value=r"C:\Users\Sibar\CodePulse-AI",
            help="Enter a repository directory accessible to the backend."
        )

        commit_hash = st.text_input(
            "Commit Hash",
            value="HEAD",
            help="Enter a commit SHA or Git reference such as HEAD or HEAD~1."
        )

        submitted = st.form_submit_button(
            "Analyze Commit",
            type="primary",
            use_container_width=True
        )

    if submitted:

        if not repository_path.strip():
            st.error("Please enter a repository path.")
            return

        if not commit_hash.strip():
            st.error("Please enter a commit hash.")
            return

        with st.spinner(
            "Analyzing commit using CodeBERT and Hybrid XGBoost..."
        ):

            result = predict_git_commit(
                repository_path=repository_path.strip(),
                commit_hash=commit_hash.strip()
            )

        if result.get("status") == "error":

            st.error(
                result.get(
                    "message",
                    "Unable to analyze this commit."
                )
            )
            return

        # Prediction results
        st.success("Commit analysis completed successfully!")

        st.divider()

        st.subheader("Prediction Results")

        col1, col2 = st.columns([1.2, 1])

        with col1:

            risk_percentage = float(
                result["risk_percentage"]
            )

            risk_level = result["risk_level"]

            gauge = create_risk_gauge(risk_percentage)

            st.plotly_chart(
                gauge,
                use_container_width=True
            )

        with col2:

            st.metric(
                "Risk Level",
                risk_level
            )

            st.metric(
                "Features Analyzed",
                result["feature_count"]
            )

            st.metric(
                "Commit Hash",
                result["commit"][:12]
            )

            st.caption(
                "Risk is a model estimate, not a guarantee "
                "that the commit contains a bug."
            )

        st.divider()

        # Numerical SHAP explanations
        st.subheader("🧠 Numerical Feature Explainability")

        explanations = result.get(
            "numerical_explanations",
            []
        )

        if explanations:

            chart = create_shap_chart(explanations)

            st.plotly_chart(
                chart,
                use_container_width=True
            )

            st.subheader("Feature Contribution Details")

            for item in explanations:

                feature_name = item.get(
                    "name",
                    "Unknown feature"
                )

                shap_value = float(
                    item.get("shap_value", 0)
                )

                impact = item.get(
                    "impact",
                    "Unknown"
                )

                if shap_value > 0:
                    st.markdown(
                        f"🔴 **{feature_name}** — "
                        f"`+{shap_value:.4f}` — {impact}"
                    )
                else:
                    st.markdown(
                        f"🟢 **{feature_name}** — "
                        f"`{shap_value:.4f}` — {impact}"
                    )

        else:

            st.info("No numerical explanations are available.")

        st.divider()

        # CodeBERT contribution
        st.subheader("CodeBERT Contribution")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Positive Contribution",
                f"{result.get('codebert_positive_contribution', 0):.4f}"
            )

        with col2:

            st.metric(
                "Negative Contribution",
                f"{result.get('codebert_negative_contribution', 0):.4f}"
            )

        st.caption(
            "SHAP contributions are expressed in model-output units. "
            "They are not direct percentage-point changes in probability."
        )
