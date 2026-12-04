
import streamlit as st
import pandas as pd
import plotly.express as px

from frontend.services.api_client import predict_git_commit


def create_explanation_chart(explanations):

    if not explanations:
        return None

    df = pd.DataFrame(explanations)

    df["direction"] = df["shap_value"].apply(
        lambda value: (
            "Increases model output"
            if value > 0
            else "Decreases model output"
        )
    )

    df = df.sort_values(
        by="shap_value",
        key=lambda values: values.abs(),
        ascending=True
    )

    fig = px.bar(
        df,
        x="shap_value",
        y="name",
        orientation="h",
        color="direction",
        color_discrete_map={
            "Increases model output": "#EF4444",
            "Decreases model output": "#22C55E"
        },
        labels={
            "shap_value": "SHAP contribution (model output units)",
            "name": "Feature",
            "direction": "Contribution"
        },
        hover_data={
            "shap_value": ":.5f",
            "impact": True
        },
        title="Numerical Feature Contributions"
    )

    fig.update_layout(
        template="plotly_dark",
        height=max(400, len(df) * 35),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis={
            "zeroline": True,
            "zerolinecolor": "#94A3B8"
        },
        margin=dict(l=20, r=20, t=60, b=40)
    )

    return fig


def render_explainability():

    st.title("🧠 Model Explainability")

    st.caption(
        "Understand how CodePulse AI's model features "
        "contribute to individual commit risk predictions."
    )

    st.divider()

    # ------------------------------------------
    # 1. COMMIT INPUT
    # ------------------------------------------

    st.subheader("Select a Git Commit")

    with st.form("explainability_form"):

        repository_path = st.text_input(
            "Repository Path",
            value=r"C:\Users\Sibar\CodePulse-AI"
        )

        commit_hash = st.text_input(
            "Commit Reference",
            value="HEAD"
        )

        submitted = st.form_submit_button(
            "Explain Prediction",
            type="primary",
            use_container_width=True
        )

    if not submitted:
        st.info(
            "Enter a repository path and commit reference "
            "to generate a model explanation."
        )
        return

    if not repository_path.strip():
        st.error("Please enter a repository path.")
        return

    if not commit_hash.strip():
        st.error("Please enter a commit reference.")
        return

    # ------------------------------------------
    # 2. GET PREDICTION AND EXPLANATION
    # ------------------------------------------

    with st.spinner(
        "Generating prediction and SHAP explanations..."
    ):

        result = predict_git_commit(
            repository_path=repository_path.strip(),
            commit_hash=commit_hash.strip()
        )

    if result.get("status") == "error":
        st.error(
            result.get("message", "Unable to generate explanation.")
        )
        return

    # ------------------------------------------
    # 3. PREDICTION SUMMARY
    # ------------------------------------------

    st.divider()

    st.subheader("Prediction Summary")

    risk = float(result.get("risk_percentage", 0))
    risk_level = result.get("risk_level", "Unknown")

    col1, col2, col3 = st.columns(3)

    col1.metric("Predicted Bug Risk", f"{risk:.2f}%")
    col2.metric("Risk Level", risk_level)
    col3.metric("Features Analyzed", result.get("feature_count", 0))

    st.caption(
        f"Commit: {result.get('commit', 'Unknown')}"
    )

    # ------------------------------------------
    # 4. NUMERICAL SHAP EXPLANATION
    # ------------------------------------------

    st.divider()

    st.subheader("Numerical Feature Contributions")

    explanations = result.get(
        "numerical_explanations",
        []
    )

    if explanations:

        chart = create_explanation_chart(explanations)

        if chart is not None:
            st.plotly_chart(
                chart,
                use_container_width=True
            )

        with st.expander("View all feature contribution details"):

            details = pd.DataFrame([
                {
                    "Feature": item.get("name", "Unknown"),
                    "SHAP Value": item.get("shap_value", 0),
                    "Impact": item.get("impact", "Unknown")
                }
                for item in explanations
            ])

            st.dataframe(
                details,
                use_container_width=True,
                hide_index=True
            )

    else:

        st.info("No numerical SHAP explanations are available.")

    # ------------------------------------------
    # 5. CODEBERT CONTRIBUTIONS
    # ------------------------------------------

    st.divider()

    st.subheader("CodeBERT Embedding Contributions")

    positive = float(
        result.get("codebert_positive_contribution", 0)
    )

    negative = float(
        result.get("codebert_negative_contribution", 0)
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Positive Contribution",
            f"{positive:.5f}"
        )

    with col2:
        st.metric(
            "Negative Contribution",
            f"{negative:.5f}"
        )

    st.caption(
        "These values summarize positive and negative SHAP "
        "contributions across the 768 CodeBERT embedding dimensions. "
        "They do not identify individual words or source-code lines."
    )

    # ------------------------------------------
    # 6. INTERPRETATION
    # ------------------------------------------

    st.divider()

    st.subheader("How to Interpret This Explanation")

    st.markdown(
        """
        - **Positive SHAP value:** Pushes the model output towards
          higher predicted bug risk.
        - **Negative SHAP value:** Pushes the model output towards
          lower predicted bug risk.
        - **Larger absolute SHAP value:** Represents a stronger
          contribution in the model's output space.
        - **CodeBERT contribution:** Summarizes embedding-level
          contributions rather than identifying specific code lines.
        """
    )

    st.warning(
        "SHAP explains model behavior, not the actual cause of a bug. "
        "Contributions are in model-output units, not direct "
        "probability percentage points."
    )
