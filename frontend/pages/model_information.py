
# frontend/pages/model_information.py

import streamlit as st
import pandas as pd
import plotly.express as px

from frontend.services.api_client import get_model_info


def render_model_information():

    st.title("⚙️ Model Information")

    st.caption(
        "Explore the CodePulse AI architecture, model performance "
        "and evaluation results."
    )

    st.divider()

    # ------------------------------------------
    # 1. LOAD MODEL INFORMATION
    # ------------------------------------------

    with st.spinner("Loading model information..."):
        info = get_model_info()

    if info.get("status") != "loaded":

        st.error(
            info.get(
                "message",
                "Model information is currently unavailable."
            )
        )

        return

    # ------------------------------------------
    # 2. MODEL OVERVIEW
    # ------------------------------------------

    st.subheader("Model Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Model",
            info["model_name"]
        )

    with col2:
        st.metric(
            "Architecture",
            info["architecture"]
        )

    with col3:
        st.metric(
            "Total Input Features",
            info["input_features"]["total"]
        )

    # ------------------------------------------
    # 3. HYBRID MODEL ARCHITECTURE
    # ------------------------------------------

    st.divider()

    st.subheader("Hybrid Model Architecture")

    st.markdown(
        """
        CodePulse AI combines contextual commit-message
        representations with numerical commit-level features.

        **CodeBERT**
        - Generates a 768-dimensional representation of the commit subject.
        - Captures contextual information from the commit message.

        **Numerical Features**
        - Uses 13 commit-level features.
        - Includes changed lines, files, hunks, author history
          and commit metadata.

        **XGBoost**
        - Combines the 768 CodeBERT features and 13 numerical features.
        - Produces the final bug-inducing commit risk prediction.
        """
    )

    st.code(
        """
        Commit Subject
              |
              v
        CodeBERT Embeddings (768)
              |
              |
        Commit Metadata (13)
              |
              v
        Feature Concatenation (781)
              |
              v
        XGBoost Classifier
              |
              v
        Predicted Bug Risk
        """,
        language="text"
    )

    # ------------------------------------------
    # 4. INPUT FEATURE BREAKDOWN
    # ------------------------------------------

    st.divider()

    st.subheader("Input Feature Breakdown")

    feature_info = info["input_features"]

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Total Features",
            feature_info["total"]
        )

    with col2:
        st.metric(
            "CodeBERT Embeddings",
            feature_info["codebert_embeddings"]
        )

    with col3:
        st.metric(
            "Numerical Features",
            feature_info["numerical_features"]
        )

    feature_df = pd.DataFrame({
        "Feature Type": [
            "CodeBERT Embeddings",
            "Numerical Features"
        ],
        "Count": [
            feature_info["codebert_embeddings"],
            feature_info["numerical_features"]
        ]
    })

    fig = px.pie(
        feature_df,
        names="Feature Type",
        values="Count",
        hole=0.55,
        title="781 Model Input Features"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white")
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ------------------------------------------
    # 5. TEST DATASET PERFORMANCE
    # ------------------------------------------

    st.divider()

    st.subheader("Test Dataset Performance")

    metrics = info["evaluation_metrics"]

    metric_values = [
        ("PR-AUC", metrics["test_pr_auc"]),
        ("ROC-AUC", metrics["test_roc_auc"]),
        ("Precision", metrics["test_precision"]),
        ("Recall", metrics["test_recall"]),
        ("F1 Score", metrics["test_f1"])
    ]

    metric_columns = st.columns(5)

    for column, (name, value) in zip(
        metric_columns,
        metric_values
    ):

        column.metric(
            name,
            f"{value:.4f}"
        )

    st.caption(
        "These are recorded results from the held-out test dataset "
        "of unseen repositories."
    )

    # ------------------------------------------
    # 6. RISK CLASSIFICATION THRESHOLDS
    # ------------------------------------------

    st.divider()

    st.subheader("Risk Classification Thresholds")

    thresholds = info["risk_thresholds"]

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Medium Risk Threshold",
            f"{thresholds['medium']:.0%}"
        )

    with col2:
        st.metric(
            "High Risk Threshold",
            f"{thresholds['high']:.0%}"
        )

    st.info(
        """
        Risk levels are currently assigned using heuristic thresholds:

        - Low: Below the medium threshold.
        - Medium: At or above the medium threshold and below high.
        - High: At or above the high threshold.

        These thresholds have not been validated as optimal
        operating thresholds.
        """
    )

    # ------------------------------------------
    # 7. MODEL LIMITATIONS
    # ------------------------------------------

    st.divider()

    st.subheader("Model Limitations")

    st.warning(
        """
        - Bug-inducing commit labels are generated using SZZ-based
          methods and may contain noise.
        - CodeBERT currently processes commit subjects, not complete
          source-code diffs.
        - Risk predictions are estimates, not guarantees that a
          commit contains a bug.
        - Risk-level thresholds are heuristic and have not been
          validated as optimal decision thresholds.
        - SHAP explanations describe model behavior, not causation.
        """
    )

    # ------------------------------------------
    # 8. MODEL STATUS
    # ------------------------------------------

    st.divider()

    st.subheader("Model Status")

    st.success(
        "CodePulse AI hybrid model information loaded successfully."
    )

    st.caption(
        "Architecture: CodeBERT + XGBoost | "
        "Input dimensions: 781"
    )
