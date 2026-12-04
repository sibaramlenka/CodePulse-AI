
# frontend/app.py

import streamlit as st
from frontend.pages.model_information import render_model_information
from frontend.pages.repository_analytics import render_repository_analytics
from frontend.pages.explainability import render_explainability
# --------------------------------------------------
# IMPORTS
# --------------------------------------------------

from frontend.config import APP_TITLE, APP_ICON

from frontend.components.style import apply_custom_styles
from frontend.components.sidebar import render_sidebar

from frontend.services.api_client import (
    check_backend_health,
    get_model_info
)

from frontend.pages.commit_analysis import render_commit_analysis
from frontend.pages.batch_analysis import render_batch_analysis


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide"
)


# --------------------------------------------------
# 2. APPLY CUSTOM STYLING
# --------------------------------------------------

apply_custom_styles()


# --------------------------------------------------
# 3. SIDEBAR NAVIGATION
# --------------------------------------------------

selected_page = render_sidebar()


# --------------------------------------------------
# 4. OVERVIEW PAGE
# --------------------------------------------------

if selected_page == "Overview":

    st.title("📊 CodePulse AI")

    st.caption(
        "Intelligent Git commit risk analysis "
        "using Machine Learning and Deep Learning"
    )

    st.divider()

    # Backend connection status
    st.subheader("System Status")

    health = check_backend_health()

    if health.get("status") == "healthy":

        st.success("FastAPI Backend: Connected")

    else:

        st.error("FastAPI Backend: Disconnected")

        st.error(
            health.get("message", "Unknown error")
        )

    # Model information
    st.subheader("Model Information")

    model_info = get_model_info()

    if model_info.get("status") == "loaded":

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Model",
                model_info["model_name"]
            )

        with col2:
            st.metric(
                "Architecture",
                model_info["architecture"]
            )

        with col3:
            st.metric(
                "Input Features",
                model_info["input_features"]["total"]
            )

        st.divider()

        # Model evaluation
        st.subheader("Model Evaluation")

        metrics = model_info["evaluation_metrics"]

        col1, col2, col3, col4, col5 = st.columns(5)

        with col1:
            st.metric(
                "PR-AUC",
                f"{metrics['test_pr_auc']:.4f}"
            )

        with col2:
            st.metric(
                "ROC-AUC",
                f"{metrics['test_roc_auc']:.4f}"
            )

        with col3:
            st.metric(
                "Precision",
                f"{metrics['test_precision']:.4f}"
            )

        with col4:
            st.metric(
                "Recall",
                f"{metrics['test_recall']:.4f}"
            )

        with col5:
            st.metric(
                "F1 Score",
                f"{metrics['test_f1']:.4f}"
            )

    else:

        st.warning(
            "Model information is currently unavailable."
        )

        st.write(
            model_info.get(
                "message",
                "Please check the backend."
            )
        )


# --------------------------------------------------
# 5. COMMIT ANALYSIS PAGE
# --------------------------------------------------

elif selected_page == "Commit Analysis":

    render_commit_analysis()


# --------------------------------------------------
# 6. BATCH ANALYSIS PAGE
# --------------------------------------------------

elif selected_page == "Batch Analysis":

    render_batch_analysis()

elif selected_page == "Explainability":
    render_explainability()

# --------------------------------------------------
# 7. REPOSITORY ANALYTICS PAGE
# --------------------------------------------------

# --------------------------------------------------
# 7. REPOSITORY ANALYTICS PAGE
# --------------------------------------------------

elif selected_page == "Repository Analytics":

    render_repository_analytics()



# --------------------------------------------------
# 9. MODEL INFORMATION PAGE
# --------------------------------------------------

elif selected_page == "Model Information":

    render_model_information()
