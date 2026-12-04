
# frontend/components/sidebar.py

import streamlit as st


def render_sidebar():
    """Render the CodePulse AI sidebar navigation."""

    with st.sidebar:
        st.title("📊 CodePulse AI")

        st.caption("Intelligent Commit Risk Analysis")

        st.divider()

        selected_page = st.radio(
            "NAVIGATION",
            [
                "Overview",
                "Commit Analysis",
                "Batch Analysis",
                "Repository Analytics",
                "Explainability",
                "Model Information"
            ],
            index=0
        )

        st.divider()

        st.caption("Powered by CodeBERT + XGBoost")

        st.caption("Local Development Version")

    return selected_page
