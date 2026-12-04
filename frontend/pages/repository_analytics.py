
import streamlit as st
import pandas as pd
import plotly.express as px

from frontend.services.api_client import get_repository_summary


def render_repository_analytics():

    st.title("📈 Repository Analytics")

    st.caption(
        "Analyze repository-wide commit risk, "
        "risk distribution, and highest-risk commits."
    )

    st.divider()

    # ------------------------------------------
    # 1. REPOSITORY INPUT
    # ------------------------------------------

    with st.form("repository_analytics_form"):

        repository_path = st.text_input(
            "Repository Path",
            value=r"C:\Users\Sibar\CodePulse-AI"
        )

        max_commits = st.number_input(
            "Maximum Commits to Analyze",
            min_value=1,
            max_value=50,
            value=10,
            step=1
        )

        submitted = st.form_submit_button(
            "Analyze Repository",
            use_container_width=True
        )

    # ------------------------------------------
    # 2. CALL BACKEND API
    # ------------------------------------------

    if submitted:

        if not repository_path.strip():
            st.error("Please enter a repository path.")

            return

        with st.spinner(
            "Analyzing repository commits... Please wait."
        ):

            response = get_repository_summary(
                repository_path,
                int(max_commits)
            )

        if response.get("status") == "error":

            st.error(
                response.get(
                    "message",
                    "Repository analysis failed."
                )
            )

            return

        # ------------------------------------------
        # 3. REPOSITORY SUMMARY
        # ------------------------------------------

        st.divider()

        st.subheader("Repository Summary")

        st.caption(
            f"Repository: {response.get('repository', 'Unknown')}"
        )

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "Commits Analyzed",
                response.get("total_commits_analyzed", 0)
            )

        with col2:
            st.metric(
                "Average Bug Risk",
                f"{response.get('average_risk_percentage', 0):.2f}%"
            )

        with col3:
            st.metric(
                "Successful",
                response.get("successful", 0)
            )

        with col4:
            st.metric(
                "Failed",
                response.get("failed", 0)
            )

        # ------------------------------------------
        # 4. RISK DISTRIBUTION
        # ------------------------------------------

        st.divider()

        st.subheader("Commit Risk Distribution")

        distribution = response.get(
            "risk_distribution",
            {}
        )

        risk_data = pd.DataFrame({
            "Risk Level": ["Low", "Medium", "High"],
            "Commits": [
                distribution.get("low", 0),
                distribution.get("medium", 0),
                distribution.get("high", 0)
            ]
        })

        nonzero_risk_data = risk_data[
            risk_data["Commits"] > 0
        ]

        if not nonzero_risk_data.empty:

            col1, col2 = st.columns(2)

            with col1:

                fig = px.pie(
                    nonzero_risk_data,
                    names="Risk Level",
                    values="Commits",
                    hole=0.55,
                    color="Risk Level",
                    color_discrete_map={
                        "Low": "#22c55e",
                        "Medium": "#f59e0b",
                        "High": "#ef4444"
                    },
                    title="Risk Level Distribution"
                )

                fig.update_layout(
                    template="plotly_dark"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            with col2:

                fig = px.bar(
                    risk_data,
                    x="Risk Level",
                    y="Commits",
                    color="Risk Level",
                    text="Commits",
                    color_discrete_map={
                        "Low": "#22c55e",
                        "Medium": "#f59e0b",
                        "High": "#ef4444"
                    },
                    title="Commit Count by Risk Level"
                )

                fig.update_layout(
                    template="plotly_dark",
                    showlegend=False
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

        else:

            st.info(
                "No successful commit predictions are available "
                "for the risk distribution."
            )

        # ------------------------------------------
        # 5. HIGHEST-RISK COMMITS
        # ------------------------------------------

        st.divider()

        st.subheader("Highest-Risk Commits")

        highest_risk = response.get(
            "highest_risk_commits",
            []
        )

        if highest_risk:

            commits_df = pd.DataFrame([
                {
                    "Commit SHA": item.get("commit"),
                    "Predicted Risk (%)": item.get(
                        "risk_percentage"
                    ),
                    "Risk Level": item.get("risk_level"),
                    "Status": item.get("status")
                }
                for item in highest_risk
            ])

            st.dataframe(
                commits_df,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info(
                "No successful commit predictions are available."
            )

        # ------------------------------------------
        # 6. ANALYSIS STATUS
        # ------------------------------------------

        st.divider()

        status = response.get("status", "unknown")

        if status == "success":

            st.success(
                "Repository analysis completed successfully."
            )

        elif status == "partial_success":

            st.warning(
                "Repository analysis completed with some failures."
            )

        else:

            st.error(
                "Repository analysis did not complete successfully."
            )

        st.caption(
            "Bug-risk predictions are estimates, not guarantees. "
            "Risk categories use heuristic thresholds that have "
            "not been validated as operational decision thresholds."
        )
