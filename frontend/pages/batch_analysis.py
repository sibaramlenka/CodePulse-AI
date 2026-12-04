
import streamlit as st
import pandas as pd
import plotly.express as px

from frontend.services.api_client import predict_batch_commits


def render_batch_analysis():

    st.title("Batch Commit Analysis")
    st.caption(
        "Analyze multiple Git commits and compare their predicted bug risks."
    )

    st.info(
        "You can analyze up to 10 commits in one request. "
        "Enter one Git commit reference per line."
    )

    with st.form("batch_analysis_form"):

        repository_path = st.text_input(
            "Repository Path",
            value=r"C:\Users\Sibar\CodePulse-AI"
        )

        commit_input = st.text_area(
            "Commit References",
            value="HEAD\nHEAD~1",
            height=120,
            help="Example: HEAD, HEAD~1, or a commit SHA. One per line."
        )

        submitted = st.form_submit_button(
            "Analyze Commits",
            use_container_width=True
        )

    if submitted:

        commit_hashes = [
            commit.strip()
            for commit in commit_input.splitlines()
            if commit.strip()
        ]

        if not repository_path.strip():
            st.error("Please enter a repository path.")

        elif not commit_hashes:
            st.error("Please enter at least one commit reference.")

        elif len(commit_hashes) > 10:
            st.error("You can analyze a maximum of 10 commits.")

        elif len(commit_hashes) != len(set(commit_hashes)):
            st.error("Duplicate commit references are not allowed.")

        else:

            with st.spinner(
                "Analyzing commits... This may take some time."
            ):

                response = predict_batch_commits(
                    repository_path,
                    commit_hashes
                )

            if response.get("status") == "error":
                st.error(response.get("message", "Batch analysis failed."))

            else:

                st.subheader("Batch Analysis Summary")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Total Commits",
                    response.get("total_commits", 0)
                )

                col2.metric(
                    "Successful",
                    response.get("successful", 0)
                )

                col3.metric(
                    "Failed",
                    response.get("failed", 0)
                )

                status = response.get("status", "unknown")

                if status == "success":
                    st.success("All commits analyzed successfully.")

                elif status == "partial_success":
                    st.warning(
                        "Some commits could not be analyzed. "
                        "Review the results below."
                    )

                else:
                    st.error("No commits were analyzed successfully.")

                results = response.get("results", [])

                successful_results = [
                    item for item in results
                    if item.get("status") == "success"
                ]

                failed_results = [
                    item for item in results
                    if item.get("status") == "failed"
                ]

                if successful_results:

                    st.subheader("Commit Risk Comparison")

                    chart_data = pd.DataFrame(successful_results)

                    fig = px.bar(
                        chart_data,
                        x="commit",
                        y="risk_percentage",
                        color="risk_level",
                        text="risk_percentage",
                        color_discrete_map={
                            "Low": "#22c55e",
                            "Medium": "#f59e0b",
                            "High": "#ef4444"
                        },
                        labels={
                            "commit": "Commit Reference",
                            "risk_percentage": "Predicted Bug Risk (%)",
                            "risk_level": "Risk Level"
                        },
                        title="Predicted Bug Risk by Commit"
                    )

                    fig.update_traces(
                        texttemplate="%{text:.2f}%",
                        textposition="outside"
                    )

                    fig.update_layout(
                        template="plotly_dark",
                        yaxis_range=[0, 100]
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                    st.subheader("Successful Predictions")

                    display_data = pd.DataFrame([
                        {
                            "Commit": item.get("commit"),
                            "Resolved SHA": item.get("resolved_commit"),
                            "Risk (%)": item.get("risk_percentage"),
                            "Risk Level": item.get("risk_level")
                        }
                        for item in successful_results
                    ])

                    st.dataframe(
                        display_data,
                        use_container_width=True,
                        hide_index=True
                    )

                if failed_results:

                    st.subheader("Failed Predictions")

                    for item in failed_results:

                        st.error(
                            f"Commit: {item.get('commit')} — "
                            f"{item.get('error', 'Unknown error')}"
                        )

                st.caption(
                    "Predictions are estimates, not guarantees. "
                    "Risk-level thresholds are heuristic and have not "
                    "been validated as operational decision thresholds."
                )
