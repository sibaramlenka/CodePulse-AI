
# frontend/components/style.py

import streamlit as st


def apply_custom_styles():
    """Apply the CodePulse AI dark dashboard theme."""

    st.markdown(
        """
        <style>
        /* Main application background */
        .stApp {
            background-color: #0B1120;
            color: #E2E8F0;
        }

        /* Main content spacing */
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
            max-width: 1450px;
        }

        /* Headings */
        h1, h2, h3 {
            color: #F8FAFC !important;
            font-weight: 700 !important;
        }

        /* Normal text */
        p, label, span {
            color: #CBD5E1;
        }

        /* Sidebar */
        [data-testid="stSidebar"] {
            background-color: #111827;
            border-right: 1px solid #263244;
        }

        /* Metric cards */
        [data-testid="stMetric"] {
            background-color: #151F32;
            border: 1px solid #26364F;
            padding: 18px;
            border-radius: 12px;
        }

        [data-testid="stMetricLabel"] {
            color: #94A3B8 !important;
        }

        [data-testid="stMetricValue"] {
            color: #38BDF8 !important;
        }

        /* Dividers */
        hr {
            border-color: #263244;
        }

        /* Buttons */
        .stButton > button {
            background-color: #2563EB;
            color: white;
            border: none;
            border-radius: 8px;
            padding: 0.5rem 1rem;
            font-weight: 600;
        }

        .stButton > button:hover {
            background-color: #1D4ED8;
            color: white;
            border: none;
        }

        </style>
        """,
        unsafe_allow_html=True
    )
