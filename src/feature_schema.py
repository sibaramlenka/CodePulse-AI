"""
Central definition of the numerical features
used by the CodePulse AI hybrid model.
"""

FEATURE_COLUMNS = [
    "nfiles",
    "la",
    "ld",
    "hunks",
    "ndirs",
    "nexts",
    "test_ratio",
    "a_prior_n",
    "a_days",
    "msg_len",
    "msg_ref",
    "commit_hour",
    "commit_day"
]

EXPECTED_NUMERICAL_FEATURES = len(FEATURE_COLUMNS)

EXPECTED_CODEBERT_FEATURES = 768

EXPECTED_HYBRID_FEATURES = (
    EXPECTED_NUMERICAL_FEATURES
    + EXPECTED_CODEBERT_FEATURES
)