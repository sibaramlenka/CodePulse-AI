
from src.feature_preprocessor import preprocess_commit_features

def test_preprocessing():

    raw_features = {
        "nfiles": 4,
        "la": 100,
        "ld": 25,
        "hunks": 5,
        "ndirs": 2,
        "nexts": 3,
        "test_ratio": 0.5,
        "a_prior_n": 10,
        "a_days": 30,
        "msg_len": 50,
        "msg_ref": 1,
        "commit_hour": 14,
        "commit_day": 2
    }

    processed = preprocess_commit_features(raw_features)

    print("\nPROCESSED FEATURES")
    print("==================")
    print(processed.to_string(index=False))

    print("\nFEATURE COUNT:", len(processed.columns))

    print("\nVALIDATION")
    print("==========")
    assert len(processed.columns) == 13
    assert processed.iloc[0]["nfiles"] == __import__("numpy").log1p(4)
    assert processed.iloc[0]["test_ratio"] == 0.5
    assert processed.iloc[0]["msg_ref"] == 1

    print("All preprocessing checks passed!")

if __name__ == "__main__":
    test_preprocessing()