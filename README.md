# CodePulse AI

### Intelligent Software Change Risk Prediction Platform

CodePulse AI is a Machine Learning and Deep Learning based software analytics platform that estimates the risk of software commits introducing bugs.

It combines Git commit metadata, software change metrics, CodeBERT representations and XGBoost to identify potentially risky commits. The platform provides commit-level predictions, batch analysis, repository-level summaries and explainability through SHAP.

> **Note:** Predictions are risk estimates, not guarantees that a commit contains a bug.

---

## 1. Problem Statement

Software development teams make frequent code changes. Some changes unintentionally introduce defects that may be discovered only after deployment or during testing.

Reviewing every commit with equal priority can consume significant engineering time.

CodePulse AI aims to help developers and reviewers prioritize potentially risky commits using historical software development data.

## 2. Key Features

- Commit-level bug-inducing risk prediction.
- Git repository commit extraction.
- Numerical Machine Learning using XGBoost.
- CodeBERT-based commit message representations.
- Hybrid CodeBERT and XGBoost architecture.
- SHAP-based prediction explanations.
- Batch commit analysis.
- Repository-level risk summaries.
- FastAPI REST API.
- Interactive Streamlit dashboard.

## 3. System Architecture

```text
                 Developer / User
                        |
                        v
                Streamlit Dashboard
                        |
                        v
                  FastAPI REST API
                        |
                        v
                 Input Validation
                        |
                        v
                Git Commit Extractor
                        |
               +--------+--------+
               |                 |
               v                 v
        Numerical Features  Commit Subject
               |                 |
               v                 v
        Feature Preprocessor  CodeBERT
               |                 |
               v                 v
        13 Numerical Features 768-D Embedding
               |                 |
               +--------+--------+
                        |
                        v
               Feature Concatenation
                        |
                        v
               781-Dimensional Vector
                        |
                        v
                    XGBoost
                        |
               +--------+--------+
               |                 |
               v                 v
          Risk Prediction   SHAP Explanation
               |                 |
               +--------+--------+
                        |
                        v
                 API Response
                        |
                        v
                Streamlit Dashboard
```

``

## 4. Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data Processing | NumPy, Pandas |
| Machine Learning | Scikit-learn, XGBoost |
| Deep Learning | PyTorch, Transformers |
| Language Model | CodeBERT |
| Explainable AI | SHAP |
| Backend | FastAPI |
| Frontend | Streamlit |
| Visualization | Plotly, Matplotlib, Seaborn |
| Dataset Handling | Hugging Face Datasets, PyArrow |
| Testing | Pytest |

## 5. Dataset

The project uses the publicly available `amazeng-co/git-jit-defects` dataset from Hugging Face.

Dataset characteristics:

- 360,463 commits.
- 48 repositories.
- 18,204 distinct author identifiers.
- 42,123 positive bug-inducing commit labels.
- 318,340 negative labels.
- Positive class proportion: approximately 11.69%.

The dataset contains commit metadata, change statistics and labels derived from historical bug-inducing commit identification.


**Repository-level evaluation:** The dataset was split by repository to reduce repository leakage. Training, validation and test sets contain separate repositories, allowing evaluation on repositories not seen during training.

| Split | Commits | Repositories |
|---|---:|---:|
| Training | 271,506 | 32 |
| Validation | 48,311 | 8 |
| Testing | 40,646 | 8 |

## 6. Model Development

Three approaches were evaluated.

### A. Numerical Machine Learning

Traditional ML models were trained using commit-level numerical features.

Models explored:
- Logistic Regression
- Random Forest
- XGBoost

### B. Deep Learning with CodeBERT

The `microsoft/codebert-base` model was fine-tuned using commit subject text.

The model generates a 768-dimensional representation of each commit subject.

### C. Hybrid Model

The hybrid architecture combines:

- 768-dimensional CodeBERT embeddings.
- 13 numerical commit features.
- Total: 781 input features.

XGBoost uses this combined representation to estimate commit risk.

## 7. Evaluation Results

The following results are from the held-out test repositories.

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|---:|
| Numerical XGBoost | 0.4048 | 0.8046 | 0.3104 | 0.6577 | 0.4217 |
| CodeBERT | 0.2971 | 0.7349 | 0.2679 | 0.5694 | 0.3643 |
| Hybrid | 0.4025 | 0.8093 | 0.3288 | 0.6377 | 0.4339 |

The hybrid model achieved the highest F1-score among these three approaches, while numerical XGBoost achieved slightly higher PR-AUC and recall.

These results show that combining textual and numerical information can provide a useful alternative representation, but does not improve every metric.

## 8. Explainability

CodePulse AI uses SHAP to explain model predictions.

The explanation module identifies numerical features that contribute positively or negatively to the model's prediction.

The hybrid explainer also summarizes contributions from the CodeBERT embedding dimensions.

SHAP values are expressed in model output units and should not be interpreted as direct probability percentage changes or causal effects.

## 9. Application Modules

The Streamlit dashboard includes:

1. **Overview** - Model status and project metrics.
2. **Commit Analysis** - Analyze an individual Git commit.
3. **Batch Analysis** - Analyze multiple commits.
4. **Repository Analytics** - View repository-level risk summaries.
5. **Explainability** - Inspect model contributions.
6. **Model Information** - Review model architecture and evaluation.

## 10. Project Structure

```text

CodePulse-AI/
|
|-- backend/
|   |-- main.py
|   |-- schemas.py
|   |-- prediction_service.py
|   |-- explanation_service.py
|   |-- batch_prediction_service.py
|   |-- repository_summary_service.py
|   |-- logger.py
|
|-- frontend/
|   |-- app.py
|   |-- config.py
|   |-- components/
|   |   |-- sidebar.py
|   |   |-- style.py
|   |-- pages/
|   |   |-- commit_analysis.py
|   |   |-- batch_analysis.py
|   |   |-- repository_analytics.py
|   |   |-- explainability.py
|   |   |-- model_information.py
|   |-- services/
|       |-- api_client.py
|
|-- src/
|-- data/
|-- models/
|-- reports/
|-- tests/
|
|-- requirements.txt
|-- requirements-dev.txt
|-- pytest.ini
|-- README.md
```

## 11. Installation and Execution

### Prerequisites

- Python 3.11
- Git
- PyTorch-compatible CPU or CUDA environment

### Clone the repository

```bash
git clone https://github.com/sibaramlenka/CodePulse-AI
cd CodePulse-AI
```

### Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

Install a compatible PyTorch build separately, using the official PyTorch installation selector:

https://pytorch.org/get-started/locally/

The correct installation command depends on your operating system, Python version and CPU/CUDA environment.

### Start the FastAPI backend

```powershell
python -m uvicorn backend.main:app --reload
```

Backend:

`http://127.0.0.1:8000`

Interactive API documentation:

`http://127.0.0.1:8000/docs`

### Start the Streamlit frontend

Open another terminal, activate the same virtual environment, and run:

```powershell
python -m streamlit run frontend/app.py
```

The frontend communicates with the FastAPI backend.

**Model artifacts and required data files must also be available locally.** Installing Python packages alone does not download the trained project models.

## 12. Testing

Run the automated test suite:

```powershell
python -m pytest -v
```

Latest recorded regression result:

- 31 tests passed.
- 3 warnings.

## 13. Limitations

- CodeBERT currently processes commit subject text, not the complete source-code diff.
- Bug-inducing commit labels derived through SZZ-style methods can be noisy.
- Predictions are estimates and should not replace human code review.
- Risk classification thresholds are heuristic and require further validation for operational use.
- The hybrid embedding evaluation has a potential in-sample training embedding bias that requires further investigation.

## 14. Future Improvements

- Out-of-fold or frozen CodeBERT embeddings for more rigorous hybrid evaluation.
- Full code-diff representation.
- Model drift monitoring.
- MLflow experiment tracking.
- Docker containerization.
- CI/CD using GitHub Actions.
- Cloud deployment.
- Persistent prediction history.
- Improved model calibration and threshold selection.

## 15. Project Status

The local ML pipeline, Git integration, FastAPI backend, Streamlit dashboard and automated regression tests have been implemented.

Dockerization, MLOps integration, cloud deployment and final public release documentation remain planned work.

---

**CodePulse AI - Intelligent Software Change Risk Prediction**



## Dashboard Screenshots

### 1. Application Overview
![CodePulse AI Overview](docs/screenshots/Overview.jpeg)

### 2. Commit Risk Analysis
![Commit Prediction](docs/screenshots/commit-prediction.jpeg)

### 3. Prediction Results
![Commit Prediction Results](docs/screenshots/commit-prediction-results.jpeg)

### 4. Batch Commit Analysis
![Batch Commit Analysis](docs/screenshots/Batch-commit-analysis.jpeg)

### 5. Model Explainability
![Model Explainability](docs/screenshots/Model-explainability.jpeg)

### 6. Model Information
![Model Information](docs/screenshots/Model-information.jpeg)

### 7. CodeBERT Contributions
![CodeBERT Contributions](docs/screenshots/codebert-contribution.jpeg)

### 8. Numerical Feature Explainability
![Numerical Feature Explainability](docs/screenshots/numerical-feature-explainability.jpeg)