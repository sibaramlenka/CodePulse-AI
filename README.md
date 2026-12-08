# 🚀 CodePulse AI

### Intelligent Software Change Risk Prediction Platform

CodePulse AI is a hybrid Machine Learning and Deep Learning platform that estimates the risk of software commits being associated with bug-inducing changes.

It combines Git commit metadata, software change metrics, CodeBERT representations, and XGBoost to identify potentially risky commits.

The platform provides individual commit prediction, batch analysis, repository-level analytics, and explainability through SHAP.

> **Disclaimer:** Predictions are model estimates, not guarantees that a commit contains a bug. They should support, not replace, human code review.

---

## 📌 1. Problem Statement

Software development teams make frequent code changes. Some changes unintentionally introduce defects that may only be discovered during testing or after deployment.

Reviewing every commit with equal priority can consume significant engineering time.

CodePulse AI aims to help developers and reviewers prioritize potentially risky commits by analyzing historical software development data and identifying patterns associated with bug-inducing changes.

## ✨ 2. Key Features

- Individual Git commit risk prediction.
- Git repository commit extraction.
- Numerical Machine Learning using XGBoost.
- CodeBERT-based commit subject representations.
- Hybrid CodeBERT and XGBoost architecture.
- SHAP-based numerical feature explanations.
- CodeBERT contribution analysis.
- Batch commit analysis.
- Repository-level risk summaries.
- FastAPI REST API.
- Interactive Streamlit dashboard.
- MLflow experiment tracking.
- Docker-based application setup.
- Automated testing using Pytest.
- GitHub Actions continuous integration.

---

## 🏗️ 3. System Architecture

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
       Numerical Features   Commit Subject
               |                 |
               v                 v
       Feature Processing      CodeBERT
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

## 🛠️ 4. Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data Processing | NumPy, Pandas |
| Machine Learning | Scikit-learn, XGBoost |
| Deep Learning | PyTorch |
| Language Model | Microsoft CodeBERT |
| Explainable AI | SHAP |
| Backend | FastAPI |
| Frontend | Streamlit |
| Experiment Tracking | MLflow |
| Visualization | Plotly, Matplotlib, Seaborn |
| Dataset Handling | Hugging Face, PyArrow |
| Testing | Pytest |
| Containerization | Docker, Docker Compose |
| Continuous Integration | GitHub Actions |

---

## 📊 5. Dataset

The project uses the publicly available `amazeng-co/git-jit-defects` dataset from Hugging Face.

### Dataset characteristics

| Description | Count |
|---|---:|
| Total commits | 360,463 |
| Repositories | 48 |
| Distinct author identifiers | 18,204 |
| Positive bug-inducing labels | 42,123 |
| Negative labels | 318,340 |
| Positive class proportion | 11.69% |

The dataset contains commit metadata, change statistics, and labels derived from historical bug-inducing commit identification.

### Repository-disjoint data split

The dataset was split by repository to evaluate performance on repositories not seen during training.

| Split | Commits | Repositories |
|---|---:|---:|
| Training | 271,506 | 32 |
| Validation | 48,311 | 8 |
| Testing | 40,646 | 8 |

This approach helps reduce repository overlap between training and evaluation datasets.

---

## 🧠 6. Model Development

Three approaches were evaluated.

### A. Numerical Machine Learning

Traditional Machine Learning models were trained using commit-level numerical features.

Models explored:

- Logistic Regression
- Random Forest
- XGBoost

### B. Deep Learning with CodeBERT

The `microsoft/codebert-base` model was fine-tuned using commit subject text.

It generates a 768-dimensional representation of each commit subject.

### C. Hybrid Model

The hybrid architecture combines:

- 768-dimensional CodeBERT embeddings.
- 13 numerical commit features.
- Total input dimensions: 781.

XGBoost uses this combined representation to estimate commit risk.

Deep Learning is used for textual representation, while XGBoost performs the final hybrid classification.

---

## 📈 7. Model Evaluation Results

The following results were obtained on the held-out test repositories.

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|---:|
| Numerical XGBoost | 0.4048 | 0.8046 | 0.3104 | 0.6577 | 0.4217 |
| CodeBERT | 0.2971 | 0.7349 | 0.2679 | 0.5694 | 0.3643 |
| **Hybrid** | **0.4025** | **0.8093** | **0.3288** | **0.6377** | **0.4339** |

### Key observations

- The hybrid model achieved the highest F1-score among the three approaches.
- The hybrid model achieved the highest ROC-AUC.
- Numerical XGBoost achieved slightly higher PR-AUC and recall.
- The hybrid model achieved higher precision than the other two approaches.

These results indicate that combining textual and numerical representations provides a useful alternative approach, although it does not improve every evaluation metric.

---

## 🔍 8. Explainable AI

CodePulse AI uses SHAP to explain model predictions.

The explanation module identifies numerical features that contribute positively or negatively to the model output.

The hybrid explainer also summarizes contributions from CodeBERT embedding dimensions.

Important interpretation notes:

- SHAP values are expressed in model output units.
- They are not direct probability percentage changes.
- Feature contributions do not establish causation.
- Model explanations should be interpreted alongside the original commit.

---

## 🖥️ 9. Application Modules

The Streamlit dashboard contains six modules:

1. **Overview:** Backend status, model information, and evaluation metrics.
2. **Commit Analysis:** Individual Git commit risk prediction.
3. **Batch Analysis:** Analysis of multiple commits in one request.
4. **Repository Analytics:** Repository-wide risk summaries and highest-risk commits.
5. **Explainability:** Numerical and CodeBERT contribution analysis.
6. **Model Information:** Model architecture, evaluation metrics, and configuration.

---

## ⚙️ 10. MLOps and Engineering

### MLflow

MLflow is used to track model experiments, parameters, evaluation metrics, and model artifacts.

### Docker

Docker and Docker Compose are used to run the FastAPI backend and Streamlit frontend in containers.

### Automated Testing

Pytest is used for automated regression testing.

Latest recorded regression result:

- **31 tests passed**
- **3 warnings**

### GitHub Actions

GitHub Actions runs automated tests on configured repository events, helping identify regressions during development.

---

## 📂 11. Project Structure

```text
CodePulse-AI/
│
├── backend/
│   ├── main.py
│   ├── schemas.py
│   ├── prediction_service.py
│   ├── explanation_service.py
│   ├── batch_prediction_service.py
│   ├── repository_summary_service.py
│   └── logger.py
│
├── frontend/
│   ├── app.py
│   ├── config.py
│   ├── components/
│   ├── pages/
│   └── services/
│
├── src/
│   ├── data processing scripts
│   ├── feature engineering scripts
│   ├── model training scripts
│   ├── evaluation scripts
│   └── explainability scripts
│
├── data/
├── models/
├── reports/
├── tests/
├── docs/
│   └── screenshots/
│
├── .github/
│   └── workflows/
│
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
├── requirements-dev.txt
├── pytest.ini
└── README.md
```

---

## 🚀 12. Installation and Execution

### Prerequisites

- Python 3.11
- Git
- Docker Desktop (for containerized execution)
- Compatible PyTorch CPU or CUDA environment

### Clone the repository

```bash
git clone https://github.com/sibaramlenka/CodePulse-AI.git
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

Install a compatible PyTorch build separately using the official installation selector:

https://pytorch.org/get-started/locally/

The correct installation command depends on your operating system and CPU/CUDA environment.

### Start the FastAPI backend

```powershell
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Backend URL:

http://127.0.0.1:8000

Interactive API documentation:

http://127.0.0.1:8000/docs

### Start the Streamlit frontend

Open another terminal, activate the virtual environment, and execute:

```powershell
python -m streamlit run frontend/app.py
```

The frontend communicates with the FastAPI backend.

> **Important:** Trained model artifacts and required data files must also be available locally. Installing Python dependencies alone does not download the trained project models.

### Run using Docker Compose

From the project root:

```powershell
docker compose up --build
```

Use the configured frontend and backend ports from the Compose configuration.

---

## 🧪 13. Testing

Run the automated test suite:

```powershell
python -m pytest -v
```

The latest recorded full regression run completed with:

- 31 passing tests.
- 3 warnings.

---

## ⚠️ 14. Limitations

- CodeBERT currently processes commit subject text rather than the complete source-code diff.
- Bug-inducing commit labels derived through SZZ-style methods can be noisy.
- The hybrid embedding evaluation has a potential in-sample training embedding bias that requires further investigation.
- Risk classification thresholds are heuristic and have not been validated as operational decision thresholds.
- Predictions are estimates and should not replace human code review.
- The system requires additional evaluation before being used for production decision-making.

---

## 🔮 15. Future Improvements

- Out-of-fold or frozen CodeBERT embeddings for more rigorous hybrid evaluation.
- Full code-diff representation.
- Model drift monitoring.
- Improved model calibration and threshold selection.
- Cloud deployment with appropriate security controls.
- Persistent prediction history.
- Performance optimization for large repositories.
- More extensive real-world validation.

---

## 📸 16. Dashboard Screenshots

The following screenshots demonstrate the CodePulse AI application and its major modules.

### 1. Application Overview

[![CodePulse AI Overview](docs/screenshots/Overview.jpeg)](docs/screenshots/Overview.jpeg)

[Open full-size Overview screenshot](docs/screenshots/Overview.jpeg)

### 2. Commit Risk Analysis

[![Commit Risk Analysis](docs/screenshots/commit-prediction.jpeg)](docs/screenshots/commit-prediction.jpeg)

[Open full-size Commit Analysis screenshot](docs/screenshots/commit-prediction.jpeg)

### 3. Prediction Results

[![Commit Prediction Results](docs/screenshots/commit-prediction-results.jpeg)](docs/screenshots/commit-prediction-results.jpeg)

[Open full-size Prediction Results screenshot](docs/screenshots/commit-prediction-results.jpeg)

### 4. Batch Commit Analysis

[![Batch Commit Analysis](docs/screenshots/Batch-commit-analysis.jpeg)](docs/screenshots/Batch-commit-analysis.jpeg)

[Open full-size Batch Analysis screenshot](docs/screenshots/Batch-commit-analysis.jpeg)

### 5. Model Explainability

[![Model Explainability](docs/screenshots/Model-explainability.jpeg)](docs/screenshots/Model-explainability.jpeg)

[Open full-size Explainability screenshot](docs/screenshots/Model-explainability.jpeg)

### 6. Model Information

[![Model Information](docs/screenshots/Model-information.jpeg)](docs/screenshots/Model-information.jpeg)

[Open full-size Model Information screenshot](docs/screenshots/Model-information.jpeg)

### 7. CodeBERT Contributions

[![CodeBERT Contributions](docs/screenshots/codebert-contribution.jpeg)](docs/screenshots/codebert-contribution.jpeg)

[Open full-size CodeBERT Contributions screenshot](docs/screenshots/codebert-contribution.jpeg)

### 8. Numerical Feature Explainability

[![Numerical Feature Explainability](docs/screenshots/numerical-feature-explainability.jpeg)](docs/screenshots/numerical-feature-explainability.jpeg)

[Open full-size Numerical Feature Explainability screenshot](docs/screenshots/numerical-feature-explainability.jpeg)

---

## 📌 17. Project Status

Implemented components:

- Dataset preprocessing and feature engineering.
- Numerical Machine Learning models.
- Fine-tuned CodeBERT representation model.
- Hybrid CodeBERT-XGBoost model.
- Model comparison and evaluation.
- SHAP explainability.
- MLflow experiment tracking.
- FastAPI backend.
- Streamlit frontend.
- Individual, batch, and repository-level analysis.
- Docker containerization.
- Automated regression tests.
- GitHub Actions CI.

Cloud deployment and further production validation remain future work.

---

**CodePulse AI — Intelligent Software Change Risk Prediction**

Developed as an end-to-end Machine Learning and Deep Learning engineering project.
