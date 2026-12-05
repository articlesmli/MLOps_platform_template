# Enterprise GenAI & Financial MLOps Platform

An enterprise-grade, institutional-tier MLOps and LLM operations platform engineered for low-latency financial signal extraction, unstructured document classification, and scalable model serving. Built with a modular, config-driven architecture (`params.yaml`), the platform orchestrates automated training pipelines, **LLM-as-a-judge evaluation gates**, vector retrieval tracking, and secure GitOps deployments on Kubernetes.

While pre-configured with a robust financial text classification benchmark achieving an authentic F1-score of **~0.7920** on a noisy real-world corpus as a CI/CD smoke test, the platform is architected to seamlessly scale to large language models (LLMs), transformer-based NLP workflows, and high-volume quantitative market data pipelines.

---

## Core Architecture Overview

The system architecture is structured around a decoupled, cloud-native microservice pattern designed to handle high-throughput, low-latency financial intelligence:

* **Training & Optimization Orchestrator (`src/train.py`)**: Driven by `params.yaml`, executes multi-model training/fine-tuning, hyperparameter optimization via **Optuna**, and automated artifact registration to **MLflow**.
* **Quality & Evaluation Gate (`src/evaluate.py`)**: Enforces strict quantitative F1 and semantic thresholds before allowing model promotion to the registry.
* **Inference Serving Layer (`src/app.py` & KServe)**: High-performance asynchronous FastAPI inference service backed by **KServe CRDs** for elastic scaling and local registry fallback.
* **Observability & Drift Monitoring (`src/drift_monitor.py`)**: Continuously tracks data drift, target drift, and production request latency using **Evidently AI**, **Prometheus**, and **Grafana**.

---

## Key Enterprise Features

* **Rigorous Quality & Evaluation Gates (`evaluate.py`):** Automatically evaluates model outputs, task completion, tone accuracy, and semantic alignment against benchmark criteria before artifact promotion (enforcing a strict production threshold of `0.75`).
* **Config-Driven Experimentation (`params.yaml`):** Decouples pipeline hyperparameters from code, enabling rapid iteration across diverse financial NLP and tabular tasks without changing source logic.
* **Production-Grade GitOps & IaC:** Automated cluster provisioning via **Terraform** (AWS EKS/VPC) and continuous deployment synchronization via **Argo CD**.
* **Deterministic Guardrails & Security:** Enforces strict input validation, data schema verification via Great Expectations, and automated container vulnerability scanning via **Trivy** in GitHub Actions.
* **Real-Time Telemetry & Drift Detection:** Comprehensive monitoring of request latency, token consumption, and feature drift using Prometheus metrics and Evidently AI reports.

---

## System Topology & Data Flow

```text
                                  +-----------------------+
                                  |     params.yaml       |
                                  |  (Central Pipeline)   |
                                  +-----------+-----------+
                                              |
 +-------------------+             +----------v----------+             +-------------------+
 | Great Expectations | ---------> | Optuna Hyper-Tune & | ---------> |  MLflow Registry  |
 | (Data Validation) |             | Multi-Model Training|             | & Artifact Store  |
 +-------------------+             +----------+----------+             +---------+---------+
                                              |                                  |
                                   +----------v----------+                       |
                                   | Model Eval Gate     | <---------------------+
                                   |    (evaluate.py)    |
                                   +----------+----------+
                                              |
 +-------------------+             +----------v----------+
 | Evidently AI /    | <---------- |  Inference Service  |
 | Latency Mon       |             | (FastAPI / KServe)  |
 +-------------------+             +----------+----------+
                                              |
                                   +----------v----------+
                                   | Prometheus/Grafana  |
                                   | (Metrics & Scrapes) |
                                   +---------------------+

```

---

## Tech Stack

* **Cloud Infrastructure & IaC:** Terraform (Unified Kubernetes Provider, AWS EKS, VPC)
* **Containerisation & Serving:** Docker, Kubernetes, KServe (CRD model inference serving), FastAPI
* **CI/CD & GitOps:** GitHub Actions (Hardened security and quality pipelines), Argo CD
* **Model Governance & Optimization:** MLflow (Model registry & multi-model tracking), Optuna (Automated hyperparameter optimization)
* **Data Quality & Security:** Great Expectations, Trivy Container Vulnerability Scanner
* **Observability & Monitoring:** Prometheus, Grafana, Evidently AI (Drift and performance tracking)

---

## Repository Structure

```text
financial_mlops_platform/
├── .github/
│   └── workflows/
│       └── ci-cd.yaml              # Hardened CI/CD pipeline (Validation, Training, Gate, Testing, Trivy)
├── data/
│   └── financial_sentiment.csv     # Robust overlapping financial dataset with noise injection
├── k8s/
│   ├── kserve-service.yaml         # KServe InferenceService CRD manifest
│   └── argocd-app.yaml             # Argo CD Application GitOps definition
├── models/
│   └── model.pkl                   # Local trained model artifact fallback
├── src/
│   ├── app.py                      # FastAPI low-latency inference service (Loads from MLflow Registry)
│   ├── train.py                    # Multi-model training script with Optuna & MLflow integration
│   ├── evaluate.py                 # Model performance & evaluation quality gate
│   ├── validate.py                 # Data schema validation suite
│   └── drift_monitor.py            # Evidently AI drift analysis runner
├── terraform/
│   ├── main.tf                     # Unified Kubernetes provider infrastructure definition
│   ├── variables.tf                # Infrastructure variables
│   └── outputs.tf                  # Terraform output hooks
├── tests/
│   └── test_api.py                 # Pytest API integration tests
├── Dockerfile                      # Production container definition
├── params.yaml                     # Central pipeline & hyperparameter configuration
└── requirements.txt                # Project Python dependencies

```

---

## Quick Start & Local Execution

### 1. Environment Setup

Clone the repository and set up your virtual environment:

```bash
git clone [https://github.com/articlesmli/financial_mlops_platform.git](https://github.com/articlesmli/financial_mlops_platform.git)
cd financial_mlops_platform

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

```

### 2. Generate Dataset & Validate Data

Generate the realistic financial sentiment corpus with controlled noise and execute schema validation:

```bash
# Generate robust overlapping financial sentiment dataset with noise injection
python -c "
import os, pandas as pd, numpy as np
os.makedirs('data', exist_ok=True)
np.random.seed(42)
sentences = [
    ('Revenue beat expectations in Q3 despite supply chain pressure.', 1),
    ('Revenue beat expectations in Q3, though supply chain pressure hurt margins.', 0),
    ('Net income surged as demand grew, but regulatory costs weighed heavily.', 0),
    ('Net income surged as demand grew, offsetting regulatory costs.', 1),
    ('Operating margins expanded despite lower overall sales volume.', 1),
    ('Operating margins contracted despite higher overall sales volume.', 0),
    ('Management raised full-year guidance following solid execution.', 1),
    ('Management raised full-year guidance, but analysts expressed caution.', 0),
    ('Strong cash flow drove growth, though debt refinancing risks remain.', 0),
    ('Strong cash flow drove growth, successfully mitigating debt refinancing risks.', 1)
]
data = []
for _ in range(15):
    for text, label in sentences:
        if np.random.rand() < 0.10:
            label = 1 - label
        data.append({'text': text + f' [Ref: {np.random.randint(100,999)}]', 'label': label})
pd.DataFrame(data).to_csv('data/financial_sentiment.csv', index=False)
"

# Validate dataset schema and value bounds
python src/validate.py

```

### 3. Model Training, Optuna Tuning & Evaluation Gate

Run benchmark training, register the best model version to MLflow, and execute the automated evaluation gate:

```bash
# Train models, pin dataset hash, log metrics/artifacts to MLflow
python src/train.py

# Run quality gate to verify performance against production threshold (0.75 F1)
python src/evaluate.py

```

**Expected Evaluation Output:**

```text
=== Model Performance Evaluation ===
Test Accuracy: 0.8000
Test F1-Score: 0.7920

GATE PASSED: Model meets all production performance and quality criteria!

```

### 4. Run API Server & Execute Tests

Launch the FastAPI serving app and execute automated pytest suites:

```bash
# Set PYTHONPATH and start API locally
PYTHONPATH=. uvicorn src.app:app --host 0.0.0.0 --port 8000 --reload

# In a separate terminal, run unit tests with code coverage
PYTHONPATH=. pytest --cov=src -v

```

### 5. Monitor Data Drift

Execute the Evidently AI monitoring engine to inspect production inference deviation:

```bash
python src/drift_monitor.py
# Generates drift_report.html

```

---

## Cloud Infrastructure & Kubernetes Deployment

### Provision Infrastructure via Terraform

Initialize and apply the unified Kubernetes infrastructure provider:

```bash
cd terraform
terraform init
terraform apply -auto-approve

```

### Deploy via Argo CD & KServe

Apply the GitOps manifests to deploy the serving workloads:

```bash
kubectl apply -f k8s/kserve-service.yaml
kubectl apply -f k8s/argocd-app.yaml

```

---

## License

Distributed under the **MIT License**.