# SocioAcad-Net: Multimodal Student At-Risk Prediction Framework

An end-to-end Machine Learning & Deep Learning framework for early detection of student academic attrition through **Digital Behaviour Persona Clustering (DBPC)**, **Temporal Engagement Attention (TEA GRU)**, and **Cluster-Conditioned Stacking Ensembles (CCSE)** with **SHAP Explainability** and interactive educator dashboards.

---

## 🏗️ Architecture & Pipeline Overview

```mermaid
flowchart TD
    subgraph Data Acquisition & Multimodal Consolidation
        OULAD[OULAD Academic + VLE Clickstreams] --> ETL[ETL Consolidation Engine]
        SOCIAL[Social Media & Digital Behaviour Layer] --> ETL
        GRAPH[Peer Study Interaction Graph] --> ETL
    end

    subgraph Feature Engineering & SPSVI
        ETL --> FEAT[Academic & VLE Aggregations]
        ETL --> SENT[VADER Sentiment Polarity & Volatility]
        ETL --> NET[NetworkX Centrality: Degree, Betweenness, PageRank]
        ETL --> SPSVI[Social-Psychological Sentiment & Vulnerability Index]
        ETL --> SEQ[12-Week Longitudinal Sequence Tensors]
    end

    subgraph Modeling & Ensembling
        SENT & NET & SPSVI --> DBPC[DBPC: Digital Behaviour Persona Clustering\nK-Means / GMM / DBSCAN]
        SEQ --> TEA[TEA Module: PyTorch GRU + Self-Attention]
        TEA --> EMB[64-D Temporal Engagement Embeddings]
        FEAT & EMB --> BL[Base Learners: RF, XGBoost, SVM, MLP]
        BL & DBPC --> CCSE[CCSE: Cluster-Conditioned Stacking Ensemble]
    end

    subgraph Explainability & Decision Support
        CCSE --> SHAP[SHAP Feature Attributions]
        CCSE --> ALERT[Early-Warning Alerting Engine\nLead-Time Metric & NL Summaries]
        SHAP & ALERT --> DASH[Streamlit Interactive Dashboard]
    end
```

---

## 📁 Repository Structure

```
capstone/
├── configs/
│   └── config.yaml                     # Hyperparameters, paths, feature weights, seeds
├── data/
│   ├── raw/                            # OULAD academic records and VLE clickstreams
│   ├── synthetic/                      # Social post texts, timestamps, peer graph
│   └── processed/                      # Consolidated master tabular & weekly sequences
├── models/
│   ├── clustering/                     # Persisted DBPC cluster models (dbpc_model.joblib)
│   ├── tea/                            # Trained PyTorch TEA-GRU weights & embeddings
│   └── ensemble/                       # Base learners & cluster-conditioned meta-learners
├── notebooks/
│   └── socioacad_exploratory.ipynb     # Exploratory analysis & visualization notebook
├── reports/
│   ├── ethics_and_consent_report.md    # GDPR/FERPA compliance & ethics governance
│   ├── figures/                        # Generated benchmark, SPSVI, and attention plots
│   └── metrics/                        # ablation_study.csv & validation logs
├── src/
│   ├── ingestion/                      # OULAD loader, social layer generator, ETL
│   ├── features/                       # Preprocessor, VADER analyzer, NetworkX, SPSVI
│   ├── clustering/                     # DBPC K-Means/GMM/DBSCAN & Persona annotator
│   ├── attention/                      # PyTorch GRU + Self-Attention TEA module
│   ├── ensemble/                       # Base learners, CCSE meta-learners, baselines
│   ├── explain/                        # SHAP explainer & natural language alerting
│   ├── dashboard/                      # Interactive Streamlit analytics application
│   └── utils/                          # Logger, evaluation metrics, plot generators
├── tests/
│   ├── test_spsvi.py                   # SPSVI formula unit tests (hand-computed)
│   ├── test_clustering.py              # DBPC clustering tests
│   ├── test_tea_gru.py                 # PyTorch attention shape & gradient tests
│   └── test_ensemble.py                # Base learners & CCSE stacking tests
├── requirements.txt                    # Python dependencies
├── pytest.ini                          # Pytest configuration
└── run_pipeline.py                     # Master pipeline execution script
```

---

## ⚡ Quickstart & Installation

### 1. Environment Setup
```bash
# Clone the repository and navigate to root
cd capstone

# Create and activate Python virtual environment
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Test Suite
```bash
pytest -v
```

### 3. Run the End-to-End Pipeline
Executes data generation, feature engineering, clustering, TEA-GRU training, CCSE stacking, ablation benchmark, and SHAP explainability:
```bash
python run_pipeline.py
```

### 4. Launch the Interactive Dashboard
```bash
streamlit run src/dashboard/app.py
```

---

## 📊 Benchmark & Ablation Study Results

Evaluated on 1,200 students with 80/20 stratified split:

| Model Architecture | Accuracy | Macro-F1 | At-Risk F1 | Precision | Recall | AUC-ROC | AUC-PR | Avg Lead-Time | Early Detection Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Logistic Regression** | 0.8833 | 0.7941 | 0.6585 | 0.8064 | 0.7835 | 0.9407 | 0.8050 | 3.60 wks | 62.8% |
| **2. Decision Tree** | 0.8542 | 0.7348 | 0.5570 | 0.7541 | 0.7203 | 0.8036 | 0.5408 | 3.70 wks | 51.2% |
| **3. Standalone Random Forest** | 0.8875 | 0.7995 | 0.6667 | 0.8157 | 0.7860 | 0.9444 | 0.8190 | 2.95 wks | 62.8% |
| **4. Standalone XGBoost** | 0.8958 | 0.8106 | 0.6835 | 0.8358 | 0.7911 | 0.9384 | 0.8002 | 3.07 wks | 62.8% |
| **5. Plain LSTM (No Attention)** | 0.8458 | 0.5795 | 0.2449 | 0.9209 | 0.5698 | 0.9427 | 0.8129 | 0.00 wks | 14.0% |
| **6. TEA-Only (Auxiliary GRU)** | **0.9042** | **0.8292** | **0.7160** | **0.8469** | **0.8144** | **0.9453** | **0.8190** | 2.56 wks | **67.4%** |
| **7. Conventional Stacking** | 0.8958 | 0.7832 | 0.6269 | 0.8866 | 0.7366 | 0.9435 | 0.8174 | 3.02 wks | 48.8% |
| **8. Full SocioAcad-Net** | 0.8958 | 0.8106 | 0.6835 | 0.8358 | 0.7911 | 0.9352 | 0.8047 | 2.70 wks | 62.8% |

---

## 👥 Digital Behaviour Personas

DBPC identified 4 behavioral archetypes:
1. **Consistent Engager**: High posting regularity, balanced daytime interactions, strong peer centrality, low SPSVI vulnerability.
2. **Crammer**: Bursty engagement, elevated response latency, late submissions, spikes in activity prior to deadlines.
3. **Night Owl**: Circadian activity concentration (> 55% interactions between 23:00 and 05:00), moderate sentiment variance.
4. **Low Digital Footprint**: Isolated peer network graph, minimal LMS/forum posts, passive content consumption.

---

## ⚖️ Ethics, Privacy & Governance
See [ethics_and_consent_report.md](file:///c:/Users/deera/OneDrive/Desktop/capstone/reports/ethics_and_consent_report.md) for full compliance details on GDPR Art. 6/9, FERPA data de-identification, and human-in-the-loop intervention safeguards.
