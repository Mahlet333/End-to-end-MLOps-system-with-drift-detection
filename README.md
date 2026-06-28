# Project 2: End-to-End MLOps System with Drift Detection

A production-grade ML pipeline covering every stage from raw data ingestion
to deployed inference API, with automated distribution shift monitoring
and retraining triggers.

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        DATA LAYER                                    │
│                                                                      │
│  Raw Data → ETL Pipeline → Feature Store → Versioned Dataset        │
│  (S3/local)  (ingestion/)   (processed/)   Registry (data/registry) │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
┌───────────────────────────────▼─────────────────────────────────────┐
│                      TRAINING PIPELINE                               │
│                                                                      │
│  preprocessing/ → training/ → evaluation/ → Model Registry          │
│  (normalize,      (train,      (metrics,     (models/registry/)     │
│   validate,        validate)    benchmark)                           │
│   split)                                                             │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
┌───────────────────────────────▼─────────────────────────────────────┐
│                      DEPLOYMENT LAYER                                │
│                                                                      │
│  ONNX Export → TensorRT Opt → FastAPI → Docker Container            │
│  (models/)     (models/)       (api/)    (docker/)                  │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
┌───────────────────────────────▼─────────────────────────────────────┐
│                   MONITORING & DRIFT DETECTION                       │
│                                                                      │
│  Feature Drift  →  Prediction Drift  →  Performance Drift           │
│  (MMD, KS test)    (output shift)       (label feedback)            │
│       │                  │                      │                   │
│       └──────────────────┴──────────────────────┘                   │
│                           │                                          │
│              Drift Alert → Retraining Trigger → Auto-Retrain        │
│              (alerts/)     (triggers/)          (pipeline/)         │
└─────────────────────────────────────────────────────────────────────┘
```

## What This Project Demonstrates

| Skill | Implementation |
|---|---|
| ETL pipeline | `pipeline/ingestion/` — schema validation, partitioning, versioning |
| Feature engineering | `pipeline/preprocessing/` — per-fold scaling, leakage prevention |
| Model training | `pipeline/training/` — cross-validation, early stopping |
| Model evaluation | `pipeline/evaluation/` — threshold tuning, ROC/PR curves |
| ONNX export | `deployment/` — PyTorch → ONNX → TensorRT optimization |
| FastAPI serving | `deployment/api/` — async inference, batching, health checks |
| Docker | `deployment/docker/` — multi-stage build, env reproducibility |
| Drift detection | `drift/detectors/` — MMD, KS test, PSI, CUSUM |
| Monitoring | `monitoring/` — real-time dashboards, alert routing |
| Retraining triggers | `drift/triggers/` — automated pipeline re-invocation |

## Quick Start

```bash
# Install
pip install -r requirements.txt

# 1. Ingest raw data
python pipeline/ingestion/ingest.py --source data/raw/ --output data/processed/

# 2. Run full training pipeline
python scripts/run_pipeline.py --config configs/pipeline_config.yaml

# 3. Start inference API
uvicorn deployment.api.app:app --host 0.0.0.0 --port 8000

# 4. Start drift monitor (separate terminal)
python drift/monitors/monitor.py --config configs/drift_config.yaml

# 5. Run full test suite
pytest tests/ -v

# Docker (all-in-one)
docker-compose -f deployment/docker/docker-compose.yml up
```

## Key Concepts Explained in Code

- **Why MMD over KS test**: Maximum Mean Discrepancy works on high-dimensional
  feature vectors (embeddings) while KS test is 1D. Both are implemented.
- **Why per-fold feature selection**: prevents information leakage from validation
  data into feature engineering — the exact mistake flagged in the questionnaire.
- **Population Stability Index (PSI)**: standard credit/ML industry metric for
  detecting covariate shift in deployed models.
- **CUSUM**: sequential change-point detection — catches gradual drift earlier
  than threshold-based methods.
