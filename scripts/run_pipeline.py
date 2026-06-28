"""
scripts/run_pipeline.py

Master pipeline orchestration script.
Runs the complete ML pipeline from data → trained model → registry.

Stages:
  1. Data ingestion (ETL)
  2. Feature extraction (embeddings)
  3. Model training (cross-validation ensemble)
  4. Evaluation (metrics + threshold tuning)
  5. Registry (register + auto-promote to staging)
  6. Export (ONNX)

This is what gets triggered by the retraining trigger in the drift monitor.
In production it would be a DAG in Airflow, Prefect, or Kubeflow Pipelines.
Here it runs sequentially as a simple Python script — easy to test locally,
easy to wrap in any orchestrator later.

Usage:
    python scripts/run_pipeline.py --config configs/pipeline_config.yaml
    python scripts/run_pipeline.py --config configs/pipeline_config.yaml --skip_ingestion
"""

import sys
import time
import logging
import argparse
import numpy as np
import pandas as pd
import yaml
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.ingestion.ingest import DataIngestionPipeline
from pipeline.preprocessing.features import FeatureEngineeringPipeline, compute_feature_statistics
from pipeline.training.trainer import EnsembleTrainer
from models.registry.registry import ModelRegistry
from deployment.export import export_to_onnx, validate_onnx

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s"
)
logger = logging.getLogger(__name__)


def load_processed_dataset(processed_dir: str, split: str) -> pd.DataFrame:
    """Load a processed parquet dataset split."""
    split_dir = Path(processed_dir) / split
    if not split_dir.exists():
        raise FileNotFoundError(f"Processed {split} split not found: {split_dir}")

    all_dfs = []
    for parquet_file in split_dir.rglob('*.parquet'):
        all_dfs.append(pd.read_parquet(parquet_file))

    if not all_dfs:
        raise ValueError(f"No parquet files found in {split_dir}")

    return pd.concat(all_dfs, ignore_index=True)


def run_pipeline(config: dict, args) -> dict:
    """
    Execute the full ML pipeline.
    Returns a dict of results from each stage.
    """
    results = {}
    pipeline_start = time.time()

    logger.info("\n" + "=" * 65)
    logger.info("  MLOps Pipeline Starting")
    logger.info(f"  Project: {config['project']['name']}")
    logger.info("=" * 65)

    # ── Stage 1: Data Ingestion ───────────────────────────────────────────
    if not args.skip_ingestion:
        logger.info("\n[Stage 1/6] Data Ingestion")
        logger.info("-" * 40)

        if not args.source_dir:
            logger.warning("No --source_dir provided. Skipping ingestion.")
        else:
            ingestion = DataIngestionPipeline(config)
            dataset_version = ingestion.run(
                source_dir=args.source_dir,
                output_dir=config['data']['processed_dir'],
            )
            results['dataset_version'] = dataset_version.version
            logger.info(f"✓ Ingestion complete: {dataset_version.version}")
    else:
        logger.info("[Stage 1/6] Skipping ingestion (--skip_ingestion)")
        results['dataset_version'] = 'existing'

    # ── Stage 2: Feature Extraction ───────────────────────────────────────
    logger.info("\n[Stage 2/6] Feature Extraction")
    logger.info("-" * 40)

    feature_pipeline = FeatureEngineeringPipeline(config)

    # Load train + test DataFrames
    try:
        train_df = load_processed_dataset(config['data']['processed_dir'], 'train')
        test_df  = load_processed_dataset(config['data']['processed_dir'], 'test')
        logger.info(f"Loaded {len(train_df)} train, {len(test_df)} test samples")
    except FileNotFoundError as e:
        logger.error(f"Dataset not found: {e}")
        logger.error("Run ingestion first or provide --source_dir")
        sys.exit(1)

    # Extract embeddings (cached)
    cache_dir = Path(config['data']['processed_dir']) / 'embeddings'
    X_train = feature_pipeline.extract_all_embeddings(train_df, str(cache_dir / 'train'))
    X_test  = feature_pipeline.extract_all_embeddings(test_df,  str(cache_dir / 'test'))
    y_train = train_df['label'].values
    y_test  = test_df['label'].values

    logger.info(f"✓ Embeddings: train={X_train.shape}, test={X_test.shape}")

    # Save reference embeddings for drift monitoring
    ref_path = Path('data/registry/reference_embeddings.npy')
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    # Use a random sample of training embeddings as reference
    rng = np.random.default_rng(42)
    n_ref = min(config['drift']['reference']['n_samples'], len(X_train))
    ref_idx = rng.choice(len(X_train), n_ref, replace=False)
    np.save(str(ref_path), X_train[ref_idx])
    logger.info(f"✓ Reference embeddings saved for drift monitoring ({n_ref} samples)")

    results['n_train'] = len(X_train)
    results['n_test']  = len(X_test)

    # ── Stage 3: Model Training ───────────────────────────────────────────
    logger.info("\n[Stage 3/6] Ensemble Training (Cross-Validation)")
    logger.info("-" * 40)

    model_id = f"{config['project']['name']}-ensemble"
    trainer  = EnsembleTrainer(
        config,
        artifact_dir=config['registry']['artifact_dir'],
    )
    training_result = trainer.train(
        X=X_train,
        y=y_train,
        feature_pipeline=feature_pipeline,
        model_id=model_id,
    )
    results['training_result'] = training_result
    logger.info(
        f"✓ Training complete: ROC-AUC={training_result.mean_metrics['roc_auc']:.4f} "
        f"(±{training_result.std_metrics['roc_auc']:.4f})"
    )

    # ── Stage 4: Test Set Evaluation ─────────────────────────────────────
    logger.info("\n[Stage 4/6] Test Set Evaluation")
    logger.info("-" * 40)

    # Load best fold's model and selector for test evaluation
    from pipeline.preprocessing.features import AntiLeakageFeatureSelector
    from pipeline.training.trainer import compute_metrics
    import joblib

    best_fold     = training_result.best_fold
    artifact_dir  = Path(training_result.artifact_dir)
    best_model    = joblib.load(artifact_dir / f'fold_{best_fold}' / 'model.pkl')
    best_selector = AntiLeakageFeatureSelector.load(
        str(artifact_dir / f'fold_{best_fold}' / f'selector_fold{best_fold}.pkl')
    )
    best_threshold = training_result.fold_results[best_fold].best_threshold

    X_test_sel = best_selector.transform(X_test)
    y_test_proba = best_model.predict_proba(X_test_sel)[:, 1]
    test_metrics = compute_metrics(y_test, y_test_proba, threshold=best_threshold)

    logger.info("Test Set Metrics:")
    for k, v in test_metrics.items():
        logger.info(f"  {k:<20}: {v:.4f}")

    results['test_metrics'] = test_metrics

    # ── Stage 5: Model Registry ───────────────────────────────────────────
    logger.info("\n[Stage 5/6] Model Registry")
    logger.info("-" * 40)

    registry = ModelRegistry(
        config['registry']['db_url'],
        config['registry']['artifact_dir'],
    )
    model_version = registry.register(
        training_result,
        dataset_version=results.get('dataset_version', 'unknown'),
        tags={'pipeline_run': str(int(time.time()))},
    )
    logger.info(f"✓ Registered: {model_version.model_id} {model_version.version}")

    # Auto-promote to staging if thresholds pass
    promoted = registry.promote(
        model_version.model_id,
        model_version.version,
        to_stage='staging',
        promotion_thresholds=config['evaluation']['promotion_thresholds'],
    )

    if promoted:
        logger.info(f"✓ Promoted to staging")

        # Auto-promote to production if test metrics pass
        prod_thresholds = {
            k: v * 0.98   # allow 2% degradation on test vs val
            for k, v in config['evaluation']['promotion_thresholds'].items()
        }
        if all(test_metrics.get(k, 0) >= v for k, v in prod_thresholds.items()):
            registry.promote(
                model_version.model_id, model_version.version,
                to_stage='production',
            )
            logger.info(f"✓ Auto-promoted to production")
        else:
            logger.info(
                "Test metrics below production threshold — "
                "manual promotion required"
            )
    else:
        logger.warning("Model did not pass staging promotion thresholds")

    registry.print_status(model_id=model_id)
    results['model_version'] = model_version.version

    # ── Stage 6: ONNX Export ──────────────────────────────────────────────
    logger.info("\n[Stage 6/6] ONNX Export")
    logger.info("-" * 40)

    onnx_path = f"models/serving/{model_id}_{model_version.version}.onnx"
    export_to_onnx(
        backbone_name=config['features']['backbone'],
        output_path=onnx_path,
    )
    valid = validate_onnx(onnx_path, backbone_name=config['features']['backbone'])
    if valid:
        logger.info(f"✓ ONNX exported and validated: {onnx_path}")
    else:
        logger.warning("ONNX validation failed — check numerical differences")

    results['onnx_path'] = onnx_path

    # ── Summary ───────────────────────────────────────────────────────────
    total_time = time.time() - pipeline_start
    logger.info("\n" + "=" * 65)
    logger.info(f"  Pipeline Complete in {total_time:.0f}s")
    logger.info(f"  Model version: {model_version.version}")
    logger.info(f"  Test ROC-AUC:  {test_metrics['roc_auc']:.4f}")
    logger.info(f"  Test F1:       {test_metrics['f1']:.4f}")
    logger.info(f"  ONNX:          {onnx_path}")
    logger.info("=" * 65 + "\n")

    return results


def main():
    parser = argparse.ArgumentParser(description='Run MLOps pipeline')
    parser.add_argument('--config',           default='configs/pipeline_config.yaml')
    parser.add_argument('--source_dir',       default=None, help='Raw data source directory')
    parser.add_argument('--skip_ingestion',   action='store_true')
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    run_pipeline(config, args)


if __name__ == '__main__':
    main()
