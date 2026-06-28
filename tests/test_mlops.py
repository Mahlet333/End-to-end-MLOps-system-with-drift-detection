"""
tests/test_mlops.py

Test suite for the MLOps pipeline.
Covers: ingestion, feature engineering, drift detectors, registry, API.

Run with: pytest tests/test_mlops.py -v
"""

import json
import time
import tempfile
import os
import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from unittest.mock import patch, MagicMock


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_df():
    """Minimal DataFrame mimicking ingested dataset."""
    np.random.seed(42)
    n = 100
    return pd.DataFrame({
        'image_path':   [f'/tmp/img_{i}.png' for i in range(n)],
        'mask_path':    [None] * n,
        'label':        np.random.randint(0, 2, n),
        'defect_type':  np.random.choice(['broken', 'good', 'contamination'], n),
        'category':     np.random.choice(['bottle', 'cable'], n),
        'split':        np.random.choice(['train', 'val', 'test'], n),
        'is_synthetic': [False] * n,
        'source_json':  ['/tmp/test.json'] * n,
    })


@pytest.fixture
def sample_embeddings():
    """Random embedding matrix [N, 128]."""
    np.random.seed(42)
    return np.random.randn(200, 128).astype(np.float32)


@pytest.fixture
def sample_labels():
    np.random.seed(42)
    return np.random.randint(0, 2, 200)


@pytest.fixture
def reference_embeddings():
    """Reference distribution for drift tests."""
    np.random.seed(0)
    return np.random.randn(500, 128).astype(np.float32)


@pytest.fixture
def minimal_config():
    return {
        'project': {'name': 'test-project', 'version': '1.0.0', 'description': 'test'},
        'data': {
            'raw_dir': '/tmp/raw', 'processed_dir': '/tmp/processed',
            'registry_dir': '/tmp/registry',
            'schema': {
                'required_columns': ['image_path', 'label', 'category', 'split'],
                'image_size': [224, 224], 'channels': 3,
                'label_column': 'label', 'feature_columns': ['embedding'],
            },
            'splits': {'train': 0.7, 'val': 0.15, 'test': 0.15,
                       'stratify_by': ['label', 'category'], 'seed': 42},
            'versioning': {'enabled': True, 'format': '{name}_v{version}_{timestamp}',
                           'store_checksums': True},
        },
        'features': {
            'backbone': 'efficientnet_b0', 'embedding_dim': 1280, 'pool': 'avg',
            'selection': {
                'enabled': True,
                'methods': [
                    {'name': 'anova_f', 'k_best': 64},
                    {'name': 'rfe', 'n_features': 32, 'estimator': 'random_forest'},
                ],
            },
        },
        'model': {
            'type': 'ensemble',
            'members': [
                {'name': 'random_forest', 'params': {'n_estimators': 10, 'max_depth': 3}},
            ],
            'ensemble': {'strategy': 'soft_voting', 'calibration': 'isotonic'},
            'cross_validation': {'n_folds': 3, 'strategy': 'stratified_k_fold',
                                 'shuffle': True, 'seed': 42},
        },
        'training': {
            'early_stopping': {'enabled': False, 'metric': 'val_roc_auc',
                               'patience': 5, 'min_delta': 0.001},
            'threshold_tuning': {'enabled': True, 'metric': 'f1',
                                 'search_range': [0.1, 0.9], 'n_steps': 20},
        },
        'evaluation': {
            'primary_metric': 'roc_auc',
            'report_metrics': ['roc_auc', 'f1', 'precision', 'recall'],
            'promotion_thresholds': {'roc_auc': 0.50, 'f1': 0.30},
        },
        'registry': {
            'db_url': 'sqlite:///:memory:',
            'artifact_dir': '/tmp/artifacts',
            'stages': ['development', 'staging', 'production'],
            'max_versions_per_stage': 3,
        },
        'deployment': {
            'api': {'host': '0.0.0.0', 'port': 8000, 'workers': 1,
                    'max_batch_size': 4, 'request_timeout_s': 5.0,
                    'enable_metrics': False},
            'onnx': {'enabled': True, 'opset': 17, 'optimize': False},
            'serving': {'model_stage': 'production', 'fallback_stage': 'staging'},
        },
        'drift': {
            'reference': {'source': 'training', 'n_samples': 100},
            'detection_window': {'n_samples': 50, 'stride': 10},
            'detectors': {
                'mmd': {'enabled': True, 'kernel': 'rbf', 'p_threshold': 0.05,
                        'n_permutations': 20, 'window_size': 50},
                'ks':  {'enabled': True, 'p_threshold': 0.01, 'correction': 'bonferroni',
                        'window_size': 50},
                'psi': {'enabled': True, 'n_bins': 5, 'window_size': 50,
                        'threshold': {'no_shift': 0.1, 'minor_shift': 0.2, 'major_shift': 0.25}},
                'cusum': {'enabled': True, 'target_mean': 0.0, 'std_multiplier': 1.0,
                          'threshold': 5.0, 'window_size': 20},
                'prediction': {'enabled': True, 'method': 'chi_square',
                               'p_threshold': 0.05, 'window_size': 100},
            },
            'alerts': {
                'channels': [{'type': 'log', 'level': 'WARNING'}],
                'cooldown_minutes': 0,
            },
            'triggers': {
                'auto_retrain': {
                    'enabled': False,
                    'conditions': [{'detector': 'mmd', 'severity': 'major'}],
                    'min_new_samples': 10,
                    'max_retrain_frequency_hours': 0,
                },
                'pipeline_script': 'scripts/run_pipeline.py',
                'config': 'configs/pipeline_config.yaml',
                'min_new_samples': 10,
                'max_frequency_hours': 0,
            },
        },
        'monitoring': {
            'prometheus': {'enabled': False, 'port': 9090},
            'metrics': [],
            'log_predictions': True,
            'prediction_log_path': '/tmp/predictions.jsonl',
            'sample_rate': 1.0,
        },
    }


# ─── Ingestion Tests ──────────────────────────────────────────────────────────

class TestDataIngestion:
    def test_schema_validator_valid(self, sample_df, minimal_config):
        from pipeline.ingestion.ingest import SchemaValidator, DataSchema
        schema = DataSchema.from_config(minimal_config)
        validator = SchemaValidator(schema)
        violations = validator.validate(sample_df)
        assert violations == [], f"Unexpected violations: {violations}"

    def test_schema_validator_missing_column(self, sample_df, minimal_config):
        from pipeline.ingestion.ingest import SchemaValidator, DataSchema
        schema = DataSchema.from_config(minimal_config)
        validator = SchemaValidator(schema)
        bad_df = sample_df.drop(columns=['label'])
        violations = validator.validate(bad_df)
        assert any('label' in v for v in violations)

    def test_schema_validator_invalid_labels(self, sample_df, minimal_config):
        from pipeline.ingestion.ingest import SchemaValidator, DataSchema
        schema = DataSchema.from_config(minimal_config)
        validator = SchemaValidator(schema)
        bad_df = sample_df.copy()
        bad_df.loc[0, 'label'] = 99  # invalid label
        violations = validator.validate(bad_df)
        assert any('Invalid label' in v or 'label' in v.lower() for v in violations)

    def test_schema_validator_null_values(self, sample_df, minimal_config):
        from pipeline.ingestion.ingest import SchemaValidator, DataSchema
        schema = DataSchema.from_config(minimal_config)
        validator = SchemaValidator(schema)
        bad_df = sample_df.copy()
        bad_df.loc[0, 'image_path'] = None
        violations = validator.validate(bad_df)
        assert any('null' in v.lower() for v in violations)

    def test_stratified_split(self, sample_df, minimal_config):
        from pipeline.ingestion.ingest import DataIngestionPipeline
        pipeline = DataIngestionPipeline(minimal_config)
        df_split = pipeline._stratified_split(sample_df.copy())
        assert set(df_split['split'].unique()).issubset({'train', 'val', 'test'})
        # All splits should have some samples
        for split in ['train', 'val', 'test']:
            assert len(df_split[df_split['split'] == split]) > 0

    def test_deduplication(self, sample_df, minimal_config):
        from pipeline.ingestion.ingest import DataIngestionPipeline
        pipeline = DataIngestionPipeline(minimal_config)
        # Add duplicates
        dup_df = pd.concat([sample_df, sample_df.head(10)], ignore_index=True)
        df_clean, _ = pipeline.transform(dup_df)
        assert len(df_clean) == len(sample_df)


# ─── Feature Engineering Tests ────────────────────────────────────────────────

class TestFeatureEngineering:
    def test_anti_leakage_selector_fit_transform(self, sample_embeddings, sample_labels):
        from pipeline.preprocessing.features import AntiLeakageFeatureSelector
        sel = AntiLeakageFeatureSelector(k_anova=64, k_final=32)
        sel.fit(sample_embeddings, sample_labels)
        X_out = sel.transform(sample_embeddings)
        assert X_out.shape[1] == 32
        assert X_out.shape[0] == len(sample_embeddings)

    def test_no_fit_on_val_data(self, sample_embeddings, sample_labels):
        """Verify that transform() doesn't modify the selector's state."""
        from pipeline.preprocessing.features import AntiLeakageFeatureSelector
        train_idx = np.arange(150)
        val_idx   = np.arange(150, 200)

        sel = AntiLeakageFeatureSelector(k_anova=32, k_final=16)
        sel.fit(sample_embeddings[train_idx], sample_labels[train_idx])

        # Record selected indices before transform
        before_indices = sel.selected_indices_.copy()

        # Transform val data
        _ = sel.transform(sample_embeddings[val_idx])

        # Indices must be identical — selector was NOT re-fit on val
        np.testing.assert_array_equal(
            sel.selected_indices_, before_indices,
            err_msg="Selector state changed after transform() — potential data leakage!"
        )

    def test_selector_save_load(self, sample_embeddings, sample_labels):
        from pipeline.preprocessing.features import AntiLeakageFeatureSelector
        sel = AntiLeakageFeatureSelector(k_anova=32, k_final=16)
        sel.fit(sample_embeddings, sample_labels)

        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
            path = f.name
        try:
            sel.save(path)
            loaded = AntiLeakageFeatureSelector.load(path)
            out_original = sel.transform(sample_embeddings[:10])
            out_loaded   = loaded.transform(sample_embeddings[:10])
            np.testing.assert_allclose(out_original, out_loaded, atol=1e-6)
        finally:
            os.unlink(path)


# ─── Drift Detector Tests ─────────────────────────────────────────────────────

class TestDriftDetectors:

    def test_mmd_no_drift(self, reference_embeddings):
        from drift.detectors.detectors import MMDDriftDetector
        np.random.seed(42)
        detector = MMDDriftDetector(p_threshold=0.05, n_permutations=50)
        detector.fit(reference_embeddings)
        # Test data from same distribution
        test_data = np.random.randn(100, 128).astype(np.float32)
        result = detector.test(test_data)
        assert result.detector == 'mmd'
        assert result.statistic >= 0
        # Note: p-value is stochastic, so we just check types
        assert 0 <= result.p_value <= 1

    def test_mmd_with_drift(self, reference_embeddings):
        from drift.detectors.detectors import MMDDriftDetector
        detector = MMDDriftDetector(p_threshold=0.05, n_permutations=50)
        detector.fit(reference_embeddings)
        # Strongly shifted test data (mean shifted by 3 std)
        shifted = np.random.randn(100, 128).astype(np.float32) + 3.0
        result = detector.test(shifted)
        assert result.drift_detected, "MMD should detect large distribution shift"

    def test_ks_no_drift(self, reference_embeddings):
        from drift.detectors.detectors import KSDriftDetector
        detector = KSDriftDetector(p_threshold=0.01)
        detector.fit(reference_embeddings)
        test_data = np.random.randn(100, 128).astype(np.float32)
        result = detector.test(test_data)
        assert result.detector == 'ks'
        assert 'n_drifted_features' in result.details

    def test_ks_with_drift(self, reference_embeddings):
        from drift.detectors.detectors import KSDriftDetector
        detector = KSDriftDetector(p_threshold=0.01, correction='bonferroni')
        detector.fit(reference_embeddings)
        shifted = np.random.randn(100, 128).astype(np.float32) + 5.0
        result = detector.test(shifted)
        assert result.drift_detected

    def test_psi_no_drift(self, reference_embeddings):
        from drift.detectors.detectors import PSIDriftDetector
        detector = PSIDriftDetector(n_bins=5)
        detector.fit(reference_embeddings)
        test_data = np.random.randn(100, 128).astype(np.float32)
        result = detector.test(test_data)
        assert result.detector == 'psi'
        assert result.statistic >= 0

    def test_psi_major_drift(self, reference_embeddings):
        from drift.detectors.detectors import PSIDriftDetector
        detector = PSIDriftDetector(n_bins=5, minor_shift_threshold=0.2)
        detector.fit(reference_embeddings)
        # Extreme shift
        shifted = np.random.exponential(2.0, size=(100, 128)).astype(np.float32)
        result = detector.test(shifted)
        assert result.drift_detected

    def test_cusum_no_drift(self):
        from drift.detectors.detectors import CUSUMDriftDetector
        ref = np.random.randn(200, 128).astype(np.float32)
        detector = CUSUMDriftDetector(threshold=5.0)
        detector.fit(ref)
        test = np.random.randn(50, 128).astype(np.float32)
        result = detector.test(test)
        assert result.detector == 'cusum'

    def test_cusum_gradual_drift(self):
        from drift.detectors.detectors import CUSUMDriftDetector
        ref = np.zeros((200, 1), dtype=np.float32)
        detector = CUSUMDriftDetector(threshold=3.0)
        detector.fit(ref)
        # Gradual positive shift — CUSUM should accumulate and trigger
        any_detected = False
        for step in range(100):
            val = float(step * 0.1)  # increasing drift
            result = detector.update(val)
            if result.drift_detected:
                any_detected = True
                break
        assert any_detected, "CUSUM should detect gradual positive drift"

    def test_prediction_drift(self):
        from drift.detectors.detectors import PredictionDriftDetector
        np.random.seed(42)
        ref_preds = np.random.beta(2, 5, 200)   # low probability predictions
        detector = PredictionDriftDetector(p_threshold=0.05)
        detector.fit(ref_preds)
        # Test: predictions now clustered near 1.0 (model now predicts defect for everything)
        shifted_preds = np.random.beta(8, 2, 100)
        result = detector.test(shifted_preds)
        assert result.detector == 'prediction_drift'
        assert result.drift_detected

    def test_drift_suite_no_drift(self, reference_embeddings, minimal_config):
        from drift.detectors.detectors import DriftDetectionSuite
        suite = DriftDetectionSuite(minimal_config)
        ref_preds = np.random.beta(2, 5, len(reference_embeddings))
        suite.fit(reference_embeddings, ref_preds)
        # Same distribution
        test_emb  = np.random.randn(50, 128).astype(np.float32)
        test_pred = np.random.beta(2, 5, 50)
        result = suite.test(test_emb, test_pred)
        assert len(result.results) > 0
        assert isinstance(result.any_drift_detected, bool)


# ─── Model Registry Tests ─────────────────────────────────────────────────────

class TestModelRegistry:
    def _make_mock_training_result(self, tmpdir):
        """Create a minimal TrainingResult-like object for registry tests."""
        from pipeline.training.trainer import TrainingResult, FoldResult
        art_dir = str(tmpdir)
        return TrainingResult(
            model_id='test-ensemble',
            timestamp=time.time(),
            n_folds=2,
            fold_results=[
                FoldResult(0, 80, 20, 0.92, 0.88, 0.85, 0.87, 0.83, 0.86, 0.70, 0.5,
                           art_dir, art_dir, 5.0),
                FoldResult(1, 80, 20, 0.90, 0.86, 0.83, 0.85, 0.81, 0.84, 0.68, 0.5,
                           art_dir, art_dir, 5.0),
            ],
            mean_metrics={'roc_auc': 0.91, 'pr_auc': 0.87, 'f1': 0.84,
                          'precision': 0.86, 'recall': 0.82, 'accuracy': 0.85, 'mcc': 0.69},
            std_metrics={'roc_auc': 0.01, 'pr_auc': 0.01, 'f1': 0.01,
                         'precision': 0.01, 'recall': 0.01, 'accuracy': 0.01, 'mcc': 0.01},
            best_fold=0,
            config={},
            artifact_dir=art_dir,
        )

    def test_register_model(self, tmp_path, minimal_config):
        from models.registry.registry import ModelRegistry
        registry = ModelRegistry(
            minimal_config['registry']['db_url'],
            str(tmp_path / 'artifacts'),
        )
        result = self._make_mock_training_result(tmp_path)
        version = registry.register(result, dataset_version='v001')
        assert version.model_id == 'test-ensemble'
        assert version.stage == 'development'
        assert version.roc_auc > 0.9

    def test_promote_to_staging(self, tmp_path, minimal_config):
        from models.registry.registry import ModelRegistry
        registry = ModelRegistry(
            minimal_config['registry']['db_url'],
            str(tmp_path / 'artifacts'),
        )
        result  = self._make_mock_training_result(tmp_path)
        version = registry.register(result)
        promoted = registry.promote(
            version.model_id, version.version, to_stage='staging',
            promotion_thresholds={'roc_auc': 0.50, 'f1': 0.30},
        )
        assert promoted

    def test_promotion_blocked_by_threshold(self, tmp_path, minimal_config):
        from models.registry.registry import ModelRegistry
        registry = ModelRegistry(
            minimal_config['registry']['db_url'],
            str(tmp_path / 'artifacts'),
        )
        result  = self._make_mock_training_result(tmp_path)
        version = registry.register(result)
        promoted = registry.promote(
            version.model_id, version.version, to_stage='staging',
            promotion_thresholds={'roc_auc': 0.99},  # impossibly high
        )
        assert not promoted

    def test_production_promotion_archives_previous(self, tmp_path, minimal_config):
        from models.registry.registry import ModelRegistry
        registry = ModelRegistry(
            minimal_config['registry']['db_url'],
            str(tmp_path / 'artifacts'),
        )
        # Register and promote two models to production
        r1 = self._make_mock_training_result(tmp_path)
        v1 = registry.register(r1)
        registry.promote(v1.model_id, v1.version, 'staging')
        registry.promote(v1.model_id, v1.version, 'production')

        r2 = self._make_mock_training_result(tmp_path)
        v2 = registry.register(r2)
        registry.promote(v2.model_id, v2.version, 'staging')
        registry.promote(v2.model_id, v2.version, 'production')

        # v1 should now be archived
        v1_retrieved = registry.get_version(v1.model_id, v1.version)
        assert v1_retrieved.stage == 'archived'

        # v2 should be production
        prod = registry.get_production_model(v2.model_id)
        assert prod is not None
        assert prod.version == v2.version

    def test_list_versions(self, tmp_path, minimal_config):
        from models.registry.registry import ModelRegistry
        registry = ModelRegistry(
            minimal_config['registry']['db_url'],
            str(tmp_path / 'artifacts'),
        )
        r1 = self._make_mock_training_result(tmp_path)
        r2 = self._make_mock_training_result(tmp_path)
        registry.register(r1)
        registry.register(r2)
        versions = registry.list_versions(model_id='test-ensemble')
        assert len(versions) == 2


# ─── API Tests ────────────────────────────────────────────────────────────────

class TestInferenceAPI:
    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient
        from deployment.api.app import app, server
        # Ensure mock model is loaded
        server._load_mock()
        with TestClient(app) as c:
            yield c

    def test_health_endpoint(self, client):
        resp = client.get('/health')
        assert resp.status_code == 200
        data = resp.json()
        assert 'status' in data
        assert 'model_version' in data

    def test_model_info_endpoint(self, client):
        resp = client.get('/model/info')
        assert resp.status_code == 200
        data = resp.json()
        assert 'model_version' in data
        assert 'threshold' in data

    def test_predict_endpoint(self, client):
        from io import BytesIO
        from PIL import Image as PILImage
        # Create a small test image
        img = PILImage.new('RGB', (64, 64), color=(128, 64, 32))
        buf = BytesIO()
        img.save(buf, format='PNG')
        buf.seek(0)

        resp = client.post(
            '/predict',
            files={'file': ('test.png', buf, 'image/png')},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert 'prediction' in data
        assert 'label' in data
        assert 0.0 <= data['prediction'] <= 1.0
        assert data['label'] in [0, 1]


if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])
