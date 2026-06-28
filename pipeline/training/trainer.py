"""
pipeline/training/trainer.py

Ensemble model training with stratified k-fold cross-validation.

Models trained:
  - Random Forest
  - Gradient Boosting
  - SVM with probability calibration

Combined via soft voting (average predicted probabilities).
Final decision threshold tuned on validation set to maximize F1.

Key implementation details:
  - Feature selection is re-fit per fold (anti-leakage)
  - Calibration applied so probabilities are meaningful
  - Threshold optimization decoupled from training
  - Full artifact logging for reproducibility
"""

import json
import logging
import time
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    VotingClassifier,
)
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score,
    accuracy_score, matthews_corrcoef, average_precision_score,
    roc_curve, precision_recall_curve,
)

logger = logging.getLogger(__name__)


# ─── Result Containers ────────────────────────────────────────────────────────

@dataclass
class FoldResult:
    """Metrics from one cross-validation fold."""
    fold_id: int
    n_train: int
    n_val: int
    roc_auc: float
    pr_auc: float
    f1: float
    precision: float
    recall: float
    accuracy: float
    mcc: float
    best_threshold: float
    feature_selector_path: str
    model_path: str
    training_time_s: float


@dataclass
class TrainingResult:
    """Aggregated results from full cross-validation training."""
    model_id: str
    timestamp: float
    n_folds: int
    fold_results: List[FoldResult]
    mean_metrics: Dict[str, float]
    std_metrics: Dict[str, float]
    best_fold: int
    config: Dict
    artifact_dir: str

    def to_dict(self):
        d = asdict(self)
        d['fold_results'] = [asdict(fr) for fr in self.fold_results]
        return d

    def save(self, path: str):
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info(f"Training result saved: {path}")

    def print_summary(self):
        print("\n" + "=" * 55)
        print(f"  Training Summary: {self.model_id}")
        print("=" * 55)
        print(f"  {'Metric':<20} {'Mean':>8} {'Std':>8}")
        print("  " + "-" * 38)
        for metric in ['roc_auc', 'pr_auc', 'f1', 'precision', 'recall', 'mcc']:
            mean = self.mean_metrics.get(metric, 0)
            std  = self.std_metrics.get(metric, 0)
            print(f"  {metric:<20} {mean:>8.4f} {std:>8.4f}")
        print("=" * 55)
        print(f"  Best fold: {self.best_fold}")
        print(f"  Artifacts: {self.artifact_dir}")
        print()


# ─── Individual Model Builders ────────────────────────────────────────────────

def build_random_forest(params: dict) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=params.get('n_estimators', 200),
        max_depth=params.get('max_depth', 15),
        min_samples_leaf=params.get('min_samples_leaf', 2),
        class_weight=params.get('class_weight', 'balanced'),
        n_jobs=-1,
        random_state=42,
    )


def build_gradient_boosting(params: dict) -> GradientBoostingClassifier:
    return GradientBoostingClassifier(
        n_estimators=params.get('n_estimators', 200),
        learning_rate=params.get('learning_rate', 0.05),
        max_depth=params.get('max_depth', 5),
        subsample=params.get('subsample', 0.8),
        random_state=42,
    )


def build_svm(params: dict) -> CalibratedClassifierCV:
    """
    SVM wrapped in CalibratedClassifierCV.

    SVM's decision_function gives distances from the hyperplane, NOT
    probabilities. CalibratedClassifierCV fits a logistic regression
    (Platt scaling) or isotonic regression on top of the SVM scores
    to convert them to calibrated probability estimates.

    This is essential for soft voting: if SVM probabilities are poorly
    calibrated, the ensemble weighting is distorted.
    """
    base_svm = SVC(
        C=params.get('C', 1.0),
        kernel=params.get('kernel', 'rbf'),
        probability=False,      # use calibration wrapper instead
        class_weight=params.get('class_weight', 'balanced'),
        random_state=42,
    )
    return CalibratedClassifierCV(
        base_svm,
        method='isotonic',   # isotonic regression (more flexible than Platt)
        cv=3,
    )


def build_ensemble(config: dict) -> VotingClassifier:
    """
    Build the soft-voting ensemble from config.

    Soft voting: each classifier predicts class probabilities,
    then we average those probabilities across classifiers.
    The class with the highest average probability wins.

    Why soft voting over hard voting?
      Hard voting: each classifier casts a binary vote → majority wins
      Soft voting: confidence matters — a high-confidence prediction
                   outweighs a barely-uncertain one
    """
    members = config['model']['members']
    estimators = []

    for member in members:
        name = member['name']
        params = member.get('params', {})
        if name == 'random_forest':
            estimators.append(('rf', build_random_forest(params)))
        elif name == 'gradient_boosting':
            estimators.append(('gb', build_gradient_boosting(params)))
        elif name == 'svm':
            estimators.append(('svm', build_svm(params)))

    return VotingClassifier(estimators=estimators, voting='soft', n_jobs=1)


# ─── Threshold Optimization ───────────────────────────────────────────────────

def optimize_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    metric: str = 'f1',
    search_range: Tuple[float, float] = (0.1, 0.9),
    n_steps: int = 80,
) -> Tuple[float, float]:
    """
    Find the decision threshold that maximizes a given metric.

    Why tune the threshold?
      Default threshold = 0.5 is rarely optimal.
      For imbalanced defect detection:
        - High recall is critical (don't miss defects)
        - But we also want reasonable precision (avoid false alarms)
      F1 balances both and its optimal threshold depends on the data.

    Args:
        y_true: ground truth labels
        y_proba: predicted probability of positive class
        metric: 'f1', 'precision', 'recall', or 'mcc'
        search_range: (min_threshold, max_threshold)
        n_steps: number of threshold values to evaluate

    Returns:
        best_threshold, best_metric_value
    """
    thresholds = np.linspace(search_range[0], search_range[1], n_steps)
    best_thresh, best_score = 0.5, 0.0

    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        if metric == 'f1':
            score = f1_score(y_true, y_pred, zero_division=0)
        elif metric == 'mcc':
            score = matthews_corrcoef(y_true, y_pred)
        elif metric == 'precision':
            score = precision_score(y_true, y_pred, zero_division=0)
        elif metric == 'recall':
            score = recall_score(y_true, y_pred, zero_division=0)
        else:
            raise ValueError(f"Unknown metric: {metric}")

        if score > best_score:
            best_score = score
            best_thresh = t

    return best_thresh, best_score


# ─── Metrics Computation ─────────────────────────────────────────────────────

def compute_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute full suite of classification metrics."""
    y_pred = (y_proba >= threshold).astype(int)
    return {
        'roc_auc':   float(roc_auc_score(y_true, y_proba)),
        'pr_auc':    float(average_precision_score(y_true, y_proba)),
        'f1':        float(f1_score(y_true, y_pred, zero_division=0)),
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'recall':    float(recall_score(y_true, y_pred, zero_division=0)),
        'accuracy':  float(accuracy_score(y_true, y_pred)),
        'mcc':       float(matthews_corrcoef(y_true, y_pred)),
    }


# ─── Main Trainer ─────────────────────────────────────────────────────────────

class EnsembleTrainer:
    """
    Trains the soft-voting ensemble with stratified k-fold CV.

    For each fold:
      1. Feature selector fit on train fold (anti-leakage)
      2. Ensemble trained on selected train features
      3. Threshold tuned on val fold
      4. All artifacts saved to artifact_dir/fold_{k}/

    After all folds:
      Best fold's model is promoted to the model registry.
    """

    def __init__(self, config: dict, artifact_dir: str = 'models/registry/artifacts'):
        self.config = config
        self.artifact_dir = Path(artifact_dir)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_pipeline,      # FeatureEngineeringPipeline instance
        model_id: Optional[str] = None,
    ) -> TrainingResult:
        """
        Run full cross-validation training.

        Args:
            X: raw embeddings [N, embedding_dim] (pre-selection)
            y: labels [N]
            feature_pipeline: FeatureEngineeringPipeline for per-fold selection
            model_id: unique identifier (auto-generated if None)

        Returns:
            TrainingResult with per-fold and aggregate metrics
        """
        model_id = model_id or f"ensemble_{int(time.time())}"
        cv_cfg   = self.config['model']['cross_validation']
        n_folds  = cv_cfg['n_folds']
        seed     = cv_cfg.get('seed', 42)
        thresh_cfg = self.config['training']['threshold_tuning']

        logger.info(f"\nStarting {n_folds}-fold cross-validation training")
        logger.info(f"Model ID: {model_id}")
        logger.info(f"Dataset: {len(X)} samples, {X.shape[1]} raw features")

        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        fold_results = []

        for fold_id, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            logger.info(f"\n{'─'*50}")
            logger.info(f"Fold {fold_id + 1}/{n_folds} | "
                        f"train={len(train_idx)}, val={len(val_idx)}")

            fold_dir = self.artifact_dir / model_id / f'fold_{fold_id}'
            fold_dir.mkdir(parents=True, exist_ok=True)

            t_fold_start = time.time()

            # ── Per-fold feature selection (ANTI-LEAKAGE) ──────────────────
            X_train, X_val, y_train, y_val, selector = \
                feature_pipeline.prepare_fold(
                    X, y, train_idx, val_idx,
                    fold_id=fold_id,
                    artifact_dir=str(fold_dir),
                )

            # ── Build and train ensemble ────────────────────────────────────
            model = build_ensemble(self.config)
            logger.info(f"  Training ensemble on {X_train.shape} features...")
            model.fit(X_train, y_train)

            # ── Tune decision threshold on validation set ───────────────────
            y_val_proba = model.predict_proba(X_val)[:, 1]
            best_thresh, _ = optimize_threshold(
                y_val, y_val_proba,
                metric=thresh_cfg.get('metric', 'f1'),
                search_range=thresh_cfg.get('search_range', [0.1, 0.9]),
                n_steps=thresh_cfg.get('n_steps', 80),
            )

            # ── Compute full metrics ────────────────────────────────────────
            metrics = compute_metrics(y_val, y_val_proba, threshold=best_thresh)
            t_fold_end = time.time()

            logger.info(
                f"  ROC-AUC: {metrics['roc_auc']:.4f} | "
                f"F1: {metrics['f1']:.4f} | "
                f"Thresh: {best_thresh:.3f}"
            )

            # ── Save fold artifacts ─────────────────────────────────────────
            model_path = str(fold_dir / 'model.pkl')
            joblib.dump(model, model_path)

            fold_results.append(FoldResult(
                fold_id=fold_id,
                n_train=len(train_idx),
                n_val=len(val_idx),
                roc_auc=metrics['roc_auc'],
                pr_auc=metrics['pr_auc'],
                f1=metrics['f1'],
                precision=metrics['precision'],
                recall=metrics['recall'],
                accuracy=metrics['accuracy'],
                mcc=metrics['mcc'],
                best_threshold=best_thresh,
                feature_selector_path=str(fold_dir / 'selector_fold0.pkl'),
                model_path=model_path,
                training_time_s=t_fold_end - t_fold_start,
            ))

        # ── Aggregate metrics across folds ────────────────────────────────
        metric_keys = ['roc_auc', 'pr_auc', 'f1', 'precision', 'recall', 'accuracy', 'mcc']
        mean_metrics = {
            k: float(np.mean([getattr(fr, k) for fr in fold_results]))
            for k in metric_keys
        }
        std_metrics = {
            k: float(np.std([getattr(fr, k) for fr in fold_results]))
            for k in metric_keys
        }
        best_fold = int(np.argmax([fr.roc_auc for fr in fold_results]))

        result = TrainingResult(
            model_id=model_id,
            timestamp=time.time(),
            n_folds=n_folds,
            fold_results=fold_results,
            mean_metrics=mean_metrics,
            std_metrics=std_metrics,
            best_fold=best_fold,
            config=self.config,
            artifact_dir=str(self.artifact_dir / model_id),
        )

        result.print_summary()

        # Save result record
        result.save(str(self.artifact_dir / model_id / 'training_result.json'))

        return result
