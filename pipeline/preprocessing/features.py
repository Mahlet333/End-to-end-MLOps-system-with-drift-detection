"""
pipeline/preprocessing/features.py

Feature extraction + per-fold feature selection.

The CRITICAL constraint here: all feature selection is performed
STRICTLY WITHIN each cross-validation fold. This means:

  fold 1: fit selector on train_fold_1 → apply to val_fold_1, test
  fold 2: fit selector on train_fold_2 → apply to val_fold_2, test
  ...

Why does this matter?
  The common mistake in published literature: fit feature selection
  on the ENTIRE dataset, then split into train/val. This leaks
  val/test distribution into the selected features → artificially
  inflated validation metrics. Models that appear to generalize
  actually have information about the validation set baked into
  the feature engineering step.

  This is the exact error flagged in the questionnaire:
  "correcting common methodological errors found in prior literature"

Real fix: feature selection must be re-fit from scratch on each
training fold, treating val/test as completely unseen.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Tuple, Optional, Dict
import logging
import joblib

import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image

from sklearn.feature_selection import (
    SelectKBest, f_classif,          # ANOVA F-test
    RFE,                              # Recursive Feature Elimination
    mutual_info_classif,              # Information Gain
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin

logger = logging.getLogger(__name__)

# ─── Feature Extractor (Backbone Embeddings) ──────────────────────────────────

class EmbeddingExtractor:
    """
    Extract feature embeddings from images using a pretrained backbone.

    Uses a pretrained EfficientNet (or any timm model) as a fixed
    feature extractor. The final classification head is removed;
    we take the global-average-pooled feature vector instead.

    This gives us a compact, semantically rich representation of each
    image that the downstream classifiers can work with.

    Why pretrained features instead of raw pixels?
      - Raw pixels: 512×512×3 = 786,432 dimensions → curse of dimensionality
      - Embedding: 1,280 dimensions → manageable, but still needs selection
      - Pretrained features encode shape, texture, edge information that
        generalizes across domains (ImageNet → industrial inspection)
    """

    def __init__(self, backbone_name: str = 'efficientnet_b0', device: str = 'cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self._load_backbone(backbone_name)
        self.transform = T.Compose([
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def _load_backbone(self, backbone_name: str):
        import timm
        # Load backbone, remove classification head
        self.backbone = timm.create_model(
            backbone_name, pretrained=True, num_classes=0, global_pool='avg'
        ).to(self.device)
        self.backbone.eval()
        logger.info(f"Loaded embedding backbone: {backbone_name}")

    @torch.no_grad()
    def extract_batch(self, image_paths: List[str], batch_size: int = 64) -> np.ndarray:
        """
        Extract embeddings for a list of image paths.

        Returns:
            embeddings: [N, embedding_dim] float32 array
        """
        all_embeddings = []

        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i + batch_size]
            batch_tensors = []

            for path in batch_paths:
                try:
                    img = Image.open(path).convert('RGB')
                    batch_tensors.append(self.transform(img))
                except Exception as e:
                    logger.warning(f"Failed to load {path}: {e}. Using zeros.")
                    batch_tensors.append(torch.zeros(3, 224, 224))

            batch = torch.stack(batch_tensors).to(self.device)
            embeddings = self.backbone(batch).cpu().numpy()
            all_embeddings.append(embeddings)

        return np.vstack(all_embeddings)

    def extract_dataset(
        self,
        df: pd.DataFrame,
        cache_path: Optional[str] = None,
    ) -> np.ndarray:
        """
        Extract embeddings for an entire dataset with optional caching.

        Caching is important because extraction is expensive (~seconds per batch)
        and doesn't change between training runs (fixed backbone).
        """
        if cache_path and Path(cache_path).exists():
            logger.info(f"Loading cached embeddings from {cache_path}")
            return np.load(cache_path)

        logger.info(f"Extracting embeddings for {len(df)} images...")
        embeddings = self.extract_batch(df['image_path'].tolist())

        if cache_path:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, embeddings)
            logger.info(f"Cached embeddings → {cache_path}")

        return embeddings


# ─── Feature Selection (Anti-Leakage) ────────────────────────────────────────

class AntiLeakageFeatureSelector(BaseEstimator, TransformerMixin):
    """
    Feature selector designed to be fit INSIDE each cross-validation fold.

    Pipeline:
      Step 1: ANOVA F-test (SelectKBest) — fast univariate filter
              Scores each feature by its F-statistic with the target.
              Removes clearly irrelevant features efficiently.

      Step 2: RFE with Random Forest — wrapper method
              Recursively removes the least important features using
              a Random Forest's feature importances as the ranking.
              More expensive but captures feature interactions.

    The two-stage approach is deliberate:
      - ANOVA reduces dimensionality cheaply (1280 → 256)
      - RFE then selects the best 128 from those 256
      - Running RFE on 1280 features would be very slow

    Args:
        k_anova: features to keep after ANOVA step
        k_final: features to keep after RFE step
        rfe_estimator: sklearn estimator for RFE ranking
    """

    def __init__(
        self,
        k_anova: int = 256,
        k_final: int = 128,
        rfe_estimator=None,
    ):
        self.k_anova = k_anova
        self.k_final = k_final
        self.rfe_estimator = rfe_estimator or RandomForestClassifier(
            n_estimators=50, max_depth=5, random_state=42, n_jobs=-1
        )
        self._anova_selector = None
        self._rfe_selector = None
        self._scaler = StandardScaler()
        self.selected_indices_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'AntiLeakageFeatureSelector':
        """
        Fit the two-stage selector ON TRAINING DATA ONLY.

        This is called once per fold, with only the fold's training split.
        The validation data is NEVER seen during this step.
        """
        logger.info(f"  Fitting feature selector on {X.shape[0]} samples, {X.shape[1]} features")

        # Scale features (fit on train only — another common leakage point)
        X_scaled = self._scaler.fit_transform(X)

        # Stage 1: ANOVA F-test
        k1 = min(self.k_anova, X_scaled.shape[1])
        self._anova_selector = SelectKBest(f_classif, k=k1)
        X_stage1 = self._anova_selector.fit_transform(X_scaled, y)
        logger.info(f"  ANOVA: {X.shape[1]} → {X_stage1.shape[1]} features")

        # Stage 2: RFE
        k2 = min(self.k_final, X_stage1.shape[1])
        self._rfe_selector = RFE(
            estimator=self.rfe_estimator,
            n_features_to_select=k2,
            step=0.1,  # remove 10% of features per round
        )
        self._rfe_selector.fit(X_stage1, y)
        logger.info(f"  RFE: {X_stage1.shape[1]} → {k2} features")

        # Track which original indices survive both stages
        anova_mask = self._anova_selector.get_support()
        rfe_mask   = self._rfe_selector.get_support()
        anova_indices = np.where(anova_mask)[0]
        self.selected_indices_ = anova_indices[rfe_mask]
        logger.info(f"  Final: {len(self.selected_indices_)} features selected")

        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply the fitted selector (safe to use on val/test — no fitting here)."""
        if self._anova_selector is None:
            raise RuntimeError("Call fit() before transform()")
        X_scaled  = self._scaler.transform(X)          # apply pre-fitted scaler
        X_stage1  = self._anova_selector.transform(X_scaled)
        X_stage2  = self._rfe_selector.transform(X_stage1)
        return X_stage2

    def get_selected_feature_names(self, feature_names: Optional[List[str]] = None) -> List[str]:
        if feature_names is None:
            return [f"feature_{i}" for i in self.selected_indices_]
        return [feature_names[i] for i in self.selected_indices_]

    def save(self, path: str):
        joblib.dump(self, path)
        logger.info(f"Feature selector saved: {path}")

    @classmethod
    def load(cls, path: str) -> 'AntiLeakageFeatureSelector':
        return joblib.load(path)


class FeatureEngineeringPipeline:
    """
    Orchestrates embedding extraction + per-fold feature selection.

    Key anti-leakage guarantee:
      For each cross-validation fold:
        1. Extract embeddings from ALL images (backbone is fixed, this is safe)
        2. Fit AntiLeakageFeatureSelector on TRAIN FOLD ONLY
        3. Transform train/val/test using the fitted selector
        4. Train classifier on selected train features
        5. Evaluate on transformed val features

    The selector is NEVER fit on validation or test data.
    """

    def __init__(self, config: dict):
        self.config = config
        self.features_cfg = config['features']
        self.extractor = EmbeddingExtractor(
            backbone_name=self.features_cfg['backbone']
        )

    def extract_all_embeddings(
        self,
        df: pd.DataFrame,
        cache_dir: str = 'data/processed/embeddings',
    ) -> np.ndarray:
        """Extract embeddings for the full dataset (done once, then cached)."""
        cache_path = Path(cache_dir) / 'embeddings.npy'
        return self.extractor.extract_dataset(df, cache_path=str(cache_path))

    def prepare_fold(
        self,
        X_full: np.ndarray,
        y_full: np.ndarray,
        train_idx: np.ndarray,
        val_idx: np.ndarray,
        fold_id: int,
        artifact_dir: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, AntiLeakageFeatureSelector]:
        """
        Prepare one cross-validation fold with anti-leakage feature selection.

        Args:
            X_full: full embedding matrix [N, embedding_dim]
            y_full: full label array [N]
            train_idx: indices of training samples for this fold
            val_idx: indices of validation samples for this fold
            fold_id: fold number (for logging)
            artifact_dir: if set, save the fitted selector here

        Returns:
            X_train_selected, X_val_selected, y_train, selector
        """
        logger.info(f"\n  [Fold {fold_id}] Fitting feature selector...")

        X_train_raw = X_full[train_idx]
        X_val_raw   = X_full[val_idx]
        y_train     = y_full[train_idx]
        y_val       = y_full[val_idx]

        sel_cfg = self.features_cfg['selection']

        # ── FIT on training fold ONLY ──────────────────────────────────────
        selector = AntiLeakageFeatureSelector(
            k_anova=sel_cfg['methods'][0]['k_best'],
            k_final=sel_cfg['methods'][1]['n_features'],
        )
        selector.fit(X_train_raw, y_train)

        # ── TRANSFORM train and val (using fitted selector) ─────────────────
        X_train_sel = selector.transform(X_train_raw)
        X_val_sel   = selector.transform(X_val_raw)

        # Save selector for this fold (used at inference time)
        if artifact_dir:
            Path(artifact_dir).mkdir(parents=True, exist_ok=True)
            selector.save(str(Path(artifact_dir) / f'selector_fold{fold_id}.pkl'))

        return X_train_sel, X_val_sel, y_train, y_val, selector

    def prepare_test_set(
        self,
        X_test_raw: np.ndarray,
        selector: AntiLeakageFeatureSelector,
    ) -> np.ndarray:
        """
        Apply a fitted selector to the test set.
        The selector was fitted on training data; test set is never seen during fit.
        """
        return selector.transform(X_test_raw)


def compute_feature_statistics(X: np.ndarray, y: np.ndarray) -> Dict:
    """
    Compute descriptive statistics of features.
    Stored with the dataset version for drift reference.
    """
    return {
        'n_samples': int(X.shape[0]),
        'n_features': int(X.shape[1]),
        'feature_mean': X.mean(axis=0).tolist(),
        'feature_std': X.std(axis=0).tolist(),
        'feature_min': X.min(axis=0).tolist(),
        'feature_max': X.max(axis=0).tolist(),
        'class_distribution': {str(k): int(v)
                                for k, v in zip(*np.unique(y, return_counts=True))},
    }
