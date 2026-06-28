"""
models/registry/registry.py

Model Registry — tracks all trained model versions, their metrics,
promotion status, and artifact locations.

Functions like a lightweight MLflow:
  - Register a new model version
  - Promote versions between stages (dev → staging → production)
  - Query which model is currently in production
  - Archive old versions

Uses SQLite for storage (no external dependencies).
In production this would be PostgreSQL + S3 for artifacts.

Model lifecycle:
  development → staging → production
                        ↘ archived

Promotion rules:
  dev → staging:    model must pass minimum metric thresholds
  staging → prod:   requires explicit promotion (manual or CI gate)
  Any stage → arch: automatic when max_versions_per_stage exceeded
"""

import json
import time
import shutil
import logging
from pathlib import Path
from typing import Optional, List, Dict
from dataclasses import dataclass, asdict

from sqlalchemy import (
    create_engine, Column, String, Float, Integer,
    Text, Boolean, DateTime, Enum as SAEnum,
)
from sqlalchemy.orm import declarative_base, Session
from sqlalchemy.sql import func

logger = logging.getLogger(__name__)
Base = declarative_base()


# ─── Database Model ───────────────────────────────────────────────────────────

class ModelVersionDB(Base):
    __tablename__ = 'model_versions'

    id             = Column(Integer, primary_key=True, autoincrement=True)
    model_id       = Column(String(128), nullable=False)
    version        = Column(String(64), nullable=False)
    stage          = Column(String(32), default='development')  # dev/staging/prod/archived
    registered_at  = Column(Float, default=time.time)
    promoted_at    = Column(Float, nullable=True)

    # Performance metrics
    roc_auc        = Column(Float)
    pr_auc         = Column(Float)
    f1             = Column(Float)
    precision      = Column(Float)
    recall         = Column(Float)
    mcc            = Column(Float)

    # Metadata
    n_folds        = Column(Integer)
    best_fold      = Column(Integer)
    dataset_version= Column(String(64))
    artifact_dir   = Column(Text)
    config_json    = Column(Text)    # full config as JSON
    tags_json      = Column(Text, default='{}')
    notes          = Column(Text, default='')
    is_current     = Column(Boolean, default=False)


# ─── Python Dataclass (for clean API) ────────────────────────────────────────

@dataclass
class ModelVersion:
    model_id: str
    version: str
    stage: str
    roc_auc: float
    pr_auc: float
    f1: float
    precision: float
    recall: float
    mcc: float
    artifact_dir: str
    n_folds: int
    best_fold: int
    dataset_version: str = ''
    registered_at: float = 0.0
    tags: Dict = None
    notes: str = ''

    def __post_init__(self):
        if self.tags is None:
            self.tags = {}
        if self.registered_at == 0.0:
            self.registered_at = time.time()


# ─── Registry ────────────────────────────────────────────────────────────────

class ModelRegistry:
    """
    Central store for all model versions and their lifecycle state.

    Usage:
        registry = ModelRegistry('sqlite:///models/registry/registry.db')
        version = registry.register(training_result, dataset_version='v1234')
        registry.promote(version.model_id, version.version, to_stage='staging')
        current = registry.get_production_model()
    """

    def __init__(self, db_url: str, artifact_dir: str = 'models/registry/artifacts'):
        self.artifact_dir = Path(artifact_dir)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(db_url, echo=False)
        Base.metadata.create_all(self.engine)
        logger.info(f"Model registry initialized: {db_url}")

    def register(
        self,
        training_result,           # TrainingResult from trainer.py
        dataset_version: str = '',
        tags: Optional[Dict] = None,
        notes: str = '',
    ) -> ModelVersion:
        """
        Register a new model version (initially in 'development' stage).

        Copies artifacts to the registry's artifact store for safe-keeping.
        The original training artifacts may be cleaned up; the registry
        copy is the permanent record.
        """
        version_str = f"v{int(time.time())}"
        mean_m = training_result.mean_metrics

        # Copy artifacts to registry store
        dest_dir = self.artifact_dir / training_result.model_id / version_str
        src_dir = Path(training_result.artifact_dir)
        if src_dir.exists():
            shutil.copytree(src_dir, dest_dir, dirs_exist_ok=True)

        mv = ModelVersionDB(
            model_id=training_result.model_id,
            version=version_str,
            stage='development',
            registered_at=time.time(),
            roc_auc=mean_m.get('roc_auc', 0),
            pr_auc=mean_m.get('pr_auc', 0),
            f1=mean_m.get('f1', 0),
            precision=mean_m.get('precision', 0),
            recall=mean_m.get('recall', 0),
            mcc=mean_m.get('mcc', 0),
            n_folds=training_result.n_folds,
            best_fold=training_result.best_fold,
            dataset_version=dataset_version,
            artifact_dir=str(dest_dir),
            config_json=json.dumps(training_result.config, default=str),
            tags_json=json.dumps(tags or {}),
            notes=notes,
        )

        with Session(self.engine) as session:
            session.add(mv)
            session.commit()

        logger.info(
            f"Registered model {training_result.model_id} version {version_str} "
            f"[ROC-AUC: {mean_m.get('roc_auc', 0):.4f}]"
        )

        return ModelVersion(
            model_id=training_result.model_id,
            version=version_str,
            stage='development',
            roc_auc=mean_m.get('roc_auc', 0),
            pr_auc=mean_m.get('pr_auc', 0),
            f1=mean_m.get('f1', 0),
            precision=mean_m.get('precision', 0),
            recall=mean_m.get('recall', 0),
            mcc=mean_m.get('mcc', 0),
            artifact_dir=str(dest_dir),
            n_folds=training_result.n_folds,
            best_fold=training_result.best_fold,
            dataset_version=dataset_version,
            tags=tags or {},
            notes=notes,
        )

    def promote(
        self,
        model_id: str,
        version: str,
        to_stage: str,
        promotion_thresholds: Optional[Dict[str, float]] = None,
    ) -> bool:
        """
        Promote a model version to a new stage.

        dev → staging:   checked against promotion_thresholds
        staging → prod:  automatically marks previous production as archived
        Any → archived:  explicit demotion

        Returns True if promotion succeeded, False if blocked by thresholds.
        """
        valid_stages = ['development', 'staging', 'production', 'archived']
        if to_stage not in valid_stages:
            raise ValueError(f"Invalid stage: {to_stage}. Must be one of {valid_stages}")

        with Session(self.engine) as session:
            mv = session.query(ModelVersionDB).filter_by(
                model_id=model_id, version=version
            ).first()

            if mv is None:
                raise ValueError(f"Model {model_id} version {version} not found in registry")

            # Check promotion thresholds (dev → staging)
            if to_stage == 'staging' and promotion_thresholds:
                for metric, min_val in promotion_thresholds.items():
                    actual = getattr(mv, metric, None)
                    if actual is None or actual < min_val:
                        logger.warning(
                            f"Promotion blocked: {metric}={actual:.4f} < threshold {min_val}"
                        )
                        return False

            # If promoting to production, archive current production model
            if to_stage == 'production':
                current_prod = session.query(ModelVersionDB).filter_by(
                    model_id=model_id, stage='production'
                ).all()
                for old in current_prod:
                    old.stage = 'archived'
                    old.is_current = False
                    logger.info(f"Archived previous production: {old.version}")

            mv.stage = to_stage
            mv.promoted_at = time.time()
            mv.is_current = (to_stage == 'production')
            session.commit()

        logger.info(f"Promoted {model_id} {version} → {to_stage}")
        return True

    def get_production_model(self, model_id: str) -> Optional[ModelVersion]:
        """
        Get the currently deployed production model.
        Returns None if no production model exists.
        """
        with Session(self.engine) as session:
            mv = session.query(ModelVersionDB).filter_by(
                model_id=model_id, stage='production'
            ).order_by(ModelVersionDB.promoted_at.desc()).first()

            if mv is None:
                return None

            return self._db_to_dataclass(mv)

    def list_versions(
        self,
        model_id: Optional[str] = None,
        stage: Optional[str] = None,
    ) -> List[ModelVersion]:
        """List all versions matching optional filters."""
        with Session(self.engine) as session:
            query = session.query(ModelVersionDB)
            if model_id:
                query = query.filter_by(model_id=model_id)
            if stage:
                query = query.filter_by(stage=stage)
            rows = query.order_by(ModelVersionDB.registered_at.desc()).all()
            return [self._db_to_dataclass(r) for r in rows]

    def get_version(self, model_id: str, version: str) -> Optional[ModelVersion]:
        with Session(self.engine) as session:
            mv = session.query(ModelVersionDB).filter_by(
                model_id=model_id, version=version
            ).first()
            return self._db_to_dataclass(mv) if mv else None

    def _db_to_dataclass(self, mv: ModelVersionDB) -> ModelVersion:
        return ModelVersion(
            model_id=mv.model_id,
            version=mv.version,
            stage=mv.stage,
            roc_auc=mv.roc_auc or 0,
            pr_auc=mv.pr_auc or 0,
            f1=mv.f1 or 0,
            precision=mv.precision or 0,
            recall=mv.recall or 0,
            mcc=mv.mcc or 0,
            artifact_dir=mv.artifact_dir or '',
            n_folds=mv.n_folds or 1,
            best_fold=mv.best_fold or 0,
            dataset_version=mv.dataset_version or '',
            registered_at=mv.registered_at or 0,
            tags=json.loads(mv.tags_json or '{}'),
            notes=mv.notes or '',
        )

    def print_status(self, model_id: Optional[str] = None):
        """Pretty-print registry status."""
        versions = self.list_versions(model_id=model_id)
        print("\n" + "=" * 70)
        print(f"  Model Registry {'— ' + model_id if model_id else ''}")
        print("=" * 70)
        print(f"  {'Model ID':<30} {'Version':<14} {'Stage':<14} {'ROC-AUC':>8} {'F1':>8}")
        print("  " + "-" * 66)
        for v in versions:
            stage_display = f"[{v.stage}]" if v.stage == 'production' else v.stage
            print(
                f"  {v.model_id:<30} {v.version:<14} "
                f"{stage_display:<14} {v.roc_auc:>8.4f} {v.f1:>8.4f}"
            )
        print("=" * 70 + "\n")
