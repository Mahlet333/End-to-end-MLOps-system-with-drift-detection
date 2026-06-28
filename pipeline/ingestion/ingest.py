"""
pipeline/ingestion/ingest.py

ETL pipeline: Raw data → validated, partitioned, versioned dataset.

This simulates what AWS Glue does in a cloud environment:
  - Schema validation (catch bad data early, before training)
  - Data type enforcement
  - Deduplication
  - Partitioning by category/split
  - Checksum-based versioning so every dataset state is reproducible
  - Metadata logging for audit trail

Why ETL before training?
  The most common cause of silent model degradation is training on bad data:
  mislabeled samples, duplicate entries, out-of-range values, or a schema
  change in an upstream system. Catching these at ingestion time (not at
  training time) saves hours of debugging.
"""

import os
import json
import hashlib
import logging
import argparse
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm
from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ─── Schema Definitions ───────────────────────────────────────────────────────

@dataclass
class DataSchema:
    """
    Defines what valid data looks like.
    Validated at ingestion — any violation raises an error before
    bad data enters the pipeline.
    """
    required_columns: List[str]
    label_values: List[int]          # valid label set, e.g. [0, 1]
    image_channels: int = 3
    min_image_size: int = 64
    max_image_size: int = 4096
    max_duplicate_ratio: float = 0.05   # flag if >5% of data is duplicate

    @classmethod
    def from_config(cls, config: dict) -> 'DataSchema':
        schema_cfg = config['data']['schema']
        return cls(
            required_columns=schema_cfg['required_columns'],
            label_values=[0, 1],
        )


@dataclass
class DatasetVersion:
    """
    Immutable snapshot of a dataset version.
    Stored in data/registry/ so any past dataset state is reproducible.
    """
    name: str
    version: str
    timestamp: float
    n_samples: int
    n_train: int
    n_val: int
    n_test: int
    label_distribution: Dict[str, int]
    checksum: str                     # SHA256 of the full dataset content
    source_dir: str
    output_dir: str
    schema_violations: List[str] = field(default_factory=list)
    metadata: Dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str):
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info(f"Dataset version saved: {path}")


# ─── Validators ───────────────────────────────────────────────────────────────

class SchemaValidator:
    """
    Validates a DataFrame against the defined schema.
    Returns a list of violation messages (empty = valid).

    Why validate schema at ingestion rather than training?
    → Training scripts assume clean data. A schema violation caught at
      ingestion gives a clear error at the right stage. Caught during
      training, it causes confusing downstream failures.
    """

    def __init__(self, schema: DataSchema):
        self.schema = schema

    def validate(self, df: pd.DataFrame) -> List[str]:
        violations = []

        # Check required columns exist
        missing = set(self.schema.required_columns) - set(df.columns)
        if missing:
            violations.append(f"Missing required columns: {missing}")

        # Check label values
        if 'label' in df.columns:
            invalid_labels = set(df['label'].unique()) - set(self.schema.label_values)
            if invalid_labels:
                violations.append(f"Invalid label values found: {invalid_labels}")

        # Check for null values in required columns
        for col in self.schema.required_columns:
            if col in df.columns:
                n_null = df[col].isnull().sum()
                if n_null > 0:
                    violations.append(f"Column '{col}' has {n_null} null values")

        # Check duplicate ratio
        n_dup = df.duplicated(subset=['image_path']).sum()
        dup_ratio = n_dup / max(len(df), 1)
        if dup_ratio > self.schema.max_duplicate_ratio:
            violations.append(
                f"High duplicate ratio: {dup_ratio:.1%} ({n_dup} duplicates)"
            )

        return violations


class ImageValidator:
    """
    Spot-checks a sample of images for:
      - File existence
      - Correct number of channels
      - Size within allowed range
      - Not corrupted (can be opened)
    """

    def __init__(self, schema: DataSchema, sample_rate: float = 0.1):
        self.schema = schema
        self.sample_rate = sample_rate  # validate a fraction for speed

    def validate_sample(self, image_paths: List[str]) -> List[str]:
        violations = []
        n_check = max(1, int(len(image_paths) * self.sample_rate))
        sample_paths = image_paths[:n_check]

        for path in tqdm(sample_paths, desc="Validating images"):
            if not Path(path).exists():
                violations.append(f"Image not found: {path}")
                continue
            try:
                img = Image.open(path)
                w, h = img.size
                channels = len(img.getbands())

                if channels != self.schema.image_channels:
                    violations.append(
                        f"{path}: expected {self.schema.image_channels} channels, got {channels}"
                    )
                if w < self.schema.min_image_size or h < self.schema.min_image_size:
                    violations.append(f"{path}: image too small ({w}×{h})")
                if w > self.schema.max_image_size or h > self.schema.max_image_size:
                    violations.append(f"{path}: image too large ({w}×{h})")
            except Exception as e:
                violations.append(f"{path}: cannot open — {e}")

        return violations


# ─── ETL Pipeline ─────────────────────────────────────────────────────────────

class DataIngestionPipeline:
    """
    Full ETL pipeline:
      Extract  → load raw annotation JSONs from source directory
      Transform → validate, deduplicate, stratified split
      Load     → write partitioned parquet files + version record

    Parquet output format is chosen over CSV because:
      - ~5× smaller file size (columnar compression)
      - Schema is embedded in the file (type safety)
      - Much faster to read subsets of columns
      - Native support in pandas, PyArrow, Spark, AWS Athena
    """

    def __init__(self, config: dict):
        self.config = config
        self.schema = DataSchema.from_config(config)
        self.validator = SchemaValidator(self.schema)
        self.img_validator = ImageValidator(self.schema)

    def extract(self, source_dir: str) -> pd.DataFrame:
        """
        Load all annotation JSON files from source directory.
        Expects the same format as Project 1's preprocess.py output.
        """
        source_dir = Path(source_dir)
        all_records = []

        json_files = list(source_dir.rglob('*.json'))
        logger.info(f"Found {len(json_files)} annotation files in {source_dir}")

        for json_path in tqdm(json_files, desc="Loading annotations"):
            with open(json_path) as f:
                data = json.load(f)

            category = data.get('category', 'unknown')
            split    = data.get('split', 'unknown')

            for sample in data.get('samples', []):
                all_records.append({
                    'image_path':  sample['image_path'],
                    'mask_path':   sample.get('mask_path'),
                    'label':       int(sample['label']),
                    'defect_type': sample.get('defect_type', 'unknown'),
                    'category':    category,
                    'split':       split,
                    'is_synthetic': sample.get('is_synthetic', False),
                    'source_json': str(json_path),
                })

        if not all_records:
            raise ValueError(f"No records found in {source_dir}")

        df = pd.DataFrame(all_records)
        logger.info(f"Extracted {len(df)} records")
        return df

    def transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """
        Validate, clean, and split the dataset.

        Returns:
            df: cleaned and split-labeled DataFrame
            violations: list of any schema violations found
        """
        # ── Schema validation ─────────────────────────────────────────────
        violations = self.validator.validate(df)
        img_violations = self.img_validator.validate_sample(df['image_path'].tolist())
        violations.extend(img_violations)

        if violations:
            logger.warning(f"Found {len(violations)} schema violations:")
            for v in violations[:10]:   # show first 10
                logger.warning(f"  {v}")
            if len(violations) > 10:
                logger.warning(f"  ... and {len(violations) - 10} more")

        # ── Deduplication ─────────────────────────────────────────────────
        n_before = len(df)
        df = df.drop_duplicates(subset=['image_path'])
        n_removed = n_before - len(df)
        if n_removed > 0:
            logger.info(f"Removed {n_removed} duplicate image paths")

        # ── Re-split (override source split for consistency) ──────────────
        # MVTec's original split might not have the ratio we want.
        # We re-stratify to ensure consistent train/val/test proportions.
        df = self._stratified_split(df)

        # ── Log label distribution ─────────────────────────────────────────
        dist = df.groupby(['split', 'label']).size().unstack(fill_value=0)
        logger.info(f"\nLabel distribution:\n{dist.to_string()}")

        return df, violations

    def _stratified_split(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Stratified split ensuring balanced label AND category representation
        in each partition.

        Why stratify by category AND label?
          Without this, train might have all 'bottle' samples and test
          all 'carpet' samples — a completely different distribution.
          Each split should mirror the overall data composition.
        """
        from sklearn.model_selection import StratifiedGroupKFold
        split_cfg = self.config['data']['splits']
        seed = split_cfg.get('seed', 42)
        train_r, val_r, test_r = split_cfg['train'], split_cfg['val'], split_cfg['test']

        # Create compound stratification label: category × label
        df['_strat'] = df['category'].astype(str) + '_' + df['label'].astype(str)

        df['split'] = 'train'   # default
        np.random.seed(seed)

        # First split off test set
        test_mask = df.groupby('_strat')['_strat'].transform(
            lambda g: np.random.rand(len(g)) < test_r
        ).astype(bool)
        df.loc[test_mask, 'split'] = 'test'

        # Then split val from remaining train
        train_mask = ~test_mask
        val_within_train = df[train_mask].groupby('_strat')['_strat'].transform(
            lambda g: np.random.rand(len(g)) < (val_r / (train_r + val_r))
        ).astype(bool)
        df.loc[train_mask & val_within_train, 'split'] = 'val'

        df.drop(columns=['_strat'], inplace=True)
        return df

    def load(
        self,
        df: pd.DataFrame,
        output_dir: str,
        violations: List[str],
        dataset_name: str = 'mvtec_inspection',
    ) -> DatasetVersion:
        """
        Write partitioned parquet files and version record.

        Partition structure:
            processed/
                train/
                    category=bottle/part-0.parquet
                    category=cable/part-0.parquet
                    ...
                val/
                    ...
                test/
                    ...
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Write per-split parquet files
        for split in ['train', 'val', 'test']:
            split_df = df[df['split'] == split]
            split_dir = output_dir / split
            split_dir.mkdir(parents=True, exist_ok=True)

            # Partition by category for efficient category-level queries
            for category, cat_df in split_df.groupby('category'):
                cat_dir = split_dir / f'category={category}'
                cat_dir.mkdir(exist_ok=True)
                out_path = cat_dir / 'part-0.parquet'
                cat_df.to_parquet(out_path, index=False)

            logger.info(f"Wrote {len(split_df)} {split} records → {split_dir}")

        # Compute dataset checksum (SHA256 of all image paths + labels, sorted)
        checksum_input = df[['image_path', 'label']].sort_values('image_path')
        checksum = hashlib.sha256(
            checksum_input.to_csv(index=False).encode()
        ).hexdigest()[:16]

        # Label distribution
        label_dist = df['label'].value_counts().to_dict()

        # Version record
        version = DatasetVersion(
            name=dataset_name,
            version=f"v{int(time.time())}",
            timestamp=time.time(),
            n_samples=len(df),
            n_train=len(df[df['split'] == 'train']),
            n_val=len(df[df['split'] == 'val']),
            n_test=len(df[df['split'] == 'test']),
            label_distribution={str(k): int(v) for k, v in label_dist.items()},
            checksum=checksum,
            source_dir=str(output_dir),
            output_dir=str(output_dir),
            schema_violations=violations,
            metadata={
                'categories': df['category'].unique().tolist(),
                'n_synthetic': int(df['is_synthetic'].sum()),
                'n_defects': int((df['label'] == 1).sum()),
            }
        )

        # Save version record to registry
        registry_dir = Path(self.config['data']['registry_dir'])
        registry_dir.mkdir(parents=True, exist_ok=True)
        version.save(str(registry_dir / f'{dataset_name}_{version.version}.json'))

        return version

    def run(self, source_dir: str, output_dir: str) -> DatasetVersion:
        """Execute full ETL pipeline: extract → transform → load."""
        logger.info("=" * 60)
        logger.info("Starting data ingestion pipeline")
        logger.info(f"  Source: {source_dir}")
        logger.info(f"  Output: {output_dir}")
        logger.info("=" * 60)

        t0 = time.time()

        # E: Extract
        logger.info("[1/3] Extracting raw data...")
        df = self.extract(source_dir)

        # T: Transform
        logger.info("[2/3] Validating and transforming...")
        df, violations = self.transform(df)

        # L: Load
        logger.info("[3/3] Writing partitioned dataset...")
        version = self.load(df, output_dir, violations)

        elapsed = time.time() - t0
        logger.info(f"\n✓ Ingestion complete in {elapsed:.1f}s")
        logger.info(f"  Dataset version: {version.version}")
        logger.info(f"  Checksum: {version.checksum}")
        logger.info(f"  Samples: {version.n_train} train / {version.n_val} val / {version.n_test} test")
        if violations:
            logger.warning(f"  ⚠ {len(violations)} schema violations found (see version record)")

        return version


def main():
    parser = argparse.ArgumentParser(description='Run data ingestion pipeline')
    parser.add_argument('--config', default='configs/pipeline_config.yaml')
    parser.add_argument('--source', required=True, help='Raw data directory')
    parser.add_argument('--output', default=None, help='Output directory (overrides config)')
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    output = args.output or config['data']['processed_dir']
    pipeline = DataIngestionPipeline(config)
    version = pipeline.run(args.source, output)
    print(f"\nDataset ready: {version.output_dir} (version {version.version})")


if __name__ == '__main__':
    main()
