"""
drift/detectors/detectors.py

Drift detection algorithms.

Implements four complementary detectors — each catches different types of shift:

┌──────────────────┬─────────────────────────────────────────────────────────┐
│ Detector         │ What it catches                                         │
├──────────────────┼─────────────────────────────────────────────────────────┤
│ MMD              │ Any distributional difference in high-dimensional space │
│                  │ Works on raw embedding vectors — best for feature drift │
├──────────────────┼─────────────────────────────────────────────────────────┤
│ KS Test          │ Univariate shift in individual feature dimensions        │
│                  │ Tells you WHICH features drifted (actionable insight)   │
├──────────────────┼─────────────────────────────────────────────────────────┤
│ PSI              │ Industry-standard covariate shift metric                │
│                  │ Interpretable thresholds: <0.1 no shift, >0.25 major   │
├──────────────────┼─────────────────────────────────────────────────────────┤
│ CUSUM            │ Sequential change-point detection                       │
│                  │ Catches GRADUAL drift that threshold tests miss         │
├──────────────────┼─────────────────────────────────────────────────────────┤
│ Prediction Drift │ Monitors output distribution shift                      │
│                  │ Early warning before ground truth labels arrive         │
└──────────────────┴─────────────────────────────────────────────────────────┘

Why use multiple detectors?
  Each has blind spots. MMD misses direction of drift. KS is only 1D.
  PSI requires pre-defined bins. CUSUM assumes stationarity within windows.
  Running all four in parallel maximizes coverage with different sensitivity.
"""

import numpy as np
from scipy import stats
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple
import warnings


# ─── Result Types ─────────────────────────────────────────────────────────────

@dataclass
class DriftResult:
    """Result from a single drift test."""
    detector: str
    drift_detected: bool
    statistic: float           # test statistic value
    p_value: Optional[float]   # p-value (None for CUSUM/PSI)
    threshold: float           # the threshold used for decision
    severity: str              # 'none', 'minor', 'major'
    details: Dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            'detector': self.detector,
            'drift_detected': self.drift_detected,
            'statistic': self.statistic,
            'p_value': self.p_value,
            'threshold': self.threshold,
            'severity': self.severity,
            'details': self.details,
        }


@dataclass
class AggregatedDriftResult:
    """Combined result from all detectors for one time window."""
    timestamp: float
    window_size: int
    n_reference: int
    results: List[DriftResult]
    any_drift_detected: bool
    severity: str              # overall severity ('none', 'minor', 'major')
    detectors_triggered: List[str]

    def to_dict(self) -> dict:
        return {
            'timestamp': self.timestamp,
            'window_size': self.window_size,
            'n_reference': self.n_reference,
            'any_drift_detected': self.any_drift_detected,
            'severity': self.severity,
            'detectors_triggered': self.detectors_triggered,
            'results': [r.to_dict() for r in self.results],
        }


# ─── MMD Detector ─────────────────────────────────────────────────────────────

class MMDDriftDetector:
    """
    Maximum Mean Discrepancy (MMD) drift detector.

    MMD measures the distance between two distributions by comparing
    their mean embeddings in a Reproducing Kernel Hilbert Space (RKHS).

    Intuition: if two datasets come from the same distribution, their
    kernel-mean-embeddings should be close. A large MMD statistic
    means the distributions are different.

    MMD² = E[k(x,x')] - 2·E[k(x,y)] + E[k(y,y')]
    where k is the RBF kernel: k(x,y) = exp(-||x-y||²/2σ²)

    P-value computed via permutation test:
      Randomly shuffle reference/test labels and recompute MMD many times.
      The fraction of permuted MMDs that exceed the observed MMD is the p-value.

    Why MMD for embeddings?
      KS test only works on 1D data. For 128-dim feature vectors, we need
      a test that operates in the original high-dimensional space.
      MMD with RBF kernel is the standard choice for this.

    Complexity: O(n²) for the kernel matrix — manageable for n ≤ 2000.
    """

    def __init__(
        self,
        kernel: str = 'rbf',
        p_threshold: float = 0.05,
        n_permutations: int = 200,
        sigma: Optional[float] = None,   # if None, use median heuristic
    ):
        self.kernel = kernel
        self.p_threshold = p_threshold
        self.n_permutations = n_permutations
        self.sigma = sigma
        self.reference_data: Optional[np.ndarray] = None

    def fit(self, reference: np.ndarray):
        """Store reference distribution."""
        self.reference_data = reference.copy()
        if self.sigma is None:
            # Median heuristic: σ = median(pairwise distances) / sqrt(2)
            # Empirically robust choice for RBF bandwidth
            dists = self._pairwise_distances(reference[:500])  # subsample for speed
            self.sigma = float(np.median(dists)) / np.sqrt(2) + 1e-8

    def test(self, test_data: np.ndarray) -> DriftResult:
        """Run MMD test between reference and test_data."""
        if self.reference_data is None:
            raise RuntimeError("Call fit() with reference data first")

        ref = self.reference_data
        # Subsample for computational tractability
        n_max = 500
        if len(ref) > n_max:
            idx = np.random.choice(len(ref), n_max, replace=False)
            ref = ref[idx]
        if len(test_data) > n_max:
            idx = np.random.choice(len(test_data), n_max, replace=False)
            test_data = test_data[idx]

        mmd_stat = self._compute_mmd(ref, test_data)
        p_value  = self._permutation_pvalue(ref, test_data, mmd_stat)

        drift_detected = p_value < self.p_threshold
        severity = 'major' if p_value < self.p_threshold / 5 else \
                   'minor' if drift_detected else 'none'

        return DriftResult(
            detector='mmd',
            drift_detected=drift_detected,
            statistic=float(mmd_stat),
            p_value=float(p_value),
            threshold=self.p_threshold,
            severity=severity,
            details={'sigma': self.sigma, 'n_permutations': self.n_permutations},
        )

    def _rbf_kernel(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """RBF (Gaussian) kernel matrix: K[i,j] = exp(-||xi - yj||² / 2σ²)"""
        XX = np.sum(X ** 2, axis=1, keepdims=True)
        YY = np.sum(Y ** 2, axis=1, keepdims=True)
        dist_sq = XX + YY.T - 2 * X @ Y.T
        dist_sq = np.maximum(dist_sq, 0)
        return np.exp(-dist_sq / (2 * self.sigma ** 2))

    def _compute_mmd(self, ref: np.ndarray, test: np.ndarray) -> float:
        """Compute unbiased MMD² estimate."""
        n, m = len(ref), len(test)
        K_xx = self._rbf_kernel(ref, ref)
        K_yy = self._rbf_kernel(test, test)
        K_xy = self._rbf_kernel(ref, test)
        # Unbiased estimate: exclude diagonal terms
        np.fill_diagonal(K_xx, 0)
        np.fill_diagonal(K_yy, 0)
        mmd2 = (K_xx.sum() / (n*(n-1)) + K_yy.sum() / (m*(m-1))
                - 2 * K_xy.mean())
        return float(max(mmd2, 0))

    def _permutation_pvalue(
        self, ref: np.ndarray, test: np.ndarray, observed_mmd: float
    ) -> float:
        """
        Permutation test for MMD p-value.
        Pool ref+test, randomly split into two sets of same sizes,
        recompute MMD. Fraction of permuted MMDs ≥ observed = p-value.
        """
        combined = np.vstack([ref, test])
        n = len(ref)
        null_mmds = []
        for _ in range(self.n_permutations):
            perm = np.random.permutation(len(combined))
            ref_perm  = combined[perm[:n]]
            test_perm = combined[perm[n:]]
            null_mmds.append(self._compute_mmd(ref_perm, test_perm))
        p_value = np.mean(np.array(null_mmds) >= observed_mmd)
        return float(p_value)

    @staticmethod
    def _pairwise_distances(X: np.ndarray) -> np.ndarray:
        XX = np.sum(X**2, axis=1, keepdims=True)
        dist_sq = XX + XX.T - 2 * X @ X.T
        return np.sqrt(np.maximum(dist_sq, 0)).flatten()


# ─── KS Test Detector ─────────────────────────────────────────────────────────

class KSDriftDetector:
    """
    Kolmogorov-Smirnov test drift detector.

    Runs a two-sample KS test independently on each feature dimension.
    The KS statistic measures the maximum difference between the two
    empirical CDFs.

    Multiple testing correction:
      With 128 features, running 128 tests at α=0.05 gives ~6 false
      positives even with no drift. We apply Bonferroni correction:
      adjusted α = original α / n_features.

    Value of KS vs MMD:
      MMD tells you IF there's drift. KS tells you WHICH features drifted.
      This actionability is important for debugging root causes
      (e.g., "feature dimension 47 drifted → that corresponds to texture
       features → the new site has a different surface coating").
    """

    def __init__(
        self,
        p_threshold: float = 0.01,
        correction: str = 'bonferroni',
    ):
        self.p_threshold = p_threshold
        self.correction = correction
        self.reference_data: Optional[np.ndarray] = None

    def fit(self, reference: np.ndarray):
        self.reference_data = reference.copy()

    def test(self, test_data: np.ndarray) -> DriftResult:
        if self.reference_data is None:
            raise RuntimeError("Call fit() first")

        n_features = self.reference_data.shape[1]

        # Adjusted significance level
        if self.correction == 'bonferroni':
            alpha = self.p_threshold / n_features
        else:
            alpha = self.p_threshold

        ks_stats, p_values = [], []
        for dim in range(n_features):
            stat, pval = stats.ks_2samp(
                self.reference_data[:, dim],
                test_data[:, dim],
            )
            ks_stats.append(stat)
            p_values.append(pval)

        ks_stats  = np.array(ks_stats)
        p_values  = np.array(p_values)

        # Drift detected if ANY feature exceeds corrected threshold
        drifted_features = np.where(p_values < alpha)[0].tolist()
        drift_detected   = len(drifted_features) > 0
        max_stat         = float(ks_stats.max())

        severity = 'major' if len(drifted_features) > n_features * 0.1 else \
                   'minor' if drift_detected else 'none'

        return DriftResult(
            detector='ks',
            drift_detected=drift_detected,
            statistic=max_stat,
            p_value=float(p_values.min()),
            threshold=alpha,
            severity=severity,
            details={
                'n_drifted_features': len(drifted_features),
                'drifted_feature_indices': drifted_features[:20],  # top 20
                'mean_ks_stat': float(ks_stats.mean()),
                'correction': self.correction,
            },
        )


# ─── PSI Detector ─────────────────────────────────────────────────────────────

class PSIDriftDetector:
    """
    Population Stability Index (PSI) drift detector.

    PSI = Σ (actual% - expected%) × ln(actual% / expected%)

    Industry-standard metric from credit risk modeling, widely adopted
    for monitoring covariate shift in deployed ML models.

    Interpretation:
      PSI < 0.10:  no significant shift
      PSI 0.10-0.20: minor shift, monitor closely
      PSI > 0.20:  major shift, investigate and likely retrain

    How it works:
      1. Bin the reference data into n_bins equal-frequency bins
      2. Compute what % of reference falls in each bin
      3. Compute what % of test data falls in each bin
      4. PSI measures the divergence between these two distributions

    PSI is essentially a discretized KL divergence.
    It's computed on each feature dimension and averaged.
    """

    def __init__(
        self,
        n_bins: int = 10,
        no_shift_threshold: float = 0.10,
        minor_shift_threshold: float = 0.20,
    ):
        self.n_bins = n_bins
        self.no_shift_threshold = no_shift_threshold
        self.minor_shift_threshold = minor_shift_threshold
        self._bin_edges: Optional[np.ndarray] = None
        self._reference_proportions: Optional[np.ndarray] = None

    def fit(self, reference: np.ndarray):
        """
        Compute reference bin edges and proportions.
        Bins are equal-frequency (quantile-based) so each bin
        has roughly the same number of reference samples.
        """
        n_features = reference.shape[1]
        self._bin_edges = []
        self._reference_proportions = []

        for dim in range(n_features):
            col = reference[:, dim]
            # Equal-frequency binning via quantiles
            quantiles = np.linspace(0, 100, self.n_bins + 1)
            edges = np.percentile(col, quantiles)
            edges = np.unique(edges)  # remove duplicate edges
            if len(edges) < 2:
                edges = np.array([col.min() - 1e-8, col.max() + 1e-8])

            counts, _ = np.histogram(col, bins=edges)
            proportions = counts / counts.sum()
            proportions = np.clip(proportions, 1e-6, None)  # avoid log(0)
            proportions /= proportions.sum()

            self._bin_edges.append(edges)
            self._reference_proportions.append(proportions)

    def _compute_psi_1d(
        self,
        test_col: np.ndarray,
        edges: np.ndarray,
        ref_proportions: np.ndarray,
    ) -> float:
        """PSI for a single feature dimension."""
        counts, _ = np.histogram(test_col, bins=edges)
        test_proportions = counts / max(counts.sum(), 1)
        test_proportions = np.clip(test_proportions, 1e-6, None)
        test_proportions /= test_proportions.sum()

        # PSI formula
        psi = np.sum(
            (test_proportions - ref_proportions)
            * np.log(test_proportions / ref_proportions)
        )
        return float(max(psi, 0))

    def test(self, test_data: np.ndarray) -> DriftResult:
        if self._bin_edges is None:
            raise RuntimeError("Call fit() first")

        n_features = test_data.shape[1]
        psi_per_feature = []

        for dim in range(min(n_features, len(self._bin_edges))):
            psi = self._compute_psi_1d(
                test_data[:, dim],
                self._bin_edges[dim],
                self._reference_proportions[dim],
            )
            psi_per_feature.append(psi)

        mean_psi = float(np.mean(psi_per_feature))
        max_psi  = float(np.max(psi_per_feature))

        drift_detected = mean_psi > self.no_shift_threshold
        severity = 'major' if mean_psi > self.minor_shift_threshold else \
                   'minor' if drift_detected else 'none'

        return DriftResult(
            detector='psi',
            drift_detected=drift_detected,
            statistic=mean_psi,
            p_value=None,  # PSI has no p-value
            threshold=self.no_shift_threshold,
            severity=severity,
            details={
                'mean_psi': mean_psi,
                'max_psi': max_psi,
                'n_features_above_threshold': int(
                    np.sum(np.array(psi_per_feature) > self.no_shift_threshold)
                ),
                'psi_minor_threshold': self.no_shift_threshold,
                'psi_major_threshold': self.minor_shift_threshold,
            },
        )


# ─── CUSUM Detector ───────────────────────────────────────────────────────────

class CUSUMDriftDetector:
    """
    Cumulative Sum (CUSUM) sequential change-point detector.

    Unlike the other detectors which compare batch-to-batch,
    CUSUM is designed for sequential (streaming) data. It maintains
    a running cumulative sum and raises an alarm when the sum
    exceeds a threshold.

    CUSUM is particularly good at detecting GRADUAL drift:
      Scenario: a production sensor slowly drifts over weeks.
      Batch KS tests might miss it (each window looks only slightly different).
      CUSUM accumulates the small differences → eventually triggers an alarm.

    Algorithm (one-sided, upward):
      S_0 = 0
      S_t = max(0, S_{t-1} + (x_t - μ_0 - k))
      where:
        μ_0 = target mean (reference distribution mean)
        k   = allowance parameter = σ · std_multiplier / 2
      Alarm when S_t > threshold H.

    We monitor the mean prediction confidence as the tracked statistic.
    A drop in confidence indicates the model is less certain → distribution shift.
    """

    def __init__(
        self,
        target_mean: float = 0.0,
        std_multiplier: float = 1.0,
        threshold: float = 5.0,
    ):
        self.target_mean = target_mean
        self.std_multiplier = std_multiplier
        self.threshold = threshold
        self._cusum_pos = 0.0   # upward CUSUM (detects increase)
        self._cusum_neg = 0.0   # downward CUSUM (detects decrease)
        self._reference_std: float = 1.0
        self._n_obs = 0
        self._history: List[float] = []

    def fit(self, reference: np.ndarray):
        """Fit on reference distribution statistics."""
        # Monitor the first principal component's distribution
        # (reduces high-dim data to a scalar we can apply CUSUM to)
        from sklearn.decomposition import PCA
        if reference.shape[1] > 1:
            pca = PCA(n_components=1)
            scores = pca.fit_transform(reference).flatten()
        else:
            scores = reference.flatten()

        self.target_mean   = float(np.mean(scores))
        self._reference_std = float(np.std(scores)) + 1e-8
        self._cusum_pos = 0.0
        self._cusum_neg = 0.0
        self._n_obs = 0
        self._history = []

    def update(self, value: float) -> DriftResult:
        """
        Update CUSUM with a single new observation.
        Call this for each new data point in streaming mode.
        """
        k = self.std_multiplier * self._reference_std / 2  # allowance
        deviation = (value - self.target_mean) / self._reference_std

        self._cusum_pos = max(0, self._cusum_pos + deviation - k)
        self._cusum_neg = max(0, self._cusum_neg - deviation - k)
        self._n_obs += 1
        self._history.append(value)

        max_cusum = max(self._cusum_pos, self._cusum_neg)
        drift_detected = max_cusum > self.threshold

        if drift_detected:
            self._cusum_pos = 0.0  # reset after alarm
            self._cusum_neg = 0.0

        severity = 'major' if max_cusum > self.threshold * 2 else \
                   'minor' if drift_detected else 'none'

        return DriftResult(
            detector='cusum',
            drift_detected=drift_detected,
            statistic=float(max_cusum),
            p_value=None,
            threshold=self.threshold,
            severity=severity,
            details={
                'cusum_pos': self._cusum_pos,
                'cusum_neg': self._cusum_neg,
                'n_observations': self._n_obs,
                'current_value': value,
                'target_mean': self.target_mean,
            },
        )

    def test(self, test_data: np.ndarray) -> DriftResult:
        """Batch mode: process all test_data points sequentially."""
        if test_data.ndim > 1:
            from sklearn.decomposition import PCA
            if test_data.shape[1] > 1:
                pca = PCA(n_components=1)
                scores = pca.fit_transform(test_data).flatten()
            else:
                scores = test_data.flatten()
        else:
            scores = test_data

        result = None
        for val in scores:
            result = self.update(float(val))
        return result or DriftResult(
            detector='cusum', drift_detected=False,
            statistic=0.0, p_value=None, threshold=self.threshold, severity='none',
        )


# ─── Prediction Drift Detector ────────────────────────────────────────────────

class PredictionDriftDetector:
    """
    Monitors the distribution of model predictions over time.

    A shift in prediction distribution (e.g., model starts predicting
    "defect" for 80% of samples instead of the expected 20%) is an
    early warning sign BEFORE ground truth labels arrive.

    Uses chi-square test to compare binned prediction distributions.
    """

    def __init__(self, p_threshold: float = 0.05, n_bins: int = 10):
        self.p_threshold = p_threshold
        self.n_bins = n_bins
        self._reference_hist: Optional[np.ndarray] = None
        self._bin_edges: Optional[np.ndarray] = None

    def fit(self, reference_predictions: np.ndarray):
        """Fit on reference prediction probabilities."""
        self._bin_edges = np.linspace(0, 1, self.n_bins + 1)
        counts, _ = np.histogram(reference_predictions, bins=self._bin_edges)
        self._reference_hist = counts / counts.sum()

    def test(self, test_predictions: np.ndarray) -> DriftResult:
        if self._reference_hist is None:
            raise RuntimeError("Call fit() first")

        counts, _ = np.histogram(test_predictions, bins=self._bin_edges)
        test_hist = counts / max(counts.sum(), 1)

        # Chi-square test comparing observed (test) to expected (reference)
        expected = self._reference_hist * counts.sum()
        expected = np.clip(expected, 1e-6, None)

        stat, p_value = stats.chisquare(f_obs=counts, f_exp=expected)
        drift_detected = p_value < self.p_threshold
        severity = 'major' if p_value < self.p_threshold / 10 else \
                   'minor' if drift_detected else 'none'

        return DriftResult(
            detector='prediction_drift',
            drift_detected=drift_detected,
            statistic=float(stat),
            p_value=float(p_value),
            threshold=self.p_threshold,
            severity=severity,
            details={
                'reference_mean_pred': float(np.dot(
                    self._reference_hist,
                    (self._bin_edges[:-1] + self._bin_edges[1:]) / 2
                )),
                'test_mean_pred': float(test_predictions.mean()),
                'test_std_pred': float(test_predictions.std()),
            },
        )


# ─── Ensemble Drift Checker ───────────────────────────────────────────────────

class DriftDetectionSuite:
    """
    Runs all configured detectors and aggregates results.
    This is what the monitoring daemon calls.
    """

    def __init__(self, config: dict):
        self.config = config['drift']
        self.detectors: Dict = {}

    def fit(self, reference_features: np.ndarray, reference_predictions: np.ndarray):
        """Initialize all detectors with reference data."""
        drift_cfg = self.config['detectors']

        if drift_cfg['mmd']['enabled']:
            d = MMDDriftDetector(
                p_threshold=drift_cfg['mmd']['p_threshold'],
                n_permutations=drift_cfg['mmd']['n_permutations'],
            )
            d.fit(reference_features)
            self.detectors['mmd'] = d

        if drift_cfg['ks']['enabled']:
            d = KSDriftDetector(
                p_threshold=drift_cfg['ks']['p_threshold'],
                correction=drift_cfg['ks']['correction'],
            )
            d.fit(reference_features)
            self.detectors['ks'] = d

        if drift_cfg['psi']['enabled']:
            d = PSIDriftDetector(
                n_bins=drift_cfg['psi']['n_bins'],
                no_shift_threshold=drift_cfg['psi']['threshold']['no_shift'],
                minor_shift_threshold=drift_cfg['psi']['threshold']['minor_shift'],
            )
            d.fit(reference_features)
            self.detectors['psi'] = d

        if drift_cfg['cusum']['enabled']:
            d = CUSUMDriftDetector(
                threshold=drift_cfg['cusum']['threshold'],
            )
            d.fit(reference_features)
            self.detectors['cusum'] = d

        if drift_cfg['prediction']['enabled']:
            d = PredictionDriftDetector(
                p_threshold=drift_cfg['prediction']['p_threshold'],
            )
            d.fit(reference_predictions)
            self.detectors['prediction'] = d

        import json as _json
        print(f"Drift suite initialized with detectors: {list(self.detectors.keys())}")

    def test(
        self,
        test_features: np.ndarray,
        test_predictions: np.ndarray,
    ) -> AggregatedDriftResult:
        """Run all detectors and aggregate results."""
        import time as _time

        results = []
        for name, detector in self.detectors.items():
            if name == 'prediction':
                result = detector.test(test_predictions)
            else:
                result = detector.test(test_features)
            results.append(result)

        triggered = [r.detector for r in results if r.drift_detected]
        severities = [r.severity for r in results if r.drift_detected]
        overall_severity = 'major' if 'major' in severities else \
                           'minor' if 'minor' in severities else 'none'

        return AggregatedDriftResult(
            timestamp=_time.time(),
            window_size=len(test_features),
            n_reference=len(self.detectors.get('mmd', type('', (), {'reference_data': np.array([])})()).reference_data) if 'mmd' in self.detectors else 0,
            results=results,
            any_drift_detected=len(triggered) > 0,
            severity=overall_severity,
            detectors_triggered=triggered,
        )
