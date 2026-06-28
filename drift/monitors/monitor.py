"""
drift/monitors/monitor.py

Drift monitoring daemon.

Runs as a background process alongside the inference API.
Every `poll_interval_seconds` it:
  1. Reads new predictions from the prediction log
  2. Extracts features from new images
  3. Runs the drift detection suite
  4. Fires alerts if drift is detected
  5. Triggers retraining if conditions are met

Architecture:
  ┌─────────────┐    predictions.jsonl    ┌──────────────────┐
  │  Inference  │ ────────────────────►  │ Drift Monitor    │
  │  API        │                         │ (this file)      │
  └─────────────┘                         │                  │
                                          │  MMD + KS + PSI  │
                                          │  + CUSUM + Pred  │
                                          └────────┬─────────┘
                                                   │
                                         ┌─────────▼─────────┐
                                         │   Drift Alert?     │
                                         └─────────┬──────────┘
                                              Yes  │
                                         ┌─────────▼─────────┐
                                         │  Retrain Trigger   │
                                         │ (if conditions met)│
                                         └────────────────────┘
"""

import json
import time
import logging
import schedule
import threading
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Dict, Optional

import yaml

from drift.detectors.detectors import DriftDetectionSuite, AggregatedDriftResult

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s"
)


# ─── Prediction Log Reader ────────────────────────────────────────────────────

class PredictionLogReader:
    """
    Reads new prediction records from the JSONL prediction log.
    Tracks read position so each run only processes NEW records.

    Log format (one JSON per line):
        {"timestamp": 1700000000.0, "image_path": "...", "prediction": 0.87,
         "embedding": [0.1, 0.2, ...], "model_version": "v1234"}
    """

    def __init__(self, log_path: str):
        self.log_path = Path(log_path)
        self._last_position = 0   # byte position in file

    def read_new(self, max_records: int = 1000) -> List[dict]:
        """Read new records since last call."""
        if not self.log_path.exists():
            return []

        records = []
        with open(self.log_path, 'r') as f:
            f.seek(self._last_position)
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
                if len(records) >= max_records:
                    break
            self._last_position = f.tell()

        return records

    def read_window(self, n: int = 200) -> List[dict]:
        """Read the last n records (sliding window)."""
        if not self.log_path.exists():
            return []
        all_records = []
        with open(self.log_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        all_records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return all_records[-n:]


# ─── Alert Router ─────────────────────────────────────────────────────────────

class AlertRouter:
    """
    Routes drift alerts to configured output channels.
    Implements cooldown: don't re-alert within cooldown_minutes.
    """

    def __init__(self, config: dict):
        self.channels   = config['drift']['alerts']['channels']
        self.cooldown   = timedelta(minutes=config['drift']['alerts']['cooldown_minutes'])
        self._last_alert: Optional[datetime] = None

    def send(self, result: AggregatedDriftResult):
        """Send alert if cooldown has expired."""
        now = datetime.now()
        if self._last_alert and (now - self._last_alert) < self.cooldown:
            logger.info(
                f"Alert suppressed (cooldown: "
                f"{(self.cooldown - (now - self._last_alert)).seconds // 60}m remaining)"
            )
            return

        alert_payload = {
            'timestamp': datetime.utcnow().isoformat(),
            'severity': result.severity,
            'detectors_triggered': result.detectors_triggered,
            'window_size': result.window_size,
            'details': {r.detector: r.to_dict() for r in result.results if r.drift_detected},
        }

        for channel in self.channels:
            self._route(channel, alert_payload, result)

        self._last_alert = now

    def _route(self, channel: dict, payload: dict, result: AggregatedDriftResult):
        ch_type = channel.get('type')

        if ch_type == 'log':
            level = channel.get('level', 'WARNING').upper()
            msg = (
                f"DRIFT DETECTED | Severity: {result.severity.upper()} | "
                f"Triggered: {result.detectors_triggered} | "
                f"Window: {result.window_size} samples"
            )
            getattr(logger, level.lower(), logger.warning)(msg)

        elif ch_type == 'file':
            path = Path(channel['path'])
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, 'a') as f:
                f.write(json.dumps(payload) + '\n')

        elif ch_type == 'webhook':
            import urllib.request
            import urllib.error
            data = json.dumps(payload).encode('utf-8')
            req  = urllib.request.Request(
                channel['url'],
                data=data,
                headers={'Content-Type': 'application/json'},
                method='POST',
            )
            try:
                urllib.request.urlopen(req, timeout=5)
            except urllib.error.URLError as e:
                logger.error(f"Webhook alert failed: {e}")


# ─── Retraining Trigger ───────────────────────────────────────────────────────

class RetrainingTrigger:
    """
    Determines whether drift conditions warrant triggering a retraining run.
    Implements guardrails to prevent runaway retraining loops.

    Conditions for triggering:
      1. A configured detector has detected major drift
      2. Enough new samples have accumulated since last retrain
      3. Last retrain was more than max_frequency_hours ago

    When triggered, runs the training pipeline as a subprocess.
    In production this would dispatch to an orchestrator (Airflow, Prefect).
    """

    def __init__(self, config: dict):
        trigger_cfg = config['drift']['triggers']
        self.enabled           = trigger_cfg['auto_retrain']['enabled']
        self.conditions        = trigger_cfg['auto_retrain']['conditions']
        self.min_new_samples   = trigger_cfg['auto_retrain']['min_new_samples']
        self.max_freq_hours    = trigger_cfg['auto_retrain']['max_retrain_frequency_hours']
        self.pipeline_script   = trigger_cfg.get('pipeline_script', 'scripts/run_pipeline.py')
        self.pipeline_config   = trigger_cfg.get('config', 'configs/pipeline_config.yaml')
        self._last_retrain_time: Optional[float] = None
        self._samples_since_retrain: int = 0

    def update_sample_count(self, n_new: int):
        self._samples_since_retrain += n_new

    def should_retrain(self, drift_result: AggregatedDriftResult) -> Tuple[bool, str]:
        """
        Evaluate whether retraining should be triggered.
        Returns (should_retrain, reason).
        """
        if not self.enabled:
            return False, "auto-retrain disabled"

        # Check frequency guard
        if self._last_retrain_time is not None:
            hours_since = (time.time() - self._last_retrain_time) / 3600
            if hours_since < self.max_freq_hours:
                return False, f"retraining too recent ({hours_since:.1f}h < {self.max_freq_hours}h)"

        # Check sample count guard
        if self._samples_since_retrain < self.min_new_samples:
            return False, (
                f"insufficient new samples "
                f"({self._samples_since_retrain} < {self.min_new_samples})"
            )

        # Check drift conditions
        triggered_detectors = set(drift_result.detectors_triggered)
        for condition in self.conditions:
            det_name = condition['detector']
            severity = condition['severity']
            if det_name in triggered_detectors:
                for r in drift_result.results:
                    if r.detector == det_name and r.severity == severity:
                        return True, (
                            f"{det_name} detected {severity} drift "
                            f"(stat={r.statistic:.4f})"
                        )

        return False, "drift conditions not met"

    def trigger(self, reason: str):
        """Launch the retraining pipeline."""
        logger.warning(f"RETRAINING TRIGGERED: {reason}")
        self._last_retrain_time = time.time()
        self._samples_since_retrain = 0

        import subprocess
        cmd = ['python', self.pipeline_script, '--config', self.pipeline_config]
        logger.info(f"Launching pipeline: {' '.join(cmd)}")
        try:
            subprocess.Popen(cmd)   # non-blocking
        except Exception as e:
            logger.error(f"Failed to launch retraining pipeline: {e}")


# Fix import
from typing import Tuple


# ─── Drift Monitor Daemon ─────────────────────────────────────────────────────

class DriftMonitor:
    """
    Main monitoring daemon.
    Loads reference data, initializes detectors, then polls for new data.
    """

    def __init__(self, config_path: str):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        mon_cfg = self.config['monitor']
        self.prediction_log_path = mon_cfg['prediction_log']
        self.reference_data_path = mon_cfg['reference_data']
        self.poll_interval       = mon_cfg['poll_interval_seconds']
        self.output_dir          = Path(mon_cfg['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize components
        self.log_reader     = PredictionLogReader(self.prediction_log_path)
        self.alert_router   = AlertRouter(self.config)
        self.retrain_trigger = RetrainingTrigger(self.config)

        # Load reference embeddings and init detectors
        self.drift_suite = None
        self._buffer: List[dict] = []   # incoming records buffer
        self._window_size = self.config['detectors']['mmd'].get('window_size', 200)

    def _initialize_detectors(self):
        """Load reference data and fit all detectors."""
        ref_path = Path(self.reference_data_path)
        if not ref_path.exists():
            logger.warning(f"Reference data not found: {ref_path}. Monitoring paused.")
            return

        logger.info(f"Loading reference embeddings from {ref_path}")
        reference_features = np.load(ref_path)

        # Simulate reference predictions (in prod these come from training logs)
        rng = np.random.default_rng(42)
        reference_predictions = rng.beta(2, 5, size=len(reference_features))

        self.drift_suite = DriftDetectionSuite(
            {'drift': self.config['detectors']}
        )
        # Rebuild config for suite
        full_config = {'drift': {'detectors': self.config['detectors']}}
        self.drift_suite = DriftDetectionSuite(full_config)
        self.drift_suite.fit(reference_features, reference_predictions)
        logger.info("Drift detectors initialized and ready")

    def _check_drift(self):
        """Read new predictions and run drift checks."""
        if self.drift_suite is None:
            self._initialize_detectors()
            if self.drift_suite is None:
                return

        # Read new records into buffer
        new_records = self.log_reader.read_new()
        if new_records:
            self._buffer.extend(new_records)
            self.retrain_trigger.update_sample_count(len(new_records))
            logger.debug(f"Read {len(new_records)} new records (buffer: {len(self._buffer)})")

        # Only test when we have a full window
        if len(self._buffer) < self._window_size:
            return

        window = self._buffer[-self._window_size:]
        self._buffer = self._buffer[-self._window_size:]   # sliding window

        # Extract features and predictions from window
        embeddings = []
        predictions = []
        for rec in window:
            if 'embedding' in rec:
                embeddings.append(rec['embedding'])
            if 'prediction' in rec:
                predictions.append(rec['prediction'])

        if not embeddings:
            logger.warning("No embeddings found in prediction log records")
            return

        X_window = np.array(embeddings, dtype=np.float32)
        y_window = np.array(predictions, dtype=np.float32)

        # Run drift detection
        result = self.drift_suite.test(X_window, y_window)

        # Log result
        result_path = self.output_dir / f"drift_{int(time.time())}.json"
        with open(result_path, 'w') as f:
            json.dump(result.to_dict(), f, indent=2)

        if result.any_drift_detected:
            logger.warning(
                f"Drift detected! Severity={result.severity}, "
                f"Detectors={result.detectors_triggered}"
            )
            self.alert_router.send(result)

            should_retrain, reason = self.retrain_trigger.should_retrain(result)
            if should_retrain:
                self.retrain_trigger.trigger(reason)
            else:
                logger.info(f"Retraining not triggered: {reason}")
        else:
            logger.info(
                f"No drift detected | "
                f"MMD stat: {next((r.statistic for r in result.results if r.detector=='mmd'), 'N/A'):.4f} | "
                f"PSI: {next((r.statistic for r in result.results if r.detector=='psi'), 'N/A'):.4f}"
            )

    def run(self):
        """Start the monitoring daemon."""
        logger.info("=" * 60)
        logger.info("Drift Monitor starting")
        logger.info(f"  Poll interval: {self.poll_interval}s")
        logger.info(f"  Window size: {self._window_size} samples")
        logger.info("=" * 60)

        self._initialize_detectors()
        schedule.every(self.poll_interval).seconds.do(self._check_drift)

        logger.info("Monitor running. Press Ctrl+C to stop.")
        try:
            while True:
                schedule.run_pending()
                time.sleep(1)
        except KeyboardInterrupt:
            logger.info("Monitor stopped.")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/drift_config.yaml')
    args = parser.parse_args()
    DriftMonitor(args.config).run()


if __name__ == '__main__':
    main()
