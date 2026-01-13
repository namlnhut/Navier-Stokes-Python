"""
Logging utilities for tracking training progress and metrics.
"""

import json
import csv
import time
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime

from config.config import RESULTS_DIR, logger


class MetricsLogger:
    """
    Logger for tracking training and evaluation metrics.
    """

    def __init__(self, log_name: str = "training", save_dir: Optional[str] = None):
        """
        Initialize metrics logger.

        Args:
            log_name: Name of the log file
            save_dir: Directory to save logs (default: RESULTS_DIR)
        """
        self.log_name = log_name
        self.save_dir = Path(save_dir) if save_dir else RESULTS_DIR
        self.save_dir.mkdir(exist_ok=True, parents=True)

        self.metrics_history = {}
        self.start_time = time.time()

    def log_metric(self, metric_name: str, value: float, step: Optional[int] = None):
        """
        Log a single metric value.

        Args:
            metric_name: Name of the metric
            value: Value to log
            step: Training step/epoch (optional)
        """
        if metric_name not in self.metrics_history:
            self.metrics_history[metric_name] = []

        entry = {'value': value, 'timestamp': time.time()}
        if step is not None:
            entry['step'] = step

        self.metrics_history[metric_name].append(entry)

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None):
        """
        Log multiple metrics at once.

        Args:
            metrics: Dictionary of metric_name -> value
            step: Training step/epoch (optional)
        """
        for metric_name, value in metrics.items():
            self.log_metric(metric_name, value, step)

    def log_epoch(self, epoch: int, metrics: Dict[str, float], log_to_console: bool = True):
        """
        Log metrics for an epoch.

        Args:
            epoch: Epoch number
            metrics: Dictionary of metrics
            log_to_console: Whether to print to console
        """
        self.log_metrics(metrics, step=epoch)

        if log_to_console:
            elapsed = time.time() - self.start_time
            metrics_str = " | ".join([f"{k}: {v:.4e}" for k, v in metrics.items()])
            logger.info(f"Epoch {epoch} ({elapsed:.1f}s) | {metrics_str}")

    def get_metric_history(self, metric_name: str) -> List[Dict[str, Any]]:
        """
        Get history for a specific metric.

        Args:
            metric_name: Name of the metric

        Returns:
            List of metric entries
        """
        return self.metrics_history.get(metric_name, [])

    def get_last_metric(self, metric_name: str) -> Optional[float]:
        """
        Get the last logged value for a metric.

        Args:
            metric_name: Name of the metric

        Returns:
            Last metric value or None
        """
        history = self.get_metric_history(metric_name)
        return history[-1]['value'] if history else None

    def save_to_json(self, filename: Optional[str] = None):
        """
        Save metrics history to JSON file.

        Args:
            filename: Name of the file (default: {log_name}_metrics.json)
        """
        if filename is None:
            filename = f"{self.log_name}_metrics.json"

        filepath = self.save_dir / filename
        with open(filepath, 'w') as f:
            json.dump(self.metrics_history, f, indent=4)

        logger.info(f"Metrics saved to {filepath}")
        return filepath

    def save_to_csv(self, filename: Optional[str] = None):
        """
        Save metrics history to CSV file.

        Args:
            filename: Name of the file (default: {log_name}_metrics.csv)
        """
        if filename is None:
            filename = f"{self.log_name}_metrics.csv"

        filepath = self.save_dir / filename

        # Flatten metrics history for CSV
        rows = []
        for metric_name, entries in self.metrics_history.items():
            for entry in entries:
                row = {'metric': metric_name, **entry}
                rows.append(row)

        if rows:
            fieldnames = list(rows[0].keys())
            with open(filepath, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)

            logger.info(f"Metrics saved to {filepath}")

        return filepath

    def summary(self) -> Dict[str, Any]:
        """
        Get summary statistics for all metrics.

        Returns:
            Dictionary with summary statistics
        """
        summary = {}
        for metric_name, entries in self.metrics_history.items():
            values = [e['value'] for e in entries]
            if values:
                summary[metric_name] = {
                    'count': len(values),
                    'min': min(values),
                    'max': max(values),
                    'mean': sum(values) / len(values),
                    'last': values[-1]
                }
        return summary

    def save_to_txt(self, filename: Optional[str] = None):
        """
        Save metrics history to a formatted text file.

        Args:
            filename: Name of the file (default: {log_name}_metrics.txt)
        """
        if filename is None:
            filename = f"{self.log_name}_metrics.txt"

        filepath = self.save_dir / filename

        with open(filepath, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write(f"METRICS LOG: {self.log_name}\n")
            f.write("=" * 80 + "\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total Duration: {time.time() - self.start_time:.2f}s\n")
            f.write("=" * 80 + "\n\n")

            # Summary statistics
            summary = self.summary()
            if summary:
                f.write("SUMMARY STATISTICS\n")
                f.write("-" * 80 + "\n")
                for metric_name, stats in summary.items():
                    f.write(f"\n{metric_name}:\n")
                    f.write(f"  Count:   {stats['count']}\n")
                    f.write(f"  Min:     {stats['min']:.6e}\n")
                    f.write(f"  Max:     {stats['max']:.6e}\n")
                    f.write(f"  Mean:    {stats['mean']:.6e}\n")
                    f.write(f"  Last:    {stats['last']:.6e}\n")
                f.write("\n" + "=" * 80 + "\n\n")

            # Detailed history
            f.write("DETAILED HISTORY\n")
            f.write("-" * 80 + "\n\n")

            # Get all unique steps
            all_steps = set()
            for entries in self.metrics_history.values():
                for entry in entries:
                    if 'step' in entry:
                        all_steps.add(entry['step'])

            if all_steps:
                all_steps = sorted(all_steps)
                # Write step-by-step
                for step in all_steps:
                    f.write(f"Step {step}:\n")
                    for metric_name, entries in self.metrics_history.items():
                        for entry in entries:
                            if entry.get('step') == step:
                                f.write(f"  {metric_name:20s}: {entry['value']:.6e}\n")
                    f.write("\n")
            else:
                # Write all metrics without steps
                for metric_name, entries in self.metrics_history.items():
                    f.write(f"\n{metric_name}:\n")
                    for i, entry in enumerate(entries):
                        f.write(f"  [{i}] {entry['value']:.6e} (t={entry['timestamp']:.2f})\n")

            f.write("=" * 80 + "\n")

        logger.info(f"Metrics saved to text file: {filepath}")
        return filepath


class ExperimentLogger:
    """
    Logger for tracking entire experiments with hyperparameters and results.
    """

    def __init__(self, experiment_name: str, save_dir: Optional[str] = None):
        """
        Initialize experiment logger.

        Args:
            experiment_name: Name of the experiment
            save_dir: Directory to save logs (default: RESULTS_DIR)
        """
        self.experiment_name = experiment_name
        self.save_dir = Path(save_dir) if save_dir else RESULTS_DIR
        self.save_dir.mkdir(exist_ok=True, parents=True)

        self.experiment_data = {
            'experiment_name': experiment_name,
            'start_time': datetime.now().isoformat(),
            'hyperparameters': {},
            'metrics': {},
            'results': {},
            'metadata': {}
        }

    def log_hyperparameters(self, hyperparams: Dict[str, Any]):
        """
        Log hyperparameters for the experiment.

        Args:
            hyperparams: Dictionary of hyperparameters
        """
        self.experiment_data['hyperparameters'] = hyperparams
        logger.info(f"Logged hyperparameters: {hyperparams}")

    def log_results(self, results: Dict[str, Any]):
        """
        Log final results of the experiment.

        Args:
            results: Dictionary of results
        """
        self.experiment_data['results'] = results
        logger.info(f"Logged results: {results}")

    def log_metadata(self, metadata: Dict[str, Any]):
        """
        Log additional metadata.

        Args:
            metadata: Dictionary of metadata
        """
        self.experiment_data['metadata'].update(metadata)

    def finalize(self, save: bool = True) -> Dict[str, Any]:
        """
        Finalize the experiment and optionally save.

        Args:
            save: Whether to save to file

        Returns:
            Complete experiment data
        """
        self.experiment_data['end_time'] = datetime.now().isoformat()

        # Calculate duration
        start = datetime.fromisoformat(self.experiment_data['start_time'])
        end = datetime.fromisoformat(self.experiment_data['end_time'])
        duration = (end - start).total_seconds()
        self.experiment_data['duration_seconds'] = duration

        if save:
            self.save()

        return self.experiment_data

    def save(self, filename: Optional[str] = None):
        """
        Save experiment data to JSON file.

        Args:
            filename: Name of the file (default: {experiment_name}_log.json)
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{self.experiment_name}_{timestamp}.json"

        filepath = self.save_dir / filename
        with open(filepath, 'w') as f:
            json.dump(self.experiment_data, f, indent=4, default=str)

        logger.info(f"Experiment log saved to {filepath}")
        return filepath

    def save_to_txt(self, filename: Optional[str] = None):
        """
        Save experiment data to a formatted text file.

        Args:
            filename: Name of the file (default: {experiment_name}_report.txt)
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{self.experiment_name}_{timestamp}_report.txt"

        filepath = self.save_dir / filename

        with open(filepath, 'w') as f:
            # Header
            f.write("=" * 80 + "\n")
            f.write(f"EXPERIMENT REPORT: {self.experiment_data['experiment_name']}\n")
            f.write("=" * 80 + "\n\n")

            # Timing information
            f.write("TIMING INFORMATION\n")
            f.write("-" * 80 + "\n")
            f.write(f"Start Time:  {self.experiment_data.get('start_time', 'N/A')}\n")
            f.write(f"End Time:    {self.experiment_data.get('end_time', 'N/A')}\n")
            if 'duration_seconds' in self.experiment_data:
                duration = self.experiment_data['duration_seconds']
                hours = int(duration // 3600)
                minutes = int((duration % 3600) // 60)
                seconds = duration % 60
                f.write(f"Duration:    {hours}h {minutes}m {seconds:.2f}s ({duration:.2f}s total)\n")
            f.write("\n")

            # Hyperparameters
            if self.experiment_data['hyperparameters']:
                f.write("=" * 80 + "\n")
                f.write("HYPERPARAMETERS\n")
                f.write("=" * 80 + "\n")
                for key, value in self.experiment_data['hyperparameters'].items():
                    f.write(f"  {key:25s}: {value}\n")
                f.write("\n")

            # Results
            if self.experiment_data['results']:
                f.write("=" * 80 + "\n")
                f.write("RESULTS\n")
                f.write("=" * 80 + "\n")
                self._write_dict_recursive(f, self.experiment_data['results'], indent=2)
                f.write("\n")

            # Metrics
            if self.experiment_data['metrics']:
                f.write("=" * 80 + "\n")
                f.write("METRICS\n")
                f.write("=" * 80 + "\n")
                self._write_dict_recursive(f, self.experiment_data['metrics'], indent=2)
                f.write("\n")

            # Metadata
            if self.experiment_data['metadata']:
                f.write("=" * 80 + "\n")
                f.write("METADATA\n")
                f.write("=" * 80 + "\n")
                for key, value in self.experiment_data['metadata'].items():
                    f.write(f"  {key:25s}: {value}\n")
                f.write("\n")

            f.write("=" * 80 + "\n")
            f.write("END OF REPORT\n")
            f.write("=" * 80 + "\n")

        logger.info(f"Experiment report saved to {filepath}")
        return filepath

    def _write_dict_recursive(self, f, data, indent=0):
        """Helper to write nested dictionaries to text file."""
        indent_str = " " * indent
        if isinstance(data, dict):
            for key, value in data.items():
                if isinstance(value, (dict, list)):
                    f.write(f"{indent_str}{key}:\n")
                    self._write_dict_recursive(f, value, indent + 2)
                else:
                    f.write(f"{indent_str}{key:25s}: {value}\n")
        elif isinstance(data, list):
            for i, item in enumerate(data):
                if isinstance(item, (dict, list)):
                    f.write(f"{indent_str}[{i}]:\n")
                    self._write_dict_recursive(f, item, indent + 2)
                else:
                    f.write(f"{indent_str}[{i}]: {item}\n")


class ProgressTracker:
    """
    Simple progress tracker for training loops.
    """

    def __init__(self, total_steps: int, log_interval: int = 10):
        """
        Initialize progress tracker.

        Args:
            total_steps: Total number of steps/epochs
            log_interval: Interval for logging progress
        """
        self.total_steps = total_steps
        self.log_interval = log_interval
        self.current_step = 0
        self.start_time = time.time()

    def update(self, step: Optional[int] = None):
        """
        Update progress.

        Args:
            step: Current step (if None, increments by 1)
        """
        if step is not None:
            self.current_step = step
        else:
            self.current_step += 1

        if self.current_step % self.log_interval == 0 or self.current_step == self.total_steps:
            self._log_progress()

    def _log_progress(self):
        """Log current progress."""
        elapsed = time.time() - self.start_time
        progress = self.current_step / self.total_steps * 100

        if self.current_step > 0:
            time_per_step = elapsed / self.current_step
            remaining = (self.total_steps - self.current_step) * time_per_step
            eta_str = f"ETA: {remaining:.0f}s"
        else:
            eta_str = "ETA: N/A"

        logger.info(f"Progress: {self.current_step}/{self.total_steps} ({progress:.1f}%) | "
                   f"Elapsed: {elapsed:.1f}s | {eta_str}")


class TrainingReporter:
    """
    Comprehensive training report generator.
    Combines metrics, hyperparameters, and evaluation results into detailed text reports.
    """

    def __init__(self, save_dir: Optional[str] = None):
        """
        Initialize training reporter.

        Args:
            save_dir: Directory to save reports (default: RESULTS_DIR)
        """
        self.save_dir = Path(save_dir) if save_dir else RESULTS_DIR
        self.save_dir.mkdir(exist_ok=True, parents=True)

    def generate_training_report(self,
                                 hyperparams: Dict[str, Any],
                                 train_history: Dict[str, List[float]],
                                 eval_metrics: Dict[str, Any],
                                 duration: float,
                                 model_path: str,
                                 additional_info: Optional[Dict[str, Any]] = None,
                                 filename: Optional[str] = None) -> Path:
        """
        Generate a comprehensive training report.

        Args:
            hyperparams: Training hyperparameters
            train_history: Training history (losses, accuracy, etc.)
            eval_metrics: Evaluation metrics
            duration: Training duration in seconds
            model_path: Path to saved model
            additional_info: Additional information to include
            filename: Output filename (default: training_report_[timestamp].txt)

        Returns:
            Path to saved report
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"training_report_{timestamp}.txt"

        filepath = self.save_dir / filename

        with open(filepath, 'w') as f:
            self._write_header(f)
            self._write_summary(f, duration, model_path)
            self._write_hyperparameters(f, hyperparams)
            self._write_training_progress(f, train_history)
            self._write_evaluation_metrics(f, eval_metrics)

            if additional_info:
                self._write_additional_info(f, additional_info)

            self._write_footer(f)

        logger.info(f"Training report generated: {filepath}")
        return filepath

    def _write_header(self, f):
        """Write report header."""
        f.write("=" * 90 + "\n")
        f.write(" " * 20 + "NAVIER-STOKES SOLVER TRAINING REPORT\n")
        f.write("=" * 90 + "\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Model: Hybrid PINN-FNO for Navier-Stokes Equations\n")
        f.write("=" * 90 + "\n\n")

    def _write_summary(self, f, duration: float, model_path: str):
        """Write training summary."""
        hours = int(duration // 3600)
        minutes = int((duration % 3600) // 60)
        seconds = duration % 60

        f.write("TRAINING SUMMARY\n")
        f.write("-" * 90 + "\n")
        f.write(f"Training Duration:     {hours}h {minutes}m {seconds:.2f}s ({duration:.2f}s total)\n")
        f.write(f"Model Saved To:        {model_path}\n")
        f.write(f"Status:                Completed Successfully\n")
        f.write("\n")

    def _write_hyperparameters(self, f, hyperparams: Dict[str, Any]):
        """Write hyperparameters section."""
        f.write("=" * 90 + "\n")
        f.write("HYPERPARAMETERS\n")
        f.write("=" * 90 + "\n\n")

        f.write("Model Architecture:\n")
        f.write("-" * 90 + "\n")
        for key, value in hyperparams.items():
            if 'layer' in key.lower() or 'width' in key.lower() or 'mode' in key.lower():
                f.write(f"  {key:25s}: {value}\n")

        f.write("\nTraining Configuration:\n")
        f.write("-" * 90 + "\n")
        for key, value in hyperparams.items():
            if 'layer' not in key.lower() and 'width' not in key.lower() and 'mode' not in key.lower():
                f.write(f"  {key:25s}: {value}\n")
        f.write("\n")

    def _write_training_progress(self, f, train_history: Dict[str, List[float]]):
        """Write training progress section."""
        f.write("=" * 90 + "\n")
        f.write("TRAINING PROGRESS\n")
        f.write("=" * 90 + "\n\n")

        total_epochs = len(train_history.get('total_loss', []))

        # Final metrics
        f.write("Final Metrics (Last Epoch):\n")
        f.write("-" * 90 + "\n")
        for metric_name, values in train_history.items():
            if values:
                final_value = values[-1]
                f.write(f"  {metric_name:25s}: {final_value:.6e}\n")
        f.write("\n")

        # Best metrics
        f.write("Best Metrics (Across All Epochs):\n")
        f.write("-" * 90 + "\n")
        for metric_name, values in train_history.items():
            if values:
                if 'loss' in metric_name.lower():
                    best_value = min(values)
                    best_epoch = values.index(best_value)
                else:
                    best_value = max(values)
                    best_epoch = values.index(best_value)
                f.write(f"  {metric_name:25s}: {best_value:.6e} (epoch {best_epoch})\n")
        f.write("\n")

        # Loss progression summary
        if 'total_loss' in train_history:
            losses = train_history['total_loss']
            f.write("Loss Progression:\n")
            f.write("-" * 90 + "\n")
            f.write(f"  Initial Loss:          {losses[0]:.6e}\n")
            f.write(f"  Final Loss:            {losses[-1]:.6e}\n")
            f.write(f"  Improvement:           {(losses[0] - losses[-1]) / losses[0] * 100:.2f}%\n")
            f.write(f"  Total Epochs:          {total_epochs}\n")
            f.write("\n")

        # Epoch-by-epoch (sample every 10% of epochs)
        f.write("Training Milestones:\n")
        f.write("-" * 90 + "\n")
        f.write(f"{'Epoch':>8s} | {'Total Loss':>12s} | {'Data Loss':>12s} | "
                f"{'Physics Loss':>14s} | {'Accuracy':>10s}\n")
        f.write("-" * 90 + "\n")

        milestone_interval = max(total_epochs // 10, 1)
        milestones = list(range(0, total_epochs, milestone_interval))
        if milestones[-1] != total_epochs - 1:
            milestones.append(total_epochs - 1)

        for epoch in milestones:
            total_loss = train_history.get('total_loss', [0])[epoch] if epoch < len(train_history.get('total_loss', [])) else 0
            data_loss = train_history.get('data_loss', [0])[epoch] if epoch < len(train_history.get('data_loss', [])) else 0
            physics_loss = train_history.get('physics_loss', [0])[epoch] if epoch < len(train_history.get('physics_loss', [])) else 0
            accuracy = train_history.get('accuracy', [0])[epoch] if epoch < len(train_history.get('accuracy', [])) else 0

            f.write(f"{epoch:8d} | {total_loss:12.6e} | {data_loss:12.6e} | "
                   f"{physics_loss:14.6e} | {accuracy:10.4f}\n")
        f.write("\n")

    def _write_evaluation_metrics(self, f, eval_metrics: Dict[str, Any]):
        """Write evaluation metrics section."""
        f.write("=" * 90 + "\n")
        f.write("EVALUATION METRICS\n")
        f.write("=" * 90 + "\n\n")

        # Check if eval_metrics is a pandas DataFrame dict
        if isinstance(eval_metrics, dict) and 'Metric' in eval_metrics and 'Value' in eval_metrics:
            # It's from pandas to_dict
            metrics = eval_metrics['Metric']
            values = eval_metrics['Value']

            for i, (metric, value) in enumerate(zip(metrics.values() if hasattr(metrics, 'values') else metrics,
                                                    values.values() if hasattr(values, 'values') else values)):
                f.write(f"  {metric:25s}: {value}\n")
        else:
            # Generic dict
            for key, value in eval_metrics.items():
                f.write(f"  {key:25s}: {value}\n")
        f.write("\n")

        # Performance assessment
        f.write("Performance Assessment:\n")
        f.write("-" * 90 + "\n")

        # Try to extract MAE and correlation if available
        mae_value = None
        corr_value = None

        if isinstance(eval_metrics, dict):
            if 'Metric' in eval_metrics:
                metrics_list = eval_metrics['Metric']
                values_list = eval_metrics['Value']
                for i, metric in enumerate(metrics_list.values() if hasattr(metrics_list, 'values') else metrics_list):
                    if 'MAE (all)' in metric:
                        mae_str = values_list[i] if isinstance(values_list, list) else values_list.get(i, values_list[list(values_list.keys())[i]])
                        try:
                            mae_value = float(mae_str.split('e')[0] + 'e' + mae_str.split('e')[1]) if 'e' in str(mae_str) else float(mae_str)
                        except:
                            pass
                    if 'Correlation (all)' in metric:
                        corr_str = values_list[i] if isinstance(values_list, list) else values_list.get(i, values_list[list(values_list.keys())[i]])
                        try:
                            corr_value = float(corr_str)
                        except:
                            pass

        if mae_value is not None and corr_value is not None:
            if mae_value < 5e-2 and corr_value > 0.95:
                f.write("  Status:    ✓ EXCELLENT\n")
                f.write(f"  Reason:    MAE ({mae_value:.4e}) < 5e-2 threshold\n")
                f.write(f"             Correlation ({corr_value:.4f}) > 0.95 threshold\n")
                f.write("  Conclusion: Model successfully learned physics-informed patterns.\n")
            else:
                f.write("  Status:    ⚠ ACCEPTABLE\n")
                f.write(f"  Reason:    MAE: {mae_value:.4e}, Correlation: {corr_value:.4f}\n")
                f.write("  Conclusion: Model shows partial learning; consider further tuning.\n")
        else:
            f.write("  Status:    Completed\n")
        f.write("\n")

    def _write_additional_info(self, f, additional_info: Dict[str, Any]):
        """Write additional information section."""
        f.write("=" * 90 + "\n")
        f.write("ADDITIONAL INFORMATION\n")
        f.write("=" * 90 + "\n\n")

        for key, value in additional_info.items():
            if isinstance(value, dict):
                f.write(f"{key}:\n")
                for sub_key, sub_value in value.items():
                    f.write(f"  {sub_key:25s}: {sub_value}\n")
            else:
                f.write(f"  {key:25s}: {value}\n")
        f.write("\n")

    def _write_footer(self, f):
        """Write report footer."""
        f.write("=" * 90 + "\n")
        f.write("END OF TRAINING REPORT\n")
        f.write("=" * 90 + "\n")
        f.write("\nFor questions or issues, please refer to the project documentation.\n")
        f.write("Generated by Navier-Stokes Hybrid PINN-FNO Solver\n")
