"""
Main script for Navier-Stokes solver training and testing.
"""

import torch
import optuna

from config import device, logger, DEFAULT_MODEL_PATH, RESULTS_DIR
from utils import (
    train_model,
    objective,
    infer_and_evaluate,
    ExperimentLogger,
    TrainingReporter,
    plot_training_history,
    plot_error_analysis,
    plot_convergence_analysis,
    save_all_plots
)
import time


def main():
    """
    Execute the complete pipeline for model training, evaluation, and logging.
    """
    # Track total execution time
    start_time = time.time()

    # Initialize experiment logger
    exp_logger = ExperimentLogger(experiment_name='navier_stokes_training')
    logger.info("=" * 80)
    logger.info("Starting Navier-Stokes Hybrid PINN-FNO Training")
    logger.info("=" * 80)

    # Hyperparameter optimization
    logger.info("Phase 1: Hyperparameter Optimization")
    logger.info("-" * 80)
    study = optuna.create_study(study_name='flow_hypertune', direction='minimize')
    study.optimize(objective, n_trials=20)

    best_params = study.best_params
    best_params['pinn_layers'] = [3] + [best_params[f'hidden_{i}'] for i in range(2)] + [3]
    best_params['epochs'] = 500

    # Remove hidden params as they are now in pinn_layers
    best_params.pop('hidden_0', None)
    best_params.pop('hidden_1', None)

    logger.info(f"Best hyperparameters found: {best_params}")
    logger.info(f"Best objective value: {study.best_value:.6e}")
    exp_logger.log_hyperparameters(best_params)

    # Train final model
    logger.info("\nPhase 2: Final Model Training")
    logger.info("-" * 80)
    objective_value, train_history, trained_model = train_model(best_params)
    logger.info(f"Training complete. Final objective: {objective_value:.6e}")

    # Save trained model with hyperparams
    logger.info("\nPhase 3: Model Saving")
    logger.info("-" * 80)
    torch.save({'state_dict': trained_model.state_dict(), 'hyperparams': best_params}, DEFAULT_MODEL_PATH)
    logger.info(f"Model saved to {DEFAULT_MODEL_PATH}")

    # Generate training visualizations
    logger.info("\nPhase 4: Visualization Generation")
    logger.info("-" * 80)

    # Training history plot
    plot_path = RESULTS_DIR / "training_history.png"
    plot_training_history(train_history, save_path=str(plot_path),
                         title="Navier-Stokes Training History")

    # Convergence analysis
    plot_path = RESULTS_DIR / "convergence_analysis.png"
    plot_convergence_analysis(train_history, save_path=str(plot_path),
                             title="Training Convergence Analysis")

    # Inference and evaluation
    logger.info("\nPhase 5: Model Evaluation")
    logger.info("-" * 80)
    pred_flow, true_flow, eval_df = infer_and_evaluate(DEFAULT_MODEL_PATH)

    print("\n" + "=" * 80)
    print("EVALUATION METRICS")
    print("=" * 80)
    print(eval_df.to_string(index=False))
    print("=" * 80)

    # Error analysis
    plot_path = RESULTS_DIR / "error_analysis.png"
    plot_error_analysis(pred_flow, true_flow, save_path=str(plot_path))

    # Log results
    results = {
        'final_objective': objective_value,
        'best_study_objective': study.best_value,
        'evaluation_metrics': eval_df.to_dict('records'),
        'total_epochs': len(train_history['total_loss']),
        'final_losses': {
            'total': train_history['total_loss'][-1],
            'data': train_history['data_loss'][-1],
            'physics': train_history['physics_loss'][-1],
            'boundary': train_history['boundary_loss'][-1]
        }
    }
    exp_logger.log_results(results)

    # Metadata
    exp_logger.log_metadata({
        'device': str(device),
        'cuda_available': torch.cuda.is_available(),
        'n_trials': 20,
        'model_path': str(DEFAULT_MODEL_PATH)
    })

    # Finalize and save experiment log
    logger.info("\nPhase 6: Finalizing Experiment")
    logger.info("-" * 80)

    # Calculate total duration
    total_duration = time.time() - start_time

    # Generate comprehensive text report
    logger.info("Generating comprehensive text report...")
    reporter = TrainingReporter()

    # Prepare additional info
    additional_info = {
        'Device': str(device),
        'CUDA Available': torch.cuda.is_available(),
        'Optimization Trials': 20,
        'Training Phases': {
            '1': 'Hyperparameter Optimization',
            '2': 'Final Model Training',
            '3': 'Model Saving',
            '4': 'Visualization Generation',
            '5': 'Model Evaluation',
            '6': 'Report Finalization'
        }
    }

    reporter.generate_training_report(
        hyperparams=best_params,
        train_history=train_history,
        eval_metrics=eval_df.to_dict(),
        duration=total_duration,
        model_path=str(DEFAULT_MODEL_PATH),
        additional_info=additional_info
    )

    # Save experiment logs
    exp_logger.finalize(save=True)
    exp_logger.save_to_txt()  # Also save as text format

    # Conclusion
    mae_str = eval_df.iloc[0]['Value']
    mae_all = float(mae_str.split('e')[0] + 'e' + mae_str.split('e')[1]) if 'e' in mae_str else float(mae_str)
    corr_str = eval_df.iloc[2]['Value']
    corr_all = float(corr_str)

    logger.info("\n" + "=" * 80)
    logger.info("FINAL ASSESSMENT")
    logger.info("=" * 80)
    if mae_all < 5e-2 and corr_all > 0.95:
        conclusion = "✓ Model successfully learned physics-informed patterns."
        logger.info(conclusion)
        logger.info(f"  - MAE: {mae_all:.4e} < 5e-2 (threshold)")
        logger.info(f"  - Correlation: {corr_all:.4f} > 0.95 (threshold)")
    else:
        conclusion = "⚠ Model shows partial learning; consider further tuning."
        logger.info(conclusion)
        logger.info(f"  - MAE: {mae_all:.4e}")
        logger.info(f"  - Correlation: {corr_all:.4f}")
    logger.info("=" * 80)

    logger.info(f"\nAll results saved to: {RESULTS_DIR}")
    logger.info("Training pipeline completed successfully!")


if __name__ == "__main__":
    main()
