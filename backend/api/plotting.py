"""
Plotting module for evaluation visualizations.
Generates histograms, fold error evolution, and model comparisons.
"""

import matplotlib.pyplot as plt
import numpy as np
import os
import logging

logger = logging.getLogger(__name__)


def get_plots_dir():
    """Get absolute path to plots directory using project structure."""
    backend_dir = os.path.dirname(os.path.dirname(__file__))
    models_dir = os.path.join(backend_dir, "models")
    plots_dir = os.path.join(models_dir, "plots")
    return plots_dir


def ensure_plots_dir():
    """Create plots directory if it doesn't exist."""
    plots_dir = get_plots_dir()
    os.makedirs(plots_dir, exist_ok=True)
    logger.info(f"Plots directory ensured: {plots_dir}")


def plot_error_histogram(model_errors_by_model, best_model_name):
    """
    Generate histogram with individual error distribution on heldout set.
    
    Args:
        model_errors_by_model: {model_name: list of individual errors}
        best_model_name: name of best model (for highlighting)
    
    Returns:
        str: absolute path to saved plot
    """
    ensure_plots_dir()
    plots_dir = get_plots_dir()
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    model_names = list(model_errors_by_model.keys())
    
    for idx, model_name in enumerate(model_names):
        ax = axes[idx]
        errors = model_errors_by_model[model_name]
        
        color = 'green' if model_name == best_model_name else 'steelblue'
        ax.hist(errors, bins=10, edgecolor='black', alpha=0.7, color=color)
        ax.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero error')
        ax.set_title(f"{model_name.upper()}\n(Heldout 14d)")
        ax.set_xlabel("Error (y_true - y_pred)")
        ax.set_ylabel("Frequency")
        ax.legend()
    
    plt.tight_layout()
    path = os.path.join(plots_dir, "error_histogram.png")
    plt.savefig(path, dpi=100)
    plt.close()
    
    logger.info(f"Error histogram saved: {path}")
    return path


def plot_fold_errors(stability_stats, best_model_name):
    """
    Generate line plot showing MAE evolution across TimeSeriesSplit folds.
    
    Args:
        stability_stats: {model_name: {mae_per_fold: [...], ...}}
        best_model_name: name of best model (for highlighting)
    
    Returns:
        str: absolute path to saved plot
    """
    ensure_plots_dir()
    plots_dir = get_plots_dir()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for model_name, stats in stability_stats.items():
        mae_per_fold = stats['mae_per_fold']
        folds = range(len(mae_per_fold))
        
        marker = 'o' if model_name == best_model_name else 's'
        linewidth = 2.5 if model_name == best_model_name else 1.5
        
        ax.plot(folds, mae_per_fold, marker=marker, label=model_name.upper(),
               linewidth=linewidth, markersize=8)
    
    ax.set_xlabel("Fold Index")
    ax.set_ylabel("MAE")
    ax.set_title("MAE Evolution Across TimeSeriesSplit Folds")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    path = os.path.join(plots_dir, "fold_errors.png")
    plt.savefig(path, dpi=100)
    plt.close()
    
    logger.info(f"Fold errors plot saved: {path}")
    return path


def plot_model_comparison(evaluation_results, best_model_name):
    """
    Generate bar chart comparing MAE between models.
    
    Args:
        evaluation_results: {model_name: {mae: ..., rmse: ..., mape: ...}}
        best_model_name: name of best model (for highlighting)
    
    Returns:
        str: absolute path to saved plot
    """
    ensure_plots_dir()
    plots_dir = get_plots_dir()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    models = list(evaluation_results.keys())
    mae_values = [evaluation_results[m]['mae'] for m in models]
    
    colors = ['green' if m == best_model_name else 'steelblue' for m in models]
    
    bars = ax.bar(models, mae_values, color=colors, edgecolor='black', alpha=0.7)
    
    # Add values on bars
    for bar, mae in zip(bars, mae_values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{mae:.4f}', ha='center', va='bottom', fontweight='bold')
    
    ax.set_ylabel("MAE")
    ax.set_title("Model Comparison (TimeSeriesSplit Average)")
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    path = os.path.join(plots_dir, "model_comparison.png")
    plt.savefig(path, dpi=100)
    plt.close()
    
    logger.info(f"Model comparison plot saved: {path}")
    return path
