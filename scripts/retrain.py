#!/usr/bin/env python3
"""
Retraining script for models (Etapa 3 - Retraining).
- Reads historical data from SQLite
- Retrains ARIMA, SARIMAX, Exponential Smoothing with grid search
- Re-evaluates performance with TimeSeriesSplit + backtest
- Updates metrics.json and saved models
"""

import os
import sys
import logging

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from backend.api.training import (
    load_historical_data,
    run_training_pipeline,
    save_models_and_metrics
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)
logger = logging.getLogger(__name__)


def retrain_models():
    """Retrain models with updated data."""
    logger.info("=" * 60)
    logger.info("RETRAINING STARTED")
    logger.info("=" * 60)
    
    try:
        # Load data
        logger.info("Loading historical data...")
        data_df = load_historical_data()
        
        if data_df is None or len(data_df) < 30:
            logger.error("Insufficient data for retraining")
            return False
        
        data_series = data_df['valoare']
        logger.info(f"Loaded {len(data_series)} samples")
        
        # Run training pipeline
        (trainer, evaluation_results, stability_stats, 
         heldout_metrics, model_errors, backtest_predictions, best_model_name, 
         plot_paths) = run_training_pipeline(data_series, heldout_days=14)
        
        # Save
        save_models_and_metrics(trainer, evaluation_results, stability_stats,
                               heldout_metrics, backtest_predictions, best_model_name, plot_paths)
        
        logger.info("=" * 60)
        logger.info("RETRAINING COMPLETED SUCCESSFULLY")
        logger.info("=" * 60)
        return True
    
    except Exception as e:
        logger.exception("Retraining failed")
        return False


if __name__ == "__main__":
    success = retrain_models()
    sys.exit(0 if success else 1)
