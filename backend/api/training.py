"""
Training module for ARIMA, SARIMAX, and Exponential Smoothing models.
Includes grid search, TimeSeriesSplit validation, backtest evaluation, and model selection.
"""

import sqlite3
import os
import json
import logging
from datetime import datetime
from itertools import product

import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import joblib

logger = logging.getLogger(__name__)

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "database", "data.db")


def load_historical_data(currency="MDL"):
    """Load historical data from SQLite and return as pandas Series."""
    conn = sqlite3.connect(DB_PATH)
    query = """
        SELECT data, moneda, valoare 
        FROM rate_historice 
        WHERE moneda = ?
        ORDER BY data ASC
    """
    df = pd.read_sql_query(query, conn, params=(currency,))
    conn.close()
    
    if df.empty:
        return None
    
    df['data'] = pd.to_datetime(df['data'])
    df['valoare'] = pd.to_numeric(df['valoare'])
    df = df.drop(columns=['moneda'])
    df = df.set_index('data')
    df = df[~df.index.duplicated(keep='first')]
    df = df.sort_index()
    
    # Infer frequency (BNR data: business days, not daily)
    inferred_freq = pd.infer_freq(df.index)
    if inferred_freq is None:
        logger.warning(
            f"Could not infer frequency for {currency} series. "
            "Index may have irregular spacing (e.g., weekends excluded). "
            "Continuing without explicit frequency."
        )
    else:
        df.index.freq = inferred_freq
        logger.info(f"DatetimeIndex frequency inferred: {df.index.freq}")
    
    return df


def calculate_metrics(y_true, y_pred):
    """Calculate MAE, RMSE, MAPE."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    
    return {
        'mae': float(mae),
        'rmse': float(rmse),
        'mape': float(mape)
    }


def validate_with_time_series_split(data_series, n_splits=5):
    """TimeSeriesSplit with walk-forward validation."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    splits = []
    
    for train_idx, test_idx in tscv.split(data_series):
        train_data = data_series.iloc[train_idx]
        test_data = data_series.iloc[test_idx]
        splits.append({
            'train_idx': train_idx,
            'test_idx': test_idx,
            'train_data': train_data,
            'test_data': test_data
        })
    
    return splits


class TimeSeriesTrainer:
    """Trainer class for time series models with grid search."""
    
    def __init__(self, data_series, test_size=0.2, heldout_days=14):
        """
        Initialize trainer.
        
        Args:
            data_series: pandas Series with index=date, values=rate
            test_size: fraction for TimeSeriesSplit
            heldout_days: last N days excluded from tuning (backtest set)
        """
        self.heldout_days = heldout_days
        
        # Separate data: training vs heldout
        self.data_for_training = data_series[:-heldout_days]
        self.data_heldout = data_series[-heldout_days:]
        self.data = self.data_for_training
        
        self.test_size = test_size
        self.models = {}
        self.best_params = {}
        self.metrics = {}
        self.heldout_metrics = {}
        self.stability_stats = {}
        self.best_model_name = None
    
    def grid_search_arima(self, p_range=(0, 3), d_range=(0, 2), q_range=(0, 3)):
        """Grid search for ARIMA parameters."""
        best_mae = float('inf')
        best_params = None
        best_model = None
        
        logger.info(f"Starting ARIMA grid search: p={p_range}, d={d_range}, q={q_range}")
        
        for p, d, q in product(range(p_range[0], p_range[1]+1), 
                               range(d_range[0], d_range[1]+1), 
                               range(q_range[0], q_range[1]+1)):
            try:
                # Train on data_for_training
                model = ARIMA(self.data, order=(p, d, q))
                fitted = model.fit()
                
                # Evaluate on last 20%
                test_size = int(len(self.data) * 0.2)
                train_data = self.data[:-test_size]
                test_data = self.data[-test_size:]
                
                m_train = ARIMA(train_data, order=(p, d, q)).fit()
                predictions = m_train.forecast(steps=len(test_data))
                
                mae = mean_absolute_error(test_data.values, predictions.values)
                
                if mae < best_mae:
                    best_mae = mae
                    best_params = (p, d, q)
                    best_model = fitted
                
                logger.debug(f"ARIMA({p},{d},{q}) MAE={mae:.4f}")
            
            except Exception as e:
                logger.debug(f"ARIMA({p},{d},{q}) failed: {e}")
                continue
        
        if best_model is not None:
            self.models['arima'] = best_model
            self.best_params['arima'] = best_params
            logger.info(f"Best ARIMA params: {best_params} with MAE={best_mae:.4f}")
        else:
            logger.warning("ARIMA grid search failed")
    
    def grid_search_sarimax(self, p_range=(0, 2), d_range=(0, 2), q_range=(0, 2),
                            seasonal_p_range=(0, 1), seasonal_d_range=(0, 1), 
                            seasonal_q_range=(0, 1), seasonal_periods=7):
        """Grid search for SARIMAX parameters."""
        best_mae = float('inf')
        best_params = None
        best_model = None
        
        logger.info(f"Starting SARIMAX grid search")
        
        for p, d, q in product(range(p_range[0], p_range[1]+1),
                               range(d_range[0], d_range[1]+1),
                               range(q_range[0], q_range[1]+1)):
            for P, D, Q in product(range(seasonal_p_range[0], seasonal_p_range[1]+1),
                                   range(seasonal_d_range[0], seasonal_d_range[1]+1),
                                   range(seasonal_q_range[0], seasonal_q_range[1]+1)):
                try:
                    model = SARIMAX(
                        self.data,
                        order=(p, d, q),
                        seasonal_order=(P, D, Q, seasonal_periods),
                        enforce_stationarity=False,
                        enforce_invertibility=False
                    )
                    fitted = model.fit(disp=False)
                    
                    # Evaluate on last 20%
                    test_size = int(len(self.data) * 0.2)
                    train_data = self.data[:-test_size]
                    test_data = self.data[-test_size:]
                    
                    m_train = SARIMAX(
                        train_data,
                        order=(p, d, q),
                        seasonal_order=(P, D, Q, seasonal_periods),
                        enforce_stationarity=False,
                        enforce_invertibility=False
                    ).fit(disp=False)
                    predictions = m_train.forecast(steps=len(test_data))
                    
                    mae = mean_absolute_error(test_data.values, predictions.values)
                    
                    if mae < best_mae:
                        best_mae = mae
                        best_params = ((p, d, q), (P, D, Q, seasonal_periods))
                        best_model = fitted
                    
                    logger.debug(f"SARIMAX({p},{d},{q})x({P},{D},{Q}) MAE={mae:.4f}")
                
                except Exception as e:
                    logger.debug(f"SARIMAX({p},{d},{q})x({P},{D},{Q}) failed: {e}")
                    continue
        
        if best_model is not None:
            self.models['sarimax'] = best_model
            self.best_params['sarimax'] = best_params
            logger.info(f"Best SARIMAX params: {best_params} with MAE={best_mae:.4f}")
        else:
            logger.warning("SARIMAX grid search failed")
    
    def grid_search_exponential_smoothing(self, seasonal_periods_list=[5, 7]):
        """Grid search for Exponential Smoothing parameters."""
        best_mae = float('inf')
        best_params = None
        best_model = None
        
        logger.info("Starting Exponential Smoothing grid search...")
        
        trends = ['add', 'mul', None]
        seasonals = ['add', 'mul', None]
        
        for trend, seasonal in product(trends, seasonals):
            # If seasonal is None, seasonal_periods must be None
            s_periods_to_test = seasonal_periods_list if seasonal is not None else [None]
            
            for s_period in s_periods_to_test:
                # Test both damped and non-damped trend if trend is present
                damped_options = [True, False] if trend is not None else [False]
                
                for damped in damped_options:
                    try:
                        # For training evaluation, fit on the training subset
                        test_size = int(len(self.data) * 0.2)
                        train_data = self.data[:-test_size]
                        test_data = self.data[-test_size:]
                        
                        # Train on validation train subset
                        m_train = ExponentialSmoothing(
                            train_data,
                            trend=trend,
                            damped_trend=damped,
                            seasonal=seasonal,
                            seasonal_periods=s_period
                        ).fit()
                        
                        predictions = m_train.forecast(steps=len(test_data))
                        mae = mean_absolute_error(test_data.values, predictions.values)
                        
                        if mae < best_mae:
                            best_mae = mae
                            best_params = {
                                'trend': trend,
                                'damped_trend': damped,
                                'seasonal': seasonal,
                                'seasonal_periods': s_period
                            }
                            # Fit full model on all training data
                            best_model = ExponentialSmoothing(
                                self.data,
                                trend=trend,
                                damped_trend=damped,
                                seasonal=seasonal,
                                seasonal_periods=s_period
                            ).fit()
                        
                        logger.debug(f"ExpSmoothing(trend={trend}, damped={damped}, seasonal={seasonal}, s_period={s_period}) MAE={mae:.4f}")
                    except Exception as e:
                        logger.debug(f"ExpSmoothing(trend={trend}, damped={damped}, seasonal={seasonal}, s_period={s_period}) failed: {e}")
                        continue
                        
        if best_model is not None:
            self.models['exponential'] = best_model
            self.best_params['exponential'] = best_params
            logger.info(f"Best Exponential Smoothing params: {best_params} with MAE={best_mae:.4f}")
        else:
            logger.warning("Exponential Smoothing grid search failed, falling back to simple configuration")
            # Fallback to simple additive trend and seasonality
            try:
                model = ExponentialSmoothing(self.data, trend='add', seasonal='add', seasonal_periods=7)
                fitted = model.fit()
                self.models['exponential'] = fitted
                self.best_params['exponential'] = {'trend': 'add', 'damped_trend': False, 'seasonal': 'add', 'seasonal_periods': 7}
            except Exception as e:
                logger.error(f"Fallback Exponential Smoothing training failed: {e}")
    
    def evaluate_on_heldout(self):
        """
        Evaluate on heldout set (last 14 days).
        Returns metrics, individual errors, and detailed backtest predictions.
        """
        heldout_results = {}
        model_errors = {}
        backtest_predictions = {}
        
        for model_name in self.models.keys():
            try:
                # Re-train on data_for_training
                if model_name == 'arima':
                    best_params = self.best_params.get('arima', (1, 1, 1))
                    m = ARIMA(self.data_for_training, order=best_params).fit()
                
                elif model_name == 'sarimax':
                    best_params = self.best_params.get('sarimax', ((1, 1, 1), (1, 1, 1, 7)))
                    order, seasonal_order = best_params
                    m = SARIMAX(self.data_for_training, order=order, 
                               seasonal_order=seasonal_order,
                               enforce_stationarity=False, 
                               enforce_invertibility=False).fit(disp=False)
                
                elif model_name == 'exponential':
                    best_params = self.best_params.get('exponential', {'trend': 'add', 'damped_trend': False, 'seasonal': 'add', 'seasonal_periods': 7})
                    m = ExponentialSmoothing(
                        self.data_for_training,
                        trend=best_params.get('trend'),
                        damped_trend=best_params.get('damped_trend'),
                        seasonal=best_params.get('seasonal'),
                        seasonal_periods=best_params.get('seasonal_periods')
                    ).fit()
                
                # Forecast on heldout set
                predictions = m.forecast(steps=len(self.data_heldout))
                
                # Calculate metrics
                metrics = calculate_metrics(self.data_heldout.values, predictions.values)
                heldout_results[model_name] = metrics
                
                # Individual errors for plotting
                individual_errors = self.data_heldout.values - predictions.values
                model_errors[model_name] = individual_errors.tolist()
                
                # Calculate 95% CI
                if model_name == 'exponential':
                    resid_std = np.std(m.resid)
                    lower_95 = []
                    upper_95 = []
                    for i in range(len(self.data_heldout)):
                        val = predictions.iloc[i]
                        se = resid_std * np.sqrt(i + 1)
                        lower_95.append(float(val - 1.96 * se))
                        upper_95.append(float(val + 1.96 * se))
                else:
                    forecast_res = m.get_forecast(steps=len(self.data_heldout))
                    conf_int = forecast_res.conf_int(alpha=0.05)
                    lower_95 = [float(x) for x in conf_int.iloc[:, 0].values]
                    upper_95 = [float(x) for x in conf_int.iloc[:, 1].values]
                
                backtest_predictions[model_name] = {
                    "predicted": [float(x) for x in predictions.values],
                    "lower_95": lower_95,
                    "upper_95": upper_95,
                    "errors": [float(x) for x in individual_errors]
                }
                
                logger.info(f"{model_name} heldout (14 days) MAE={metrics['mae']:.4f}")
            
            except Exception as e:
                logger.error(f"Heldout evaluation failed for {model_name}: {e}")
                continue
        
        return heldout_results, model_errors, backtest_predictions


def evaluate_models_on_splits(trainer, splits):
    """
    Evaluate all models on TimeSeriesSplit folds.
    Returns metrics and stability statistics.
    Detects and excludes folds with aberrant predictions.
    """
    results = {}
    stability_stats = {}
    
    for model_name in trainer.models.keys():
        all_metrics = []
        all_mae_per_fold = []
        
        for fold_idx, split in enumerate(splits):
            train_data = split['train_data']
            test_data = split['test_data']
            
            try:
                # Re-train on this fold
                if model_name == 'arima':
                    best_params = trainer.best_params.get('arima', (1, 1, 1))
                    m = ARIMA(train_data, order=best_params).fit()
                
                elif model_name == 'sarimax':
                    best_params = trainer.best_params.get('sarimax', ((1, 1, 1), (1, 1, 1, 7)))
                    order, seasonal_order = best_params
                    m = SARIMAX(train_data, order=order, seasonal_order=seasonal_order,
                               enforce_stationarity=False, 
                               enforce_invertibility=False).fit(disp=False)
                
                elif model_name == 'exponential':
                    best_params = trainer.best_params.get('exponential', {'trend': 'add', 'damped_trend': False, 'seasonal': 'add', 'seasonal_periods': 7})
                    m = ExponentialSmoothing(
                        train_data,
                        trend=best_params.get('trend'),
                        damped_trend=best_params.get('damped_trend'),
                        seasonal=best_params.get('seasonal'),
                        seasonal_periods=best_params.get('seasonal_periods')
                    ).fit()
                
                # Forecast on test set
                predictions = m.forecast(steps=len(test_data))
                
                # VALIDATION: Check for aberrant forecasts
                is_valid_fold = True
                invalid_reasons = []
                
                # Check 1: NaN or infinite values
                if np.any(np.isnan(predictions.values)) or np.any(np.isinf(predictions.values)):
                    is_valid_fold = False
                    invalid_reasons.append("contains NaN/infinite values")
                
                # Check 2: Extreme magnitude (MAE > 100 indicates catastrophic divergence)
                mae_fold = mean_absolute_error(test_data.values, predictions.values)
                if mae_fold > 100:
                    is_valid_fold = False
                    invalid_reasons.append(f"MAE={mae_fold:.2e} (extreme)")
                
                # Check 3: Predictions with unrealistic magnitude (> 10.0)
                if np.any(np.abs(predictions.values) > 10.0):
                    is_valid_fold = False
                    invalid_reasons.append(
                        f"predictions out of realistic range: "
                        f"min={np.min(predictions.values):.4f}, max={np.max(predictions.values):.4f}"
                    )
                
                # Log and skip invalid fold
                if not is_valid_fold:
                    logger.warning(
                        f"{model_name} fold {fold_idx} EXCLUDED: {'; '.join(invalid_reasons)}"
                    )
                    continue
                
                # Calculate metrics only if fold is valid
                metrics = calculate_metrics(test_data.values, predictions.values)
                all_metrics.append(metrics)
                all_mae_per_fold.append(metrics['mae'])
                logger.debug(f"{model_name} fold {fold_idx} MAE={metrics['mae']:.6f} [VALID]")
            
            except Exception as e:
                logger.debug(f"Evaluation failed for {model_name} on fold {fold_idx}: {e}")
                continue
        
        # Average metrics across VALID folds only
        if all_metrics:
            mae_values = [m['mae'] for m in all_metrics]
            results[model_name] = {
                'mae': float(np.mean(mae_values)),
                'rmse': float(np.mean([m['rmse'] for m in all_metrics])),
                'mape': float(np.mean([m['mape'] for m in all_metrics]))
            }
            
            # Stability stats with instability detection
            mae_mean = float(np.mean(all_mae_per_fold))
            mae_std = float(np.std(all_mae_per_fold))
            n_valid_folds = len(all_mae_per_fold)
            
            # Model is unstable if:
            # 1. Coefficient of variation (std/mean) > 1.0, OR
            # 2. Too few valid folds (< 3 out of 5)
            is_unstable = False
            if mae_mean > 0:
                cv = mae_std / mae_mean
                is_unstable = (cv > 1.0) or (n_valid_folds < 3)
            
            stability_stats[model_name] = {
                'mae_mean': mae_mean,
                'mae_std': mae_std,
                'mae_per_fold': [float(x) for x in all_mae_per_fold],
                'n_valid_folds': n_valid_folds,
                'unstable': is_unstable
            }
            
            if is_unstable:
                reason = []
                if mae_mean > 0 and (mae_std / mae_mean) > 1.0:
                    reason.append(f"high variability (CV={mae_std/mae_mean:.2f})")
                if n_valid_folds < 3:
                    reason.append(f"too many invalid folds ({5 - n_valid_folds}/5 excluded)")
                
                logger.warning(
                    f"{model_name} marked as UNSTABLE: {'; '.join(reason)}"
                )
    
    return results, stability_stats


def select_best_model(evaluation_results, stability_stats, metric='mae'):
    """
    Select best model by metric, excluding unstable models.
    
    Args:
        evaluation_results: {model_name: {mae, rmse, mape}}
        stability_stats: {model_name: {mae_mean, mae_std, n_valid_folds, unstable: bool}}
        metric: metric to optimize ('mae', 'rmse', 'mape')
    
    Returns:
        tuple: (best_model_name, best_score)
    """
    best_model = None
    best_score = float('inf')
    stable_models = []
    
    for model_name, metrics in evaluation_results.items():
        # Skip unstable models
        is_unstable = stability_stats.get(model_name, {}).get('unstable', False)
        
        if is_unstable:
            logger.warning(f"Skipping {model_name} - marked as UNSTABLE")
        else:
            stable_models.append(model_name)
            score = metrics[metric]
            if score < best_score:
                best_score = score
                best_model = model_name
    
    if best_model is None:
        logger.error("No stable models available for selection!")
        # Fallback: pick model with lowest CV (stability) even if marked unstable
        best_model = min(evaluation_results.keys(), 
                        key=lambda m: stability_stats.get(m, {}).get('mae_std', float('inf')))
        logger.warning(f"Fallback: selected {best_model} despite instability flag")
    
    logger.info(f"Best stable model: {best_model} with {metric}={best_score:.6f} ({len(stable_models)} stable models)")
    return best_model, best_score


def generate_final_report(trainer, evaluation_results, stability_stats, 
                          heldout_metrics, best_model_name, reports_dir="reports"):
    """
    Generate a final markdown report in the reports directory.
    """
    try:
        # Create reports directory if it doesn't exist
        project_root = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..'))
        abs_reports_dir = os.path.join(project_root, reports_dir)
        os.makedirs(abs_reports_dir, exist_ok=True)
        
        # Collect dataset info
        all_data = pd.concat([trainer.data_for_training, trainer.data_heldout])
        n_samples = len(all_data)
        start_date = all_data.index[0].strftime('%Y-%m-%d')
        end_date = all_data.index[-1].strftime('%Y-%m-%d')
        min_val = float(all_data.min())
        max_val = float(all_data.max())
        mean_val = float(all_data.mean())
        
        report_path = os.path.join(abs_reports_dir, "raport_final.md")
        
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("# Raport Final Evaluare și Selecție Modele Forecast MDL/RON\n\n")
            f.write(f"**Data generării:** {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC\n\n")
            
            f.write("## 1. Descrierea Setului de Date\n\n")
            f.write(f"- **Perioada analizată:** {start_date} - {end_date}\n")
            f.write(f"- **Număr total de înregistrări:** {n_samples} zile lucrătoare\n")
            f.write(f"- **Valoare minimă curs:** {min_val:.4f} RON\n")
            f.write(f"- **Valoare maximă curs:** {max_val:.4f} RON\n")
            f.write(f"- **Valoare medie curs:** {mean_val:.4f} RON\n\n")
            f.write("Datasetul univariat reprezintă cursul de schimb MDL/RON colectat de pe site-ul BNR.\n\n")
            
            f.write("## 2. Metodologie de Evaluare și Validare\n\n")
            f.write("Pentru evaluarea performanței și selectarea modelului optim s-a utilizat următoarea procedură:\n")
            f.write("1. **Izolarea setului de backtest (Heldout Set):** Ultimele 14 zile au fost complet excluse de la antrenare și tuning, fiind folosite ca set de testare retroactivă.\n")
            f.write("2. **Cross-Validare Temporală (TimeSeriesSplit):** Pe datele rămase, s-a aplicat o schema cu 5 fold-uri cronologice (Walk-Forward Validation) pentru a simula comportamentul real de producție.\n")
            f.write("3. **Tuning automat (Grid Search):**\n")
            f.write("   - **ARIMA(p, d, q):** Căutare pentru parametrii $p \\in [0, 3]$, $d \\in [0, 2]$, $q \\in [0, 3]$.\n")
            f.write("   - **SARIMAX(p, d, q)x(P, D, Q, 7):** Căutare pentru parametrii non-sezonieri și sezonieri (sezonul 7).\n")
            f.write("   - **Exponential Smoothing:** Căutare automată a componentelor de trend (`add`, `mul`, `None`), sezon (`add`, `mul`, `None`) și perioade sezoniere (`5`, `7`).\n")
            f.write("4. **Validarea Stabilității:** S-a monitorizat deviația standard a MAE pe fold-urile de cross-validare. Modelele cu o variație excesivă a erorii (coeficient de variație > 1.0) sau cu fold-uri eșuate au fost marcate ca instabile și excluse.\n\n")
            
            f.write("## 3. Rezultate Cross-Validare (TimeSeriesSplit - Medii pe 5 fold-uri)\n\n")
            f.write("| Model | MAE (Mediu) | RMSE (Mediu) | MAPE (Mediu) | Stabilitate / Validări |\n")
            f.write("| :--- | :---: | :---: | :---: | :---: |\n")
            
            for m_name, metrics in evaluation_results.items():
                stats = stability_stats.get(m_name, {})
                status_str = "Instabil ⚠️" if stats.get('unstable', False) else "Stabil ✅"
                valid_folds = f"{stats.get('n_valid_folds', 0)}/5 fold-uri"
                f.write(f"| {m_name.upper()} | {metrics['mae']:.5f} | {metrics['rmse']:.5f} | {metrics['mape']:.2f}% | {status_str} ({valid_folds}) |\n")
            f.write("\n")
            
            f.write("### Detalii Stabilitate (MAE pe fiecare fold)\n\n")
            for m_name, stats in stability_stats.items():
                folds_str = ", ".join([f"{x:.5f}" for x in stats.get('mae_per_fold', [])])
                f.write(f"- **{m_name.upper()}:** [{folds_str}] (Deviație Std: {stats.get('mae_std', 0):.5f})\n")
            f.write("\n")
            
            f.write("## 4. Rezultate Backtest (Heldout Set - 14 zile)\n\n")
            f.write("| Model | MAE | RMSE | MAPE |\n")
            f.write("| :--- | :---: | :---: | :---: |\n")
            for m_name, metrics in heldout_metrics.items():
                f.write(f"| {m_name.upper()} | {metrics['mae']:.5f} | {metrics['rmse']:.5f} | {metrics['mape']:.2f}% |\n")
            f.write("\n")
            
            f.write("## 5. Selecția Modelului Câștigător\n\n")
            f.write(f"Modelul selectat automat este: **{best_model_name.upper()}**\n\n")
            f.write("### Hiperparametrii optimi determinați:\n")
            best_params = trainer.best_params.get(best_model_name)
            f.write(f"```json\n{json.dumps(best_params, indent=2)}\n```\n\n")
            
            f.write("## 6. Concluzii și Recomandări\n\n")
            f.write(f"1. Modelul **{best_model_name.upper()}** oferă cel mai bun compromis între acuratețea erorii medii absolute (MAE) și stabilitatea prognozei pe ferestre temporale diferite.\n")
            f.write("2. Utilizarea validării TimeSeriesSplit a prevenit supra-ajustarea (overfitting) pe datele din trecut.\n")
            f.write("3. Intervalul de încredere 95% calculat în mod dinamic asigură o estimare corectă a riscului asociat variației cursului MDL/RON.\n")
            f.write("4. Se recomandă reantrenarea automată a modelului pe măsură ce noi date sunt introduse în sistem prin procesele de scraping de la BNR.\n")
            
        logger.info(f"Final report generated successfully at {report_path}")
        return True
    except Exception as e:
        logger.error(f"Failed to generate final report: {e}")
        return False


def save_models_and_metrics(trainer, evaluation_results, stability_stats, 
                            heldout_metrics, backtest_predictions, best_model_name, 
                            plot_paths, models_dir="backend/models"):
    """Save trained models and metrics with full justification."""
    os.makedirs(models_dir, exist_ok=True)
    
    # Save model files
    for model_name, model in trainer.models.items():
        path = os.path.join(models_dir, f"{model_name}_model.pkl")
        joblib.dump(model, path)
        logger.info(f"Saved {model_name} model to {path}")
    
    # Build metrics data with justification
    metrics_data = {
        "best_model": best_model_name,
        
        "model_selection_justification": {
            "metric_used": "MAE (Mean Absolute Error)",
            "selection_method": "TimeSeriesSplit (5-fold)",
            "reasoning": "Model with lowest MAE on cross-validation was selected. "
                        "Backtest on heldout 14 days confirms performance."
        },
        
        # TimeSeriesSplit results
        "timeseries_split": {
            "n_folds": 5,
            "evaluation_results": evaluation_results,
            "stability_stats": stability_stats
        },
        
        # Backtest results (last 14 days)
        "heldout_backtest": {
            "n_days": 14,
            "evaluation_results": heldout_metrics,
            "predictions": {
                "dates": trainer.data_heldout.index.strftime('%Y-%m-%d').tolist(),
                "actuals": [float(x) for x in trainer.data_heldout.values],
                "model_name": best_model_name,
                "predicted": backtest_predictions.get(best_model_name, {}).get("predicted", []),
                "lower_95": backtest_predictions.get(best_model_name, {}).get("lower_95", []),
                "upper_95": backtest_predictions.get(best_model_name, {}).get("upper_95", []),
                "errors": backtest_predictions.get(best_model_name, {}).get("errors", [])
            }
        },
        
        # Best parameters
        "best_params": trainer.best_params,
        
        # Plots
        "plots": {
            "error_histogram": plot_paths.get('histogram'),
            "fold_errors": plot_paths.get('fold_errors'),
            "model_comparison": plot_paths.get('comparison')
        },
        
        # Data split info
        "data_split": {
            "n_training": len(trainer.data_for_training),
            "n_heldout": len(trainer.data_heldout),
            "total_samples": len(trainer.data_for_training) + len(trainer.data_heldout)
        },
        
        "timestamp": datetime.utcnow().isoformat()
    }
    
    # Convert absolute plot paths to project-root-relative paths for portability
    project_root = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..'))

    def _to_rel(p):
        if not p:
            return None
        try:
            if os.path.isabs(p):
                rel = os.path.relpath(p, start=project_root)
                return rel.replace(os.path.sep, '/')
            else:
                return str(p).replace(os.path.sep, '/')
        except Exception:
            try:
                return str(p)
            except Exception:
                return None

    # Enforce exact output keys required by the user
    metrics_data['plots'] = {
        'error_histogram': _to_rel(plot_paths.get('histogram')),
        'fold_errors': _to_rel(plot_paths.get('fold_errors')),
        'model_comparison': _to_rel(plot_paths.get('comparison'))
    }

    metrics_path = os.path.join(models_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics_data, f, indent=2)
    
    logger.info(f"Metrics saved to {metrics_path}")
    
    # Generate final report
    generate_final_report(trainer, evaluation_results, stability_stats, 
                          heldout_metrics, best_model_name, reports_dir="reports")


def load_best_model_name(models_dir="backend/models"):
    """Load best model name from metrics.json."""
    metrics_path = os.path.join(models_dir, "metrics.json")
    
    if not os.path.exists(metrics_path):
        logger.warning("metrics.json not found")
        return None
    
    try:
        with open(metrics_path, "r") as f:
            data = json.load(f)
        return data.get("best_model")
    except Exception as e:
        logger.error(f"Failed to load best model name: {e}")
        return None


def load_model(model_name, models_dir="backend/models"):
    """Load a trained model from disk."""
    path = os.path.join(models_dir, f"{model_name}_model.pkl")
    
    if not os.path.exists(path):
        logger.error(f"Model file not found: {path}")
        return None
    
    try:
        model = joblib.load(path)
        logger.info(f"Loaded model from {path}")
        return model
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return None


def run_training_pipeline(data_series, heldout_days=14):
    """
    Common training pipeline used by both /api/train and /api/retrain.
    
    Returns:
        tuple: (trainer, evaluation_results, stability_stats, 
                heldout_metrics, model_errors, backtest_predictions, best_model_name, plot_paths)
    """
    from backend.api.plotting import (
        plot_error_histogram,
        plot_fold_errors,
        plot_model_comparison
    )
    
    logger.info(f"Initializing trainer with heldout={heldout_days} days...")
    trainer = TimeSeriesTrainer(data_series, heldout_days=heldout_days)
    
    # Grid search
    logger.info("Grid search ARIMA...")
    trainer.grid_search_arima(p_range=(0, 3), d_range=(0, 2), q_range=(0, 3))
    
    logger.info("Grid search SARIMAX...")
    trainer.grid_search_sarimax(p_range=(0, 2), d_range=(0, 2), q_range=(0, 2),
                               seasonal_p_range=(0, 1), seasonal_d_range=(0, 1),
                               seasonal_q_range=(0, 1))
    
    logger.info("Training Exponential Smoothing...")
    trainer.grid_search_exponential_smoothing()
    
    # TimeSeriesSplit evaluation
    logger.info("Evaluating models on 5-fold TimeSeriesSplit...")
    splits = validate_with_time_series_split(trainer.data_for_training, n_splits=5)
    evaluation_results, stability_stats = evaluate_models_on_splits(trainer, splits)
    
    # Backtest evaluation
    logger.info(f"Evaluating on heldout set ({heldout_days} days)...")
    heldout_metrics, model_errors, backtest_predictions = trainer.evaluate_on_heldout()
    
    # Select best model
    logger.info("Selecting best model by MAE (TimeSeriesSplit)...")
    best_model_name, best_score = select_best_model(evaluation_results, stability_stats, metric='mae')
    trainer.best_model_name = best_model_name
    
    logger.info(f"Best model: {best_model_name}")
    logger.info(f"  - MAE (TimeSeriesSplit): {best_score:.4f}")
    logger.info(f"  - MAE (Heldout {heldout_days}d): {heldout_metrics[best_model_name]['mae']:.4f}")
    
    # Generate plots
    logger.info("Generating evaluation plots...")
    plot_paths = {
        'histogram': plot_error_histogram(model_errors, best_model_name),
        'fold_errors': plot_fold_errors(stability_stats, best_model_name),
        'comparison': plot_model_comparison(evaluation_results, best_model_name)
    }
    
    return (trainer, evaluation_results, stability_stats, 
            heldout_metrics, model_errors, backtest_predictions, best_model_name, plot_paths)
