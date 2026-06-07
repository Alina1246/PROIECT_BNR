from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import logging
import os
import json
import threading
import time
from datetime import datetime
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np

from .database import (
    get_latest_rate,
    get_rates,
    init_db,
    save_forecast_to_db,
    get_latest_forecast_db
)
from .scraper import run_scraper
from .training import (
    load_historical_data,
    run_training_pipeline,
    save_models_and_metrics,
    load_best_model_name,
    load_model
)
from backend.chatbot.agent import ChatbotAgent

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="BNR Forecast API",
    description="API pentru prognoze curs MDL/RON",
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize chatbot agent instance
chatbot_agent = ChatbotAgent()

# Pydantic schema for chatbot query
class ChatRequest(BaseModel):
    message: str
    history: Optional[List[Dict[str, Any]]] = []

# ============================================================
# STARTUP EVENT
# ============================================================
def check_and_retrain_on_startup():
    """
    Verifică la pornire dacă există date noi de antrenat și rulează reantrenarea dacă este necesar.
    De asemenea, implementează un interval periodic de verificare (scheduler).
    """
    time.sleep(2)  # Așteaptă 2 secunde pentru a se asigura că restul sistemului s-a pornit
    logger.info("Background Retrain Scheduler: Se rulează verificarea inițială...")
    
    def check_once():
        try:
            # 1. Încarcă datele din SQLite
            data_df = load_historical_data()
            if data_df is None or len(data_df) < 30:
                logger.warning("Background Retrain Scheduler: Date insuficiente în baza de date pentru antrenare.")
                return
            
            db_samples_count = len(data_df)
            
            # 2. Citește metrics.json pentru a vedea numărul de probe folosite la ultima antrenare
            metrics_path = os.path.join(os.path.dirname(__file__), "..", "models", "metrics.json")
            needs_retrain = False
            trained_samples_count = 0
            
            if os.path.exists(metrics_path):
                try:
                    with open(metrics_path, "r") as f:
                        metrics_data = json.load(f)
                    trained_samples_count = metrics_data.get("data_split", {}).get("total_samples", 0)
                    
                    if db_samples_count > trained_samples_count:
                        logger.info(
                            f"Background Retrain Scheduler: Date noi detectate! "
                            f"Mostre în DB: {db_samples_count}, mostre antrenate anterior: {trained_samples_count}."
                        )
                        needs_retrain = True
                    else:
                        logger.info(
                            f"Background Retrain Scheduler: Datele sunt la zi. "
                            f"Mostre în DB: {db_samples_count}, mostre antrenate: {trained_samples_count}."
                        )
                except Exception as e:
                    logger.error(f"Background Retrain Scheduler: Eroare la citirea metrics.json: {e}. Declanșăm reantrenare preemptivă.")
                    needs_retrain = True
            else:
                logger.info("Background Retrain Scheduler: metrics.json nu există. Declanșăm antrenarea inițială.")
                needs_retrain = True
            
            if needs_retrain:
                logger.info("Background Retrain Scheduler: Se pornește pipeline-ul de reantrenare automat...")
                data_series = data_df['valoare']
                
                # Rulam pipeline-ul
                (trainer, evaluation_results, stability_stats, 
                 heldout_metrics, model_errors, backtest_predictions, best_model_name, 
                 plot_paths) = run_training_pipeline(data_series, heldout_days=14)
                
                # Salvam modelele, metricile si raportul
                models_dir = os.path.join(os.path.dirname(__file__), "..", "models")
                save_models_and_metrics(trainer, evaluation_results, stability_stats,
                                       heldout_metrics, backtest_predictions, best_model_name, plot_paths, models_dir=models_dir)
                
                # Generează automat prognoza din baza de date
                generate_forecast_internal(days=7)
                logger.info("Background Retrain Scheduler: Reantrenare completată cu succes.")
        except Exception as e:
            logger.exception(f"Background Retrain Scheduler: Eroare în timpul verificării/reantrenării: {e}")

    # Rulam verificarea la startup
    check_once()
    
    # Scheduler intern: rulează verificarea o dată la fiecare oră (3600 secunde)
    while True:
        time.sleep(3600)
        logger.info("Background Retrain Scheduler: Se rulează verificarea periodică...")
        check_once()


@app.on_event("startup")
def startup_event():
    """Inițializează baza de date la pornire și pornește scheduler-ul de reantrenare."""
    try:
        init_db()
        logger.info("Baza de date a fost inițializată cu succes la startup.")
        
        # Pornire scheduler de reantrenare în fundal
        scheduler_thread = threading.Thread(target=check_and_retrain_on_startup, daemon=True)
        scheduler_thread.start()
        logger.info("Scheduler-ul de reantrenare în fundal a fost pornit.")
    except Exception as e:
        logger.error(f"Eroare la inițializarea bazei de date / scheduler: {e}")

# ============================================================
# HELPER FOR FORECAST GENERATION
# ============================================================
def generate_forecast_internal(days: int = 7) -> Dict[str, Any]:
    """
    Generează prognoza intern și o salvează în baza de date.
    Tratează corect modelul 'exponential' pentru care statsmodels nu oferă conf_int().
    """
    # Load data
    data_df = load_historical_data()
    if data_df is None or len(data_df) < 30:
        raise ValueError("Date insuficiente pentru prognoză.")
    
    data_series = data_df['valoare']
    
    # Load best model name
    best_model_name = load_best_model_name()
    if best_model_name is None:
        raise ValueError("Nu s-a găsit niciun model antrenat. Rulați mai întâi /api/train.")
    
    # Load model
    model = load_model(best_model_name)
    if model is None:
        raise ValueError(f"Eșec la încărcarea modelului {best_model_name}.")
    
    # Generate forecast
    if best_model_name == 'exponential':
        # Holt-Winters forecast
        forecast_values = model.forecast(steps=days)
        resid_std = np.std(model.resid)
        lower_95 = []
        upper_95 = []
        for i in range(days):
            val = forecast_values.iloc[i]
            # Standard error scaling with horizon
            se = resid_std * np.sqrt(i + 1)
            lower_95.append(val - 1.96 * se)
            upper_95.append(val + 1.96 * se)
        conf_int_lower = pd.Series(lower_95, index=forecast_values.index)
        conf_int_upper = pd.Series(upper_95, index=forecast_values.index)
    else:
        forecast_result = model.get_forecast(steps=days)
        forecast_values = forecast_result.predicted_mean
        conf_int = forecast_result.conf_int(alpha=0.05)  # 95% CI
        conf_int_lower = conf_int.iloc[:, 0]
        conf_int_upper = conf_int.iloc[:, 1]
    
    # Format output
    last_date = data_series.index[-1]
    forecast_list = []
    for i in range(len(forecast_values)):
        forecast_list.append({
            "date": (last_date + pd.Timedelta(days=i+1)).strftime('%Y-%m-%d'),
            "value": float(forecast_values.iloc[i]),
            "lower_95": float(conf_int_lower.iloc[i]),
            "upper_95": float(conf_int_upper.iloc[i])
        })
        
    # Salvează prognoza în baza de date
    save_forecast_to_db(best_model_name, forecast_list)
    
    return {
        "model": best_model_name,
        "forecast_days": days,
        "forecast": forecast_list,
        "timestamp": datetime.utcnow().isoformat()
    }

# ============================================================
# ENDPOINT 1: GET /api/rates (și alias-ul /historical)
# ============================================================
@app.get("/api/rates", response_model=List[Dict[str, Any]])
def get_rates_endpoint(limit: int = 100):
    """
    Returnează ultimele `limit` rate din baza de date.
    """
    if limit < 1 or limit > 10000:
        raise HTTPException(status_code=400, detail="limit trebuie între 1 și 10000")
    
    rates = get_rates(limit=limit)
    if not rates:
        raise HTTPException(status_code=404, detail="Nicio rată găsită")
    
    return rates

@app.get("/historical", response_model=List[Dict[str, Any]])
def get_historical_alias(limit: int = 100):
    """Alias pentru /api/rates conform planului de implementare."""
    return get_rates_endpoint(limit=limit)

# ============================================================
# ENDPOINT 2: POST /api/scrape
# ============================================================
@app.post("/api/scrape")
def post_scrape():
    """
    Declanșează rularea manuală a scraperului și reîncarcă datele în baza de date.
    """
    success, message = run_scraper()
    
    if not success:
        raise HTTPException(status_code=500, detail=f"Scrape failed: {message}")
    
    return {
        "status": "success",
        "message": message,
        "timestamp": datetime.utcnow().isoformat()
    }

# ============================================================
# ENDPOINT 3: GET /api/forecast/latest
# ============================================================
@app.get("/api/forecast/latest")
def get_forecast_latest():
    """
    Returnează cea mai recentă prognoză stocată în baza de date.
    """
    forecast_data = get_latest_forecast_db()
    if not forecast_data:
        raise HTTPException(
            status_code=404, 
            detail="Nu există nicio prognoză în baza de date. Rulați antrenarea sau generați o prognoză mai întâi."
        )
    return forecast_data

@app.get("/forecast/latest")
def get_forecast_latest_alias():
    """Alias pentru /api/forecast/latest conform planului de implementare."""
    return get_forecast_latest()

# ============================================================
# ENDPOINT 4: GET /api/runs (și alias-ul /models/best)
# ============================================================
@app.get("/api/runs")
def get_runs(limit: int = 1):
    """
    Returnează ultimele antrenări din metrics.json.
    """
    try:
        metrics_path = os.path.join(os.path.dirname(__file__), "..", "models", "metrics.json")
        
        if not os.path.exists(metrics_path):
            return {
                "runs": [],
                "count": 0,
                "message": "No training runs yet"
            }
        
        with open(metrics_path, "r") as f:
            metrics_data = json.load(f)
        
        run = {
            "best_model": metrics_data.get("best_model"),
            "n_samples": metrics_data.get("data_split", {}).get("total_samples"),
            "timestamp": metrics_data.get("timestamp"),
            "evaluation_results": metrics_data.get("timeseries_split", {}).get("evaluation_results"),
            "best_params": metrics_data.get("best_params"),
            "stability_stats": metrics_data.get("timeseries_split", {}).get("stability_stats"),
            "heldout_backtest": metrics_data.get("heldout_backtest")
        }
        
        return {
            "runs": [run],
            "count": 1,
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        logger.exception("Failed to get runs")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/models/best")
def get_best_model_alias(limit: int = 1):
    """Alias pentru /api/runs conform planului de implementare."""
    return get_runs(limit=limit)

# ============================================================
# ENDPOINT 5: POST /api/train
# ============================================================
@app.post("/api/train")
def post_train():
    """
    Antrenează ARIMA, SARIMAX, ExponentialSmoothing cu grid search.
    Salvează modelul optim și metrics, apoi generează și salvează prognoza implicită pe 7 zile.
    """
    try:
        # Load data
        data_df = load_historical_data()
        if data_df is None or len(data_df) < 30:
            raise HTTPException(status_code=400, detail="Insufficient data for training")
        
        data_series = data_df['valoare']
        
        # Run training pipeline
        (trainer, evaluation_results, stability_stats, 
         heldout_metrics, model_errors, backtest_predictions, best_model_name, 
         plot_paths) = run_training_pipeline(data_series, heldout_days=14)
        
        # Save models and plots
        models_dir = os.path.join(os.path.dirname(__file__), "..", "models")
        save_models_and_metrics(trainer, evaluation_results, stability_stats,
                               heldout_metrics, backtest_predictions, best_model_name, plot_paths, models_dir=models_dir)
        
        # Generează automat prognoza pe 7 zile și o salvează în DB
        forecast_res = generate_forecast_internal(days=7)
        
        return {
            "status": "success",
            "message": "Training completed and 7-day forecast saved to database.",
            "best_model": best_model_name,
            "best_mae_cv": float(evaluation_results[best_model_name]['mae']),
            "best_mae_heldout": float(heldout_metrics[best_model_name]['mae']),
            "evaluation_results": evaluation_results,
            "heldout_metrics": heldout_metrics,
            "stability_stats": stability_stats,
            "plots": plot_paths,
            "forecast": forecast_res["forecast"],
            "n_training": len(trainer.data_for_training),
            "n_heldout": len(trainer.data_heldout),
            "timestamp": datetime.utcnow().isoformat()
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Training failed")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/train")
def post_train_alias():
    """Alias pentru /api/train conform planului de implementare."""
    return post_train()

# ============================================================
# ENDPOINT 6: POST /api/retrain
# ============================================================
@app.post("/api/retrain")
def post_retrain():
    """
    Reantrenează modelele cu datele actualizate.
    Salvează modelul optim, apoi generează și salvează prognoza implicită pe 7 zile.
    """
    try:
        # Load data
        data_df = load_historical_data()
        if data_df is None or len(data_df) < 30:
            raise HTTPException(status_code=400, detail="Insufficient data for retraining")
        
        data_series = data_df['valoare']
        
        # Run training pipeline
        (trainer, evaluation_results, stability_stats, 
         heldout_metrics, model_errors, backtest_predictions, best_model_name, 
         plot_paths) = run_training_pipeline(data_series, heldout_days=14)
        
        # Save models and plots
        models_dir = os.path.join(os.path.dirname(__file__), "..", "models")
        save_models_and_metrics(trainer, evaluation_results, stability_stats,
                               heldout_metrics, backtest_predictions, best_model_name, plot_paths, models_dir=models_dir)
        
        # Generează automat prognoza pe 7 zile și o salvează în DB
        forecast_res = generate_forecast_internal(days=7)
        
        return {
            "status": "success",
            "message": "Retraining completed and 7-day forecast saved to database.",
            "best_model": best_model_name,
            "best_mae_cv": float(evaluation_results[best_model_name]['mae']),
            "best_mae_heldout": float(heldout_metrics[best_model_name]['mae']),
            "forecast": forecast_res["forecast"],
            "timestamp": datetime.utcnow().isoformat()
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Retraining failed")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/retrain")
def post_retrain_alias():
    """Alias pentru /api/retrain conform planului de implementare."""
    return post_retrain()

# ============================================================
# ENDPOINT 7: POST /api/forecast
# ============================================================
@app.post("/api/forecast")
def post_forecast(days: int = 7):
    """
    Folosește modelul câștigător pentru a face prognoze cu intervale 95% și le salvează în DB.
    """
    if days < 1 or days > 365:
        raise HTTPException(status_code=400, detail="days trebuie între 1 și 365")
    
    try:
        result = generate_forecast_internal(days=days)
        return result
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.exception("Forecast failed")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/forecast")
def post_forecast_alias(days: int = 7):
    """Alias pentru /api/forecast conform planului de implementare."""
    return post_forecast(days=days)

# ============================================================
# ENDPOINT 8: POST /api/chatbot/query
# ============================================================
@app.post("/api/chatbot/query")
def post_chatbot_query(req: ChatRequest):
    """
    Endpoint pentru interogarea chatbot-ului.
    """
    if not req.message:
        raise HTTPException(status_code=400, detail="Mesajul este obligatoriu.")
        
    try:
        response = chatbot_agent.query(req.message, req.history)
        return response
    except Exception as e:
        logger.exception("Chatbot query failed")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chatbot/query")
def post_chatbot_query_alias(req: ChatRequest):
    """Alias pentru /api/chatbot/query conform planului de implementare."""
    return post_chatbot_query(req)

# ============================================================
# HEALTH CHECK
# ============================================================
@app.get("/health")
def health():
    """Health check endpoint."""
    return {"status": "ok", "timestamp": datetime.utcnow().isoformat()}

# ============================================================
# FRONTEND STATIC SERVING & DIAGNOSTIC PLOTS
# ============================================================
@app.get("/")
def read_index():
    """Servește index.html din frontend."""
    from fastapi.responses import FileResponse
    index_path = os.path.join(os.path.dirname(__file__), "..", "..", "frontend", "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(index_path)

@app.get("/style.css")
def read_style():
    """Servește style.css din frontend."""
    from fastapi.responses import FileResponse
    css_path = os.path.join(os.path.dirname(__file__), "..", "..", "frontend", "style.css")
    if not os.path.exists(css_path):
        raise HTTPException(status_code=404, detail="style.css not found")
    return FileResponse(css_path)

@app.get("/app.js")
def read_app():
    """Servește app.js din frontend."""
    from fastapi.responses import FileResponse
    js_path = os.path.join(os.path.dirname(__file__), "..", "..", "frontend", "app.js")
    if not os.path.exists(js_path):
        raise HTTPException(status_code=404, detail="app.js not found")
    return FileResponse(js_path)

@app.get("/backend/models/plots/{filename}")
def read_plot(filename: str):
    """Servește graficele de diagnostic din backend/models/plots/."""
    from fastapi.responses import FileResponse
    plot_path = os.path.join(os.path.dirname(__file__), "..", "models", "plots", filename)
    if not os.path.exists(plot_path):
        raise HTTPException(status_code=404, detail="Plot not found")
    return FileResponse(plot_path)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7772)
