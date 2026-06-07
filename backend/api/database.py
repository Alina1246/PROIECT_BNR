import sqlite3
import os
from contextlib import contextmanager
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "database", "data.db")

@contextmanager
def get_db():
    """Context manager pentru conexiune SQLite."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # Returnează dict-like rows
    try:
        yield conn
    finally:
        conn.close()

def init_db():
    """Inițializează tabelele în baza de date dacă nu există."""
    with get_db() as conn:
        cur = conn.cursor()
        # rate_historice
        cur.execute("""
            CREATE TABLE IF NOT EXISTS rate_historice (
                data TEXT NOT NULL,
                moneda TEXT NOT NULL,
                valoare REAL NOT NULL,
                PRIMARY KEY (data, moneda)
            )
        """)
        # prognoze
        cur.execute("""
            CREATE TABLE IF NOT EXISTS prognoze (
                data_prognoza TEXT NOT NULL,
                model TEXT NOT NULL,
                valoare REAL NOT NULL,
                lower_95 REAL NOT NULL,
                upper_95 REAL NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (data_prognoza, model)
            )
        """)
        conn.commit()

def get_latest_rate():
    """Returneaza cea mai recentă înregistrare din rate_historice."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""
            SELECT data, moneda, valoare 
            FROM rate_historice 
            ORDER BY data DESC 
            LIMIT 1
        """)
        row = cur.fetchone()
        return dict(row) if row else None

def get_rates(limit=100):
    """Returneaza ultimele N înregistrări din rate_historice."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""
            SELECT data, moneda, valoare 
            FROM rate_historice 
            ORDER BY data DESC 
            LIMIT ?
        """, (limit,))
        rows = cur.fetchall()
        return [dict(row) for row in rows]

def save_forecast_to_db(model_name, forecast_items):
    """Salvează punctele de prognoză pentru un model în baza de date."""
    now_str = datetime.utcnow().isoformat()
    with get_db() as conn:
        cur = conn.cursor()
        for item in forecast_items:
            cur.execute("""
                INSERT OR REPLACE INTO prognoze (data_prognoza, model, valoare, lower_95, upper_95, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (item['date'], model_name, item['value'], item['lower_95'], item['upper_95'], now_str))
        conn.commit()

def get_latest_forecast_db():
    """Returneaza ultima prognoză disponibilă (cea mai recent creată)."""
    with get_db() as conn:
        cur = conn.cursor()
        # Găsește cel mai recent timestamp de creere din tabela prognoze
        cur.execute("SELECT MAX(created_at) FROM prognoze")
        row = cur.fetchone()
        if not row or not row[0]:
            return None
        latest_created_at = row[0]
        
        # Selectează toate prognozele din acea rulare
        cur.execute("""
            SELECT data_prognoza as date, model, valoare as value, lower_95, upper_95, created_at
            FROM prognoze
            WHERE created_at = ?
            ORDER BY data_prognoza ASC
        """, (latest_created_at,))
        rows = cur.fetchall()
        if not rows:
            return None
        
        forecast_points = [dict(r) for r in rows]
        model_name = forecast_points[0]['model']
        
        return {
            "model": model_name,
            "forecast": forecast_points,
            "timestamp": latest_created_at
        }

