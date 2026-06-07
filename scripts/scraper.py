#!/usr/bin/env python3
"""
Scraper pentru MDL/RON (etapa 1).
- Face POST la cursbnr.ro/curs-valutar-bnr cu currency=MDL, dataStart=22/02/2020
- Parsează tabelul cu id="table-currencies" și salvează CSV în data/raw/
- Salvează/actualizează în SQLite (`backend/database/data.db`) în tabela `rate_historice`
- Evită duplicatele prin cheie primară (date,moneda)
- Folosește requests + beautifulsoup4 și logging

Rulează: python scripts/scraper.py
"""
import os
import csv
import sqlite3
import logging
from datetime import datetime
import requests
from bs4 import BeautifulSoup

# Config
URL = "https://www.cursbnr.ro/curs-valutar-bnr"
PAYLOAD = {"currency": "MDL", "dataStart": "22/02/2020"}
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; ProjectBot/1.0; +https://example.com)"}
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
DB_DIR = os.path.join(BASE_DIR, "backend", "database")
DB_PATH = os.path.join(DB_DIR, "data.db")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def ensure_dirs():
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(DB_DIR, exist_ok=True)


def fetch_html():
    logger.info("Trimite POST la %s cu payload %s", URL, PAYLOAD)
    r = requests.post(URL, data=PAYLOAD, headers=HEADERS, timeout=30)
    r.raise_for_status()
    return r.text


def parse_table(html):
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table", id="table-currencies")
    if table is None:
        raise RuntimeError("Nu am gasit tabelul cu id=\"table-currencies\" pe pagina")

    # Extract header
    thead = table.find("thead")
    headers = []
    if thead:
        ths = thead.find_all("th")
        headers = [th.get_text(strip=True) for th in ths]

    # Extract rows
    tbody = table.find("tbody")
    rows = []
    if tbody:
        for tr in tbody.find_all("tr"):
            cells = [td.get_text(strip=True) for td in tr.find_all("td")]
            if cells:
                rows.append(cells)

    return headers, rows


def normalize_row(cells, idx_date, idx_valoare):
    # Normalize a row using explicit column indices.
    # - `idx_date` points to the date column
    # - `idx_valoare` points to the 'Valoare MDL (exprimată în lei)' column
    # The currency must be constant 'MDL'. The 'Variație' column is ignored.
    if not cells or idx_date is None or idx_valoare is None:
        return None

    # Safe access to columns
    try:
        date_str = cells[idx_date].strip()
    except Exception:
        logger.debug("Date column missing in row: %s", cells)
        return None

    try:
        valoare_raw = cells[idx_valoare].strip()
    except Exception:
        logger.debug("Valoare column missing in row: %s", cells)
        return None

    # Normalize date (support common formats)
    date_obj = None
    for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%d.%m.%Y"):
        try:
            date_obj = datetime.strptime(date_str, fmt)
            break
        except Exception:
            continue
    if date_obj is None:
        try:
            date_obj = datetime.fromisoformat(date_str)
        except Exception:
            logger.debug("Nu am putut parsa data: %s", date_str)
            return None

    date_iso = date_obj.strftime("%Y-%m-%d")

    # Normalize value: remove spaces/NBSP, percent signs, replace comma with dot
    val = valoare_raw.replace(" ", "").replace("%", "") if isinstance(valoare_raw, str) else valoare_raw
    val = val.replace("\u00A0", "")
    val = val.replace(",", ".")
    try:
        val_float = float(val)
    except Exception:
        logger.debug("Nu am putut converti valoarea: %s", valoare_raw)
        return None

    # Currency is fixed for this scraper
    moneda = "MDL"

    return (date_iso, moneda, val_float)


def save_csv(rows, filename):
    path = os.path.join(RAW_DIR, filename)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["data", "moneda", "valoare"])
        for r in rows:
            writer.writerow(r)
    return path


def init_db(conn):
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS rate_historice (
            data TEXT NOT NULL,
            moneda TEXT NOT NULL,
            valoare REAL NOT NULL,
            PRIMARY KEY (data, moneda)
        )
        """
    )
    conn.commit()


def insert_rows(conn, rows):
    cur = conn.cursor()
    inserted = 0
    for r in rows:
        try:
            cur.execute(
                "INSERT OR IGNORE INTO rate_historice (data, moneda, valoare) VALUES (?, ?, ?)",
                (r[0], r[1], r[2]),
            )
            if cur.rowcount:
                inserted += 1
        except Exception as e:
            logger.debug("Eroare la inserare row %s: %s", r, e)
    conn.commit()
    return inserted


def reset_db_for_test():
    # Delete existing DB file so tests start from a clean slate
    if os.path.exists(DB_PATH):
        try:
            os.remove(DB_PATH)
            logger.info("Fisier DB sters pentru test: %s", DB_PATH)
        except Exception as e:
            logger.warning("Nu am putut sterge DB pentru test: %s", e)


def main():
    ensure_dirs()
    html = fetch_html()
    headers, raw_rows = parse_table(html)
    logger.info("Header gasit: %s", headers)

    # Determine column indices from headers
    def find_idx(substrs):
        for i, h in enumerate(headers):
            if not h:
                continue
            for s in substrs:
                if s.lower() in h.lower():
                    return i
        return None

    idx_date = find_idx(["data"]) or 0
    idx_valoare = find_idx(["valoare mdl", "valoare"]) or 1

    normalized = []
    for cells in raw_rows:
        nr = normalize_row(cells, idx_date, idx_valoare)
        if nr:
            normalized.append(nr)

    if not normalized:
        logger.warning("Nu am gasit randuri valide dupa parsare")
        return

    # Save CSV
    now = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    filename = f"mdl_rons_{now}.csv"
    csv_path = save_csv(normalized, filename)
    logger.info("Salvat CSV: %s (rows=%d)", csv_path, len(normalized))

    # Save to SQLite (do not reset DB automatically)
    conn = sqlite3.connect(DB_PATH)
    try:
        init_db(conn)
        inserted = insert_rows(conn, normalized)
        logger.info("Inserate %d randuri noi in baza de date %s", inserted, DB_PATH)
    finally:
        conn.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.exception("Eroare la rularea scraperului: %s", e)
        raise
