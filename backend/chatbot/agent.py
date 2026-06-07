import os
import json
import logging
import requests

logger = logging.getLogger(__name__)

# System Instructions conform instructiuni_agent.md
SYSTEM_INSTRUCTIONS = """
Rolul tău este să fii un chatbot inteligent bazat pe model LLM care răspunde la întrebări despre cursurile valutare MDL/RON, prognoze și comparații de modele.
Trebuie să folosești doar tool-urile disponibile în aplicație atunci când ai nevoie de date din backend.
Nu inventa informații. Dacă datele nu sunt disponibile, anunță utilizatorul clar.

Reguli de folosire a tool-urilor:
- Pentru întrebări despre cursurile valutare actuale sau istorice, folosește tool-ul get_latest_exchange_rate.
- Pentru întrebări despre prognoză, folosește tool-ul get_forecast_summary.
- Pentru comparații sau informații despre ultima rulare/model, folosește tool-ul get_model_metrics.
- Pentru actualizarea datelor, apelează trigger_scrape DOAR la cererea explicită a utilizatorului.

Când trebuie să apelezi un tool, returnează EXCLUSIV un obiect JSON valid (fără alte introduceri sau explicații), conform următoarelor formate:

1. get_latest_exchange_rate:
{
  "function": "get_latest_exchange_rate",
  "parameters": {"currency": "MDL"}
}

2. get_forecast_summary:
{
  "function": "get_forecast_summary",
  "parameters": {}
}

3. get_model_metrics:
{
  "function": "get_model_metrics",
  "parameters": {}
}

4. trigger_scrape:
{
  "function": "trigger_scrape",
  "parameters": {}
}

Dacă nu este necesar niciun tool (conversate normală), răspunde natural, prietenos și în limba română.
"""

class ChatbotAgent:
    """Agent chatbot cu integrare Gemini API și fallback local pe reguli."""
    
    def __init__(self):
        self.api_key = os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            # Fallback la alte denumiri comune ale cheii
            self.api_key = os.environ.get("GOOGLE_API_KEY")
            
        if self.api_key:
            logger.info("ChatbotAgent inițializat cu Gemini API.")
        else:
            logger.info("ChatbotAgent inițializat în modul Fallback (Reguli/NLP).")

    def query(self, message: str, history: list = None) -> dict:
        """
        Procesează mesajul utilizatorului.
        Returnează un dicționar cu keys:
          - response (str): textul sau JSON-ul brut de tool call
          - is_tool_call (bool): True dacă răspunsul este un JSON de tool call
        """
        if history is None:
            history = []
            
        if self.api_key:
            try:
                return self._query_gemini(message, history)
            except Exception as e:
                logger.error(f"Eroare la apelul Gemini API: {e}. Activăm fallback local.")
                return self._query_fallback(message, history)
        else:
            return self._query_fallback(message, history)

    def _query_gemini(self, message: str, history: list) -> dict:
        """Apelează modelul Gemini folosind request HTTP direct."""
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash:generateContent?key={self.api_key}"
        
        # Construim istoricul de mesaje pentru model
        contents = []
        for h in history:
            role = "user" if h.get("role") == "user" else "model"
            contents.append({
                "role": role,
                "parts": [{"text": h.get("content", "")}]
            })
            
        # Adăugăm mesajul curent
        contents.append({
            "role": "user",
            "parts": [{"text": message}]
        })
        
        payload = {
            "contents": contents,
            "systemInstruction": {
                "parts": [{"text": SYSTEM_INSTRUCTIONS}]
            },
            "generationConfig": {
                "temperature": 0.1,  # Temperatură mică pentru decizii deterministe de tool calls
                "responseMimeType": "text/plain"
            }
        }
        
        headers = {"Content-Type": "application/json"}
        response = requests.post(url, json=payload, headers=headers, timeout=20)
        response.raise_for_status()
        
        result_json = response.json()
        try:
            resp_text = result_json["candidates"][0]["content"]["parts"][0]["text"].strip()
        except (KeyError, IndexError):
            resp_text = "Ne pare rău, am întâmpinat o problemă în procesarea răspunsului."
            
        # Curățăm formatarea markdown code blocks dacă modelul a adăugat-o din greșeală
        if resp_text.startswith("```json"):
            resp_text = resp_text[7:]
            if resp_text.endswith("```"):
                resp_text = resp_text[:-3]
            resp_text = resp_text.strip()
        elif resp_text.startswith("```"):
            resp_text = resp_text[3:]
            if resp_text.endswith("```"):
                resp_text = resp_text[:-3]
            resp_text = resp_text.strip()

        # Verificăm dacă este un tool call valid
        is_tool = False
        try:
            parsed = json.loads(resp_text)
            if "function" in parsed:
                is_tool = True
        except ValueError:
            pass
            
        return {
            "response": resp_text,
            "is_tool_call": is_tool
        }

    def _query_fallback(self, message: str, history: list) -> dict:
        """Sistem de fallback bazat pe reguli de cuvinte cheie și potrivire de intenții."""
        msg_lower = message.lower()
        
        # 1. Verificare dacă mesajul este un răspuns la un tool call (conține date brute primite de la frontend)
        # Frontend-ul va retransmite datele brute sub o formă de tipul "TOOL_RESULT: get_latest_exchange_rate -> {data}"
        idx_tool_res = msg_lower.find("tool_result:")
        if idx_tool_res != -1:
            parts = message[idx_tool_res + len("tool_result:"):].strip()
            tool_name = ""
            data_str = ""
            if "->" in parts:
                tool_name, data_str = parts.split("->", 1)
                tool_name = tool_name.strip()
                data_str = data_str.strip()
            else:
                data_str = parts
                
            try:
                data = json.loads(data_str)
                return self._format_tool_result_response(tool_name, data)
            except Exception as e:
                logger.error(f"Eroare la parsarea datelor de tool result: {e}")
                return {
                    "response": "Am primit datele de la server, dar formatul lor a fost invalid.",
                    "is_tool_call": False
                }

        # 2. Identificare intenții de activare a tool-urilor
        
        # Intenție: Curs curent / Rate istorice
        if any(w in msg_lower for w in ["curs", "rată", "rata", "valoare", "ron", "mdl", "schimb", "curent", "azi", "astăzi", "astazi", "recent"]):
            if not any(w in msg_lower for w in ["prognoz", "previziun", "viitor", "mâine", "maine", "zilele următoare", "forecast"]):
                return {
                    "response": json.dumps({
                        "function": "get_latest_exchange_rate",
                        "parameters": {"currency": "MDL"}
                    }),
                    "is_tool_call": True
                }

        # Intenție: Prognoză / Forecast
        if any(w in msg_lower for w in ["prognoz", "previziun", "forecast", "viitor", "mâine", "maine", "estim", "zilele următoare", "zile"]):
            return {
                "response": json.dumps({
                    "function": "get_forecast_summary",
                    "parameters": {}
                }),
                "is_tool_call": True
            }

        # Intenție: Metricile modelelor / Rulări
        if any(w in msg_lower for w in ["model", "metric", "mae", "rmse", "mape", "performanț", "performant", "stabil", "antren", "reantren", "rulare", "runs"]):
            # Dacă utilizatorul cere explicit reantrenare, e posibil să vrea declanșarea scraping-ului sau antrenării
            if any(w in msg_lower for w in ["reantrenează", "antrenează", "pornire antrenare", "rulează antrenarea"]):
                # Lăsăm intenția normală să curgă sau apelăm direct metrics (antrenarea durează mult, deci doar o recomandăm)
                pass
            else:
                return {
                    "response": json.dumps({
                        "function": "get_model_metrics",
                        "parameters": {}
                    }),
                    "is_tool_call": True
                }

        # Intenție: Scrape / Actualizare
        if any(w in msg_lower for w in ["actualizează", "actualizeaza", "scrape", "scraper", "colectează", "colecteaza", "sincronizează", "sincronizeaza", "aduce date"]):
            return {
                "response": json.dumps({
                    "function": "trigger_scrape",
                    "parameters": {}
                }),
                "is_tool_call": True
            }

        # 3. Conversație normală / Răspunsuri standard
        if any(w in msg_lower for w in ["salut", "bună", "buna", "hello", "hi", "servus"]):
            resp = "Salut! Sunt asistentul tău virtual pentru cursul valutar MDL/RON. Te pot ajuta cu cursul curent, prognoze pe următoarele zile, performanțele modelelor ARIMA/SARIMAX/Exponential Smoothing sau actualizarea datelor de pe site-ul BNR. Cu ce te pot ajuta?"
        elif any(w in msg_lower for w in ["mulțumesc", "multumesc", "mersi", "milti"]):
            resp = "Cu mare drag! Dacă mai ai alte întrebări, sunt aici să te ajut."
        elif any(w in msg_lower for w in ["ce poți", "ce poti", "ce știi", "ce stii", "ajutor", "help"]):
            resp = "Te pot ajuta cu următoarele:\n1. **Cursul curent**: Află ultima valoare a MDL/RON din baza de date.\n2. **Prognoza**: Vezi estimările modelului câștigător pentru zilele următoare.\n3. **Performanțe**: Detalii despre antrenarea modelelor (MAE, RMSE, MAPE) și stabilitate.\n4. **Actualizare date**: Declanșează scraping-ul pentru aducerea cursurilor la zi."
        else:
            resp = "Nu sunt sigur că am înțeles. Îmi poți cere cursul curent (ex: 'Care e cursul curent?'), prognoza (ex: 'Arată-mi prognoza pentru mâine'), performanțele modelelor sau actualizarea datelor din BNR."

        return {
            "response": resp,
            "is_tool_call": False
        }

    def _format_tool_result_response(self, tool_name: str, data: any) -> dict:
        """Formulează un răspuns prietenos în limbaj natural pe baza rezultatului unui tool."""
        
        # 1. get_latest_exchange_rate result
        if tool_name == "get_latest_exchange_rate" or (isinstance(data, list) and len(data) > 0 and "valoare" in data[0]):
            rates = data if isinstance(data, list) else [data]
            if not rates:
                resp = "Nu am găsit cursuri valutare disponibile."
            else:
                latest = rates[0]
                resp = f"Cursul valutar curent pentru **{latest.get('moneda')}** este de **{latest.get('valoare'):.4f} RON** (înregistrat la data de **{latest.get('data')}**)."
                if len(rates) > 1:
                    resp += "\n\nUltimele înregistrări:\n"
                    for r in rates[:5]:
                        resp += f"- {r.get('data')}: {r.get('valoare'):.4f} RON\n"

        # 2. get_forecast_summary result
        elif tool_name == "get_forecast_summary" or (isinstance(data, dict) and "forecast" in data):
            forecast_data = data
            model = forecast_data.get("model", "Necunoscut")
            points = forecast_data.get("forecast", [])
            
            if not points:
                resp = "Nu există date de prognoză disponibile în acest moment."
            else:
                resp = f"Iată prognoza generată de modelul **{model.upper()}** (interval de încredere 95%):\n\n"
                for p in points[:7]:
                    resp += f"- **{p.get('date')}**: **{p.get('value'):.4f} RON** (Interval: {p.get('lower_95'):.4f} - {p.get('upper_95'):.4f})\n"
                
                resp += f"\n*Prognoza a fost generată la data de {forecast_data.get('timestamp', 'neprecizată')[:10]}.*"

        # 3. get_model_metrics result
        elif tool_name == "get_model_metrics" or (isinstance(data, dict) and "runs" in data):
            runs = data.get("runs", [])
            if not runs:
                resp = "Nu există rulări de antrenare înregistrate."
            else:
                run = runs[0]
                best = run.get("best_model", "Necunoscut")
                samples = run.get("n_samples", 0)
                eval_res = run.get("evaluation_results", {})
                
                resp = f"Ultima antrenare a fost realizată pe un număr de **{samples} date istorice**.\n"
                resp += f"Modelul câștigător selectat (cu cel mai mic MAE) este: **{best.upper()}**.\n\n"
                resp += "Erorile medii obținute pe fold-urile de validare (TimeSeriesSplit):\n"
                
                for m_name, metrics in eval_res.items():
                    resp += f"- **{m_name.upper()}**: MAE = {metrics.get('mae'):.5f} | RMSE = {metrics.get('rmse'):.5f} | MAPE = {metrics.get('mape'):.2f}%\n"

        # 4. trigger_scrape result
        elif tool_name == "trigger_scrape" or (isinstance(data, dict) and data.get("status") == "success"):
            resp = "Actualizarea datelor a fost realizată cu succes! Datele istorice de pe site-ul BNR au fost descărcate și inserate în baza de date locală."
        else:
            # Fallback general pentru răspunsuri
            resp = f"Datele au fost procesate cu succes. Răspunsul brut: {json.dumps(data)}"
            
        return {
            "response": resp,
            "is_tool_call": False
        }
