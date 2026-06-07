# Plan de implementare

## 1. Obiectiv

Proiectul final universitar urmărește realizarea unei aplicații complete pentru colectarea, stocarea, prognozarea și afișarea cursului valutar. Soluția trebuie să demonstreze:

- integrarea unui frontend și a unui backend;
- un scraper pentru colectarea cursurilor BNR;
- gestionarea unei baze de date cu date istorice și forecasturi;
- compararea și selectarea celui mai bun model de forecasting;
- evaluarea performanței cu metrici relevante;
- vizualizarea rezultatelor într-un grafic Plotly interactiv cu intervale de încredere 95%;
- integrarea unui chatbot LLM care folosește un tool dedicat pentru a obține ultima prognoză din baza de date.

## 2. Arhitectură generală

Arhitectura proiectului este modulară și separă clar responsabilitățile:

- Componenta de scraping colectează datele valutare oficiale.
- Baza de date stochează date istorice și prognoze.
- Backend-ul oferă API pentru date, antrenare, prognoză, reantrenare și chatbot.
- Frontend-ul afișează grafice, tabele și oferă interacțiune cu utilizatorul.
- Chatbot-ul LLM răspunde în limbaj natural și poate accesa ultima prognoză printr-un tool.
- Toate componentele comunică prin API-uri bine definite și prin baza de date centrală.

## 3. Componenta de scraping

Scraperul este responsabil pentru colectarea și preprocesarea datelor BNR în format structurat. Cerințele tehnice și pașii operaționali sunt detaliați mai jos:

- Metodă de acces:
  - face request de tip `POST` către `cursbnr.ro/curs-valutar-bnr`.
  - trimite parametrii `currency=MDL` și `dataStart=22/02/2020` în payloadul POST-ului.

- Biblioteci și tratament erori:
  - folosește biblioteca `requests` pentru comunicația HTTP.
  - adaugă header `User-Agent` în request pentru compatibilitate cu serverul.
  - aplică `response.raise_for_status()` pentru a trata erorile HTTP și a opri execuția la eșec.

- Parsare HTML:
  - folosește `beautifulsoup4` pentru parsarea răspunsului HTML.
  - parsează tabelul HTML cu `id="table-currencies"`.
  - extrage header-ul tabelului din elementul `<thead>`.
  - extrage rândurile și valorile din celulele `<td>` din `<tbody>`.

- Normalizare și validare:
  - validează și normalizează capetele de coloană (`data`, `moneda`, `valoare`).
  - convertește `data` în format `YYYY-MM-DD` (datetime) și `valoare` în tip numeric.
  - tratează valorile lipsă și intrările duplicate.

- Persistență:
  - salvează rezultatul într-un fișier CSV local (format: `data`, `moneda`, `valoare`).
  - încarcă și sincronizează datele noi în baza de date a aplicației.

- Caracteristici operaționale:
  - rulare periodică programată și opțiune de lansare manuală de tip on-demand.
  - logging detaliat pentru fiecare execuție (timestamp, status, erori).
  - mecanism de detectare și evitare a duplicatelor înainte de inserție.

## 4. Componenta de bază de date

Baza de date trebuie să stocheze:

- date istorice de curs valutar;
- forecasturi generate;
- metadatele modelelor și evaluările lor.

Structura minimă propusă:

- tabel `rate_historice` cu date, monedă și valoare reală;
- tabel `prognoze` cu data prognozată, model, valoare prevăzută și interval 95%;
- tabel `modele` sau metadatele modelului câștigător pentru păstrarea evaluărilor.

Funcționalitate:

- acces rapid la ultima prognoză;
- întreținerea istoriei prognozelor pentru comparare;
- suport pentru interogări din backend și chatbot.

## 5. Componenta de antrenare modele

Se vor implementa și compara trei modele de forecasting:

- ARIMA
- SARIMAX
- Exponential Smoothing

Pași:

- preprocesare a seriei temporale
- împărțirea datelor în set de antrenament și test
- antrenarea fiecărui model
- generarea prognozelor pe setul de test
- calcularea intervalelor de încredere 95%

Evaluare:

- MAE
- RMSE
- MAPE

Rezultat:

- raport comparativ între modele
- alegerea modelului câștigător în funcție de performanță
- salvarea modelului selectat pentru reutilizare

## 6. Componenta de reantrenare

Reantrenarea modelelor trebuie să fie o componentă dedicată:

- poate fi lansată manual sau periodic;
- folosește datele actualizate din baza de date;
- reînvățe modele ARIMA, SARIMAX și Exponential Smoothing;
- reevaluează performanța pe aceleași metrici;
- actualizează modelul câștigător dacă este cazul.

Obiectiv:

- menținerea acurateței pe termen mediu și lung;
- reducerea derivelor modelului;
- păstrarea unui istoric al retrainerilor și al modelelor.

## 7. Backend API

Backend-ul va expune API pentru:

- date istorice
- ultima prognoză
- lansarea forecastului
- antrenare și reantrenare modele
- informații despre modelul câștigător
- interogarea chatbotului LLM

Endpoint-uri propuse:

- `GET /historical`
- `GET /forecast/latest`
- `POST /forecast`
- `POST /train`
- `POST /retrain`
- `GET /models/best`
- `POST /chatbot/query`

Responsabilități:

- validarea datelor și gestionarea erorilor;
- orchestrarea fluxurilor de modelare;
- interacțiunea cu baza de date;
- suport pentru tool-ul chatbot.

## 8. Frontend

Frontend-ul trebuie să ofere:

- vizualizare Plotly pentru date reale vs prognoză
- reprezentare a intervalelor de încredere 95% ca zonă umbrită
- afișarea metricilor MAE, RMSE, MAPE
- interfețe pentru rulare antrenare/reantrenare
- chat UI pentru LLM

Caracteristici:

- interactivitate și claritate în interpretarea datelor;
- actualizare dinamică a graficelor;
- consum de API REST din backend;
- acces la ultima prognoză și la rapoartele modelelor.

## 9. Chatbot LLM

Chatbot-ul LLM trebuie să:

- răspundă la întrebări în limbaj natural despre curs și prognoze;
- utilizeze un tool dedicat pentru a aduce ultima prognoză din baza de date;
- integreze informațiile obținute în răspunsul natural.

Implementare:

- backend-ul oferă tool-ul de acces `ultima prognoză`;
- logica agentului LLM decide când și cum să folosească tool-ul;
- răspunsul include date actuale, prognoză recentă și eventual explicații succinte.

## 10. Fluxul aplicației

Fluxul complet al aplicației este:

1. Scraper-ul colectează cursurile BNR.
2. Backend-ul salvează datele în baza de date.
3. Backend-ul antrenează modelele ARIMA, SARIMAX și Exponential Smoothing.
4. Se evaluează modelele cu MAE, RMSE și MAPE.
5. Se selectează și se salvează modelul câștigător.
6. Se generează forecastul următoarelor zile cu interval 95%.
7. Prognoza este stocată și expusă prin API.
8. Frontend-ul afișează graficele și rapoartele.
9. Chatbot-ul răspunde la întrebări și folosește ultimul forecast din baza de date.
10. Reantrenarea actualizează periodic modelul.

## 11. Livrabile finale

Livrabilele proiectului trebuie să includă:

- documentația de proiect și planul de implementare
- aplicația frontend/backend funcțională
- scraper-ul pentru cursurile valutare
- baza de date cu date istorice și forecasturi
- implementarea modelului ARIMA, SARIMAX și Exponential Smoothing
- evaluarea MAE, RMSE și MAPE
- selecția și salvarea modelului câștigător
- generarea forecastului cu interval 95%
- grafic Plotly interactiv
- chatbot LLM care utilizează tool pentru ultima prognoză
- instrucțiuni de utilizare și planuri rezultate din discuții

## 12. Structura directoarelor

Structura recomandată:

- `backend/`
  - `api/`
  - `services/`
  - `models/`
  - `database/`
  - `chatbot/`
- `frontend/`
  - `src/`
  - `components/`
  - `assets/`
- `data/`
  - `raw/`
  - `processed/`
  - `forecasts/`
- `models/`
  - `saved/`
  - `training/`
- `docs/`
  - `plan_implementare.md`
  - `instructiuni_agent.md`
- `reports/`
  - `evaluation/`
  - `charts/`
- `scripts/`
  - `scraper`
  - `train`
  - `retrain`
  - `forecast`
