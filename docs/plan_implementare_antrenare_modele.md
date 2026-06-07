# Plan de implementare: antrenare modele

## 1. Obiectiv general

Planul de implementare este dedicat construirii unui pipeline de forecast one-step-ahead pentru cursul MDL/RON, cu prognoză Z+1. Scopul este să pună în practică o abordare universitară, clară și reproductibilă pentru antrenarea, validarea și reantrenarea modelelor de serie temporală.

## 2. Date de intrare

-- Datele de intrare sunt furnizate printr-un fișier CSV ce conține istoricul cursului MDL/RON.

- Structura minimă a fișierului: `data`, `valoare`.
- Datele trebuie citite din cel mai recent CSV disponibil și actualizate înainte de fiecare reantrenare automată.

## 3. Preprocesare și curățare

-- Se încarcă CSV-ul MDL/RON și se verifică integritatea datelor.

- Se transformă coloana `data` în index de tip datetime și se ordonează cronologic.
- Se elimină duplicatele și se tratează valorile lipsă prin metode adecvate pentru date secvențiale.
  -- Se păstrează o singură serie univariată pentru `valoare` MDL/RON.

## 4. Obiectiv de forecast

-- Modelul trebuie să genereze forecast one-step-ahead pentru cursul MDL/RON.
-- Prognoza explicită este Z+1; pentru fiecare punct se estimează următoarea valoare disponibilă.
-- Se menține accentul pe o predicție univariată, pe seriile temporale ale cursului MDL/RON.

## 5. Modele obligatorii

Se vor implementa și compara obligatoriu următoarele modele:

- ARIMA(p,d,q)
- SARIMAX(p,d,q,s)
- Exponential Smoothing

## 6. Tuning de hiperparametri

- Pentru fiecare model se definește un spațiu de hiperparametri.
- ARIMA: valori posibile pentru p, d, q.
- SARIMAX: valori posibile pentru p, d, q și s (periodicitate sezonieră).
- Exponential Smoothing: componente de trend, sezon și parametri de netezire.
- Tuning-ul trebuie să fie automatizat și bazat pe validare adevărată pe date temporale.

## 7. Validare încrucișată pentru serii temporale

- Se folosește validare in-time series: TimeSeriesCrossValidation / TimeSeriesSplit.
- Se construiește o schemă de fold-uri cronologice care respectă ordinea temporală.
- La fiecare fold, se antrenează pe trecut și se testează pe un segment ulterior.
- Se menține separarea clară între date de antrenament și date de validare.

## 8. Metrica principală

- Metrica principală este MAE (Mean Absolute Error).
- Alegerea modelului câștigător și tuning-ul hiperparametrilor se bazează în primul rând pe MAE.
- RMSE și MAPE sunt păstrate doar ca metrici suplimentare pentru raportare.

## 9. Evaluare suplimentară

- Se calculează RMSE pentru a măsura penalizarea erorilor mari.
- Se calculează MAPE pentru interpretarea procentuală a erorii.
- Aceste metrici sunt folosite secundar și nu determină selecția principală.

## 10. Test de stabilitate

- Se compară MAE pe fold-urile de validare pentru a detecta variația erorii.
- Se verifică stabilitatea modelului în raport cu deviația MAE între fold-uri.
- Modelul trebuie să fie stabil și să aibă MAE cât mai mic, nu doar un singur rezultat excelent.
- Dacă variația erorii este mare, modelul este considerat mai puțin robust.

## 11. Schematica de testare

- Se păstrează ultimele 14 zile pentru evaluarea finală retroactivă.
- Se generează un backtest retroactiv pe ultimele 2 săptămâni.
- Evaluarea finală se face în urma rulării modelului pe această fereastră de test.

## 12. Selectarea modelului câștigător

- Se alege modelul cu cel mai bun MAE agregat pe fold-uri și pe backtest.
- Stabilitatea erorii între fold-uri este criteriu suplimentar.
- Alegerea este documentată printr-un raport clar, bazat pe MAE și consistența performanței.

## 13. Linie automată de reantrenare

- Se implementează un proces automatizat de reantrenare.
- Procesul citește cel mai recent CSV de intrare.
- Se optimizează hiperparametrii pentru ARIMA, SARIMAX și Exponential Smoothing.
- Se reantrenează toate modelele pe datele actualizate.
- Se salvează modelul câștigător împreună cu metadatele și valorile MAE.

## 14. Salvarea modelelor

- Modelul câștigător este salvat într-un format persistabil, cu metadate despre parametri.
- Se păstrează și modelele de referință pentru audit și comparare.
- Se stochează rezultatele de tuning și evaluare pentru fiecare rerulare.

## 15. Interval de încredere

- Pentru fiecare predicție trebuie calculat intervalul de predicție.
- Se generează intervale de încredere 95% pentru forecasturile one-step-ahead.
- Intervalele sunt folosite atât în raportare, cât și în vizualizare.

## 16. Vizualizare Plotly interactivă

-- Se construiește graficul Plotly pentru date reale și predicțiile modelului câștigător.
-- Graficul include istoricul MDL/RON pe ultimele 2 luni.
-- Se include prognoza retroactivă pe ultimele 2 săptămâni ca backtest.

- Se afișează curba de predicție și intervalul de predicție.
- Se vizualizează intervale de încredere 95% drept zonă umbrită.

## 17. Grafice pentru rezultatele testelor

- Se generează histogramă a erorilor pentru fiecare model.
- Se creează curba evoluției erorii în timp, pe fold-uri și pe backtest.
- Se afișează comparația MAE între modele într-un grafic comparativ.

## 18. Raport final

- Se redactează un raport final care include:
  - descrierea datasetului MDL/RON;
  - metodologia de tuning și validare temporală;
  - rezultatele MAE, RMSE, MAPE;
  - testul de stabilitate și variația erorii;
  - selecția modelului câștigător.
- Raportul include concluzii și recomandări pentru utilizare practică.

## 19. Cerințe academice

- Documentarea fiecărei etape este necesară și clară în raport.
- Soluția trebuie să fie reproductibilă și justificată din punct de vedere metodologic.
- Implementarea trebuie să respecte principiile de proiectare pentru serii temporale și forecasting.
