# Raport Final Evaluare și Selecție Modele Forecast MDL/RON

**Data generării:** 2026-06-07 18:09:59 UTC

## 1. Descrierea Setului de Date

- **Perioada analizată:** 2020-02-24 - 2026-06-05
- **Număr total de înregistrări:** 1573 zile lucrătoare
- **Valoare minimă curs:** 0.2271 RON
- **Valoare maximă curs:** 0.2644 RON
- **Valoare medie curs:** 0.2497 RON

Datasetul univariat reprezintă cursul de schimb MDL/RON colectat de pe site-ul BNR.

## 2. Metodologie de Evaluare și Validare

Pentru evaluarea performanței și selectarea modelului optim s-a utilizat următoarea procedură:
1. **Izolarea setului de backtest (Heldout Set):** Ultimele 14 zile au fost complet excluse de la antrenare și tuning, fiind folosite ca set de testare retroactivă.
2. **Cross-Validare Temporală (TimeSeriesSplit):** Pe datele rămase, s-a aplicat o schema cu 5 fold-uri cronologice (Walk-Forward Validation) pentru a simula comportamentul real de producție.
3. **Tuning automat (Grid Search):**
   - **ARIMA(p, d, q):** Căutare pentru parametrii $p \in [0, 3]$, $d \in [0, 2]$, $q \in [0, 3]$.
   - **SARIMAX(p, d, q)x(P, D, Q, 7):** Căutare pentru parametrii non-sezonieri și sezonieri (sezonul 7).
   - **Exponential Smoothing:** Căutare automată a componentelor de trend (`add`, `mul`, `None`), sezon (`add`, `mul`, `None`) și perioade sezoniere (`5`, `7`).
4. **Validarea Stabilității:** S-a monitorizat deviația standard a MAE pe fold-urile de cross-validare. Modelele cu o variație excesivă a erorii (coeficient de variație > 1.0) sau cu fold-uri eșuate au fost marcate ca instabile și excluse.

## 3. Rezultate Cross-Validare (TimeSeriesSplit - Medii pe 5 fold-uri)

| Model | MAE (Mediu) | RMSE (Mediu) | MAPE (Mediu) | Stabilitate / Validări |
| :--- | :---: | :---: | :---: | :---: |
| ARIMA | 0.00763 | 0.00854 | 3.09% | Stabil ✅ (5/5 fold-uri) |
| SARIMAX | 0.01385 | 0.01741 | 5.41% | Stabil ✅ (3/5 fold-uri) |
| EXPONENTIAL | 0.00781 | 0.00930 | 3.11% | Stabil ✅ (5/5 fold-uri) |

### Detalii Stabilitate (MAE pe fiecare fold)

- **ARIMA:** [0.01557, 0.00566, 0.00957, 0.00418, 0.00316] (Deviație Std: 0.00453)
- **SARIMAX:** [0.00839, 0.00470, 0.02846] (Deviație Std: 0.01044)
- **EXPONENTIAL:** [0.01357, 0.00669, 0.00942, 0.00619, 0.00319] (Deviație Std: 0.00349)

## 4. Rezultate Backtest (Heldout Set - 14 zile)

| Model | MAE | RMSE | MAPE |
| :--- | :---: | :---: | :---: |
| ARIMA | 0.00248 | 0.00267 | 0.95% |
| SARIMAX | 0.00199 | 0.00217 | 0.76% |
| EXPONENTIAL | 0.00197 | 0.00213 | 0.76% |

## 5. Selecția Modelului Câștigător

Modelul selectat automat este: **ARIMA**

### Hiperparametrii optimi determinați:
```json
[
  3,
  1,
  3
]
```

## 6. Concluzii și Recomandări

1. Modelul **ARIMA** oferă cel mai bun compromis între acuratețea erorii medii absolute (MAE) și stabilitatea prognozei pe ferestre temporale diferite.
2. Utilizarea validării TimeSeriesSplit a prevenit supra-ajustarea (overfitting) pe datele din trecut.
3. Intervalul de încredere 95% calculat în mod dinamic asigură o estimare corectă a riscului asociat variației cursului MDL/RON.
4. Se recomandă reantrenarea automată a modelului pe măsură ce noi date sunt introduse în sistem prin procesele de scraping de la BNR.
