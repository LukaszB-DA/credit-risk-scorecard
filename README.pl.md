🇵🇱 Polski · 🇬🇧 [English version](README.md)

# Credit Scoring Model — Scorecard w Excelu (WoE/IV + regresja logistyczna MLE)

> Kompletny pipeline scoringu kredytowego zbudowany **od zera w Excelu**: ręczny binning WoE/IV,
> estymacja regresji logistycznej metodą największej wiarygodności (MLE) przez Solver,
> skalowanie karty scoringowej i pełny zestaw walidacyjny (AUC, KS, Gini, PSI).
>
> **Aktualna wersja: v2.** W sekcji 6 opisuję, jakie błędy znalazłem w v1 i jak je naprawiłem.

---

## 1. Cel projektu

Zbudowanie interpretowalnej karty scoringowej (scorecard) przewidującej prawdopodobieństwo
niespłacenia kredytu (PD, *probability of default*) na podstawie danych aplikacyjnych,
wraz z pełną walidacją zgodną z praktyką modelowania ryzyka kredytowego.

Projekt świadomie **nie korzysta z gotowych bibliotek ML** — każdy etap (binning, WoE, IV,
funkcja wiarygodności, ROC, KS, PSI) jest policzony jawnie w arkuszu, żeby pokazać zrozumienie
mechaniki, a nie tylko wywołanie `sklearn`.

## 2. Dane

- **Źródło:** zbiór *German Credit* (`credit-g`) z OpenML, pobrany w Pythonie funkcją
  `sklearn.datasets.fetch_openml("credit-g", version=1)`.
- **Wielkość:** 1000 obserwacji, 20 zmiennych objaśniających + zmienna celu `class`.
- **Kodowanie targetu:** `good → 0`, `bad → 1`, więc **zdarzeniem modelowanym (1) jest default**.
  Determinuje to kierunek WoE (`WoE = ln(GoodDist / BadDist)` → wyższy WoE = niższe ryzyko).
- **Pipeline pozyskania:** skrypt [`fetch_data.py`](scripts/fetch_data.py) pobiera dane, przekodowuje
  target i zapisuje surowy plik → CSV zaimportowany do Excela. Surowe dane są dołączone do repo
  jako [`credit_data.csv`](data/credit_data.csv) (1000 × 21, bez braków danych).
- **Podział train/test (700 / 300):** wykonany ręcznie w Excelu — dodano pomocniczą kolumnę z
  liczbami losowymi na wszystkich 1000 wierszach, posortowano po niej, a następnie podzielono na
  pierwsze 700 (train) i pozostałe 300 (test). Powoduje to przetasowanie rekordów względem
  oryginalnej kolejności z CSV — stąd porządek w `Dev_sample` różni się od pliku źródłowego.
- Zbiory są **rozłączne** — części treningowa i testowa nie mają wspólnych rekordów (brak *leakage'u*).

```python
# fetch_data.py (skrót)
data = fetch_openml("credit-g", version=1, as_frame=True)
df = data.frame.copy()
df['class'] = df['class'].map({'good': 0, 'bad': 1})
df.to_csv("credit_data.csv", index=False)
```

> Uwaga metodyczna: tablice WoE/IV wyznaczono **wyłącznie na próbie treningowej**
> (arkusz `Dev_sample` = 700 rekordów rozwojowych), a następnie *zastosowano* do próby
> testowej. Żadna informacja ze zbioru testowego nie trafia do binningu.

## 3. Struktura pliku (arkusze)

| Arkusz | Zawartość |
|---|---|
| `Dev_sample` | Surowa próba rozwojowa (700 rek.) — podstawa wyznaczenia WoE/IV |
| `Binning_WOE_IV` | Ręczny binning: Good/Bad, GoodDist/BadDist, **WOE**, IV per bin, IV total; tablice mapujące kategorie na biny |
| `credit_amount test` | Test jednorodności χ², V Cramera i test trendu Cochrana–Armitage'a uzasadniające binning `credit_amount` |
| `TRAIN_DATA` | 700 rek. treningowych: surowe cechy → WoE → logit → PD → punkty → score → decyzja |
| `TEST_DATA` | 300 rek. testowych, ten sam pipeline scoringowy |
| `TRAIN_AUC` / `TEST_AUC` | Punkty krzywej ROC (TPR/FPR liczone formułami po unikalnych progach PD) i pole AUC metodą trapezów |
| `TRAIN_SUMMARY` / `TEST_SUMMARY` | Współczynniki β, log-likelihood, AUC, KS, Gini, statystyki PD |
| `TRAIN_Histogram` / `TEST_Histogram` | Rozkład score w przedziałach co 20 pkt, obserwowany bad rate i decyzja per przedział |
| `SCORECARD_SCALING` | Parametry skalowania: PDO, Base score, Odds, Factor, Offset |
| `POINTS_TABLE` | Tablica punktów scorecardu per zmienna/bin |
| `PSI` | Population Stability Index (train vs test) po binach score |
| `Summary` | Polityka decyzyjna (progi), liczności i średnie PD w koszykach |
| `Documentation` | Dwujęzyczne (EN/PL) notatki: metodyka binningu i selekcji zmiennych |

## 4. Metodyka

1. **Binning + WoE/IV.** Zmienne pogrupowane w biny; dla każdego binu:
   `WoE = ln(GoodDist / BadDist)`, `IV_bin = (GoodDist − BadDist) · WoE`, `IV_total = Σ IV_bin`.
   Dla zmiennych numerycznych punktem wyjścia są percentyle zaokrąglone do „biznesowych” wartości;
   biny, które nie różnią się statystycznie, są łączone tak, aby WoE było monotoniczne.
   Dla `credit_amount` decyzję o połączeniu oparto na teście jednorodności χ² (szczegóły w sekcji 6).
2. **Selekcja zmiennych.** Próg włączenia IV ≥ 0,02, z dwoma wyjątkami:
   - `foreign_worker` (IV ≈ 0,046) odrzucono — ok. 97% jej IV pochodzi z komórki liczącej
     27 klientów (w tym 3 bad), więc sygnał jest niestabilny;
   - `personal_status` (IV ≈ 0,041) odrzucono — łączy płeć ze stanem cywilnym, czyli cechę
     wrażliwą, która nie powinna wpływać na decyzje kredytowe.

   **Finalny model: 11 z 20 zmiennych** — `duration`, `credit_amount`, `age`, `checking_status`,
   `credit_history`, `purpose`, `savings_status`, `employment`, `property_magnitude`,
   `other_payment_plans`, `housing`.
3. **Regresja logistyczna (MLE).** Model liniowy na zmiennych WoE; parametry β0…β11
   wyznaczone przez **maksymalizację log-wiarygodności w Solverze** (11 predyktorów + wyraz wolny).
   Rozwiązanie Solvera sprawdzono niezależnym dopasowaniem metodą Newtona–Raphsona w Pythonie
   (współczynniki zgodne z dokładnością < 0,0001).
4. **Skalowanie scorecardu.** `Factor = PDO / ln(2)`, `Offset = Base − Factor · ln(Odds)`.
   Parametry: **PDO = 30, Base score = 600, Odds = 20:1**, stąd Factor ≈ 43,28, Offset ≈ 470,34.
   Interpretacja: przy score 600 szansa dobry:zły = 20:1; każde 30 pkt podwaja szansę.
   Punkty mają standardową konwencję — **dodatnie punkty = niższe ryzyko**:
   `punkty_bin = −Factor · β · WoE`, `Score = Offset − Factor · β0 + Σ punkty`.
5. **Polityka decyzyjna:** Reject `< 500` · Manual review `500–579` · Accept `≥ 580`.
   Progi ustawiono tam, gdzie obserwowany bad rate na próbie treningowej przekracza ok. 30% i ok. 10%.

## 5. Wyniki (zweryfikowane)

| Metryka | Train (700) | Test (300) |
|---|---|---|
| **AUC** | 0,800 | 0,819 |
| **KS** | 0,479 | 0,549 |
| **Gini** | 0,600 | 0,637 |

- **PSI (train vs test) = 0,075** → poniżej 0,10. Ponieważ podział jest losowy, potwierdza to głównie
  spójność obu prób, a nie stabilność w czasie (zob. Ograniczenia).
- Test nieznacznie lepszy od train — mieści się w szumie przy N_test = 300 i nie jest sygnałem
  ostrzegawczym (brak leakage'u potwierdzony rozłącznością zbiorów).

Rozkład decyzji:

| Koszyk | Train: liczba | Train: obserwowany bad rate | Test: liczba | Test: obserwowany bad rate |
|---|---|---|---|---|
| Accept | 114 | 2,6% | 41 | 2,4% |
| Manual review | 304 | 18,4% | 139 | 13,7% |
| Reject | 282 | 55,3% | 120 | 54,2% |

Bad rate wyraźnie rośnie między koszykami na obu próbach, więc score porządkuje ryzyko zgodnie z założeniem.
Arkusz `Summary` podaje średnie *modelowe* PD w koszykach (train 4,6% / 18,4% / 54,6%) — stąd różnica
między 4,6% a obserwowanym 2,6% w koszyku Accept.

## 6. Co znalazłem w v1 i co naprawiłem (v2)

Opublikowałem v1 i po kilku miesiącach wróciłem do niej ze świeżym spojrzeniem i lepszym
warsztatem statystycznym. Ponowny audyt wykazał kilka problemów — część metodycznych, część
w mechanice skoroszytu. Stary model został w historii gita, więc obie wersje można porównać.

**Metodyka**

1. **Binning `credit_amount` uzasadniłem narracją, a nie testem.** W v1 zostawiłem niemonotoniczne
   WoE, argumentując, że łączenie binów „rozmyłoby” najsilniejsze biny, i dopisałem ekonomiczne
   wyjaśnienie, że małe kredyty są bardziej ryzykowne. Test jednorodności χ² pokazał, że biny 1–3
   (0–3000) w ogóle się nie różnią (χ² = 0,17, df = 2, p = 0,917, V Cramera = 0,02) — „garb” był szumem.
   **Poprawka:** biny 1–3 połączone w 0–3000. Finalne 4 biny są monotoniczne
   (bad rate 28,1% / 29,8% / 32,9% / 54,3%), związek pozostaje istotny
   (χ² = 13,73, df = 3, p = 0,003), a IV spadło tylko z 0,0846 do 0,0834.
2. **W modelu była zmienna wrażliwa.** `personal_status` łączy płeć ze stanem cywilnym,
   a w v1 miała największy współczynnik ze wszystkich predyktorów.
   **Poprawka:** zmienną usunięto i model wyestymowano ponownie. Wynik na teście nie ucierpiał
   (AUC 0,815 → 0,819, Gini 0,631 → 0,637), więc nie niosła informacji wartej ryzyka dyskryminacji.
3. **Nieprecyzyjne liczby w dokumentacji.** Opis `foreign_worker` podawał ok. 3,7% populacji;
   poprawnie jest 27 klientów = 3,9% (w tym 3 bad).
   **Poprawka:** wszystkie liczby w `Documentation` wyliczono ponownie z arkuszy.

**Mechanika skoroszytu**

4. **Wartości wklejone na sztywno.** W v1 tabela PSI, punkty krzywej ROC (TPR/FPR) oraz listy score
   zasilające histogramy były wklejone jako wartości, więc po każdej zmianie modelu po cichu by się
   zdezaktualizowały.
   **Poprawka:** cały skoroszyt liczy się teraz formułami — TPR/FPR z kolumny PD (`SORT` + `UNIQUE`
   po progach PD), listy score w histogramach z arkuszy scoringowych (`SORT` + `FILTER`), a PSI jest
   podpięte do histogramów.
5. **Dwie niespójne kolumny „Decision”.** Arkusze histogramów i PSI przypisywały decyzję według
   obserwowanego bad rate w przedziale, a arkusze scoringowe według progów score. Na teście dawało to
   sprzeczność dla score 540–579 (raz Accept, raz Manual review).
   **Poprawka:** każda etykieta decyzji wynika teraz z tych samych progów score.
6. **Niestandardowa konwencja znaków punktów.** W v1 dobre cechy miały ujemne punkty, a formuła
   końcowego score odwracała znak. Wynik był poprawny, ale trudny do odczytania.
   **Poprawka:** standardowa konwencja — dodatnie punkty = niższe ryzyko, a score je sumuje.
7. **Porządki:** literówka w nazwie arkusza (`SCORECARD_SCALLING` → `SCORECARD_SCALING`), wykres
   histogramu testowego pomijał pierwszy przedział score, a pozostałe formuły `LET/IF` z dwiema
   identycznymi gałęziami uproszczono do jednego wyszukiwania.

**Wnioski na kolejny model**

- Decyzja o łączeniu binów wymaga testu statystycznego, a nie narracji — a „wygląda niemonotonicznie”
  to nie to samo co „biny naprawdę się różnią”.
- Atrybuty wrażliwe trzeba odsiać *przed* modelowaniem, a nie opisywać w Ograniczeniach.
- Każda liczba w podsumowaniu powinna być formułą możliwą do prześledzenia do danych, nigdy wklejoną wartością.
- Punkty scorecardu lepiej mapować po etykiecie binu niż po wartościach zmiennoprzecinkowych
  (v2 nadal używa dokładnego wyszukiwania po floatach; działa, ale jest kruche).

## 7. Jak otworzyć

Skoroszyt modelu: [`Credit_risk_model.xlsx`](model/Credit_risk_model.xlsx).

> **Wymagany Microsoft Excel 2021 lub Microsoft 365.**
> Model korzysta z funkcji `XLOOKUP` oraz funkcji tablic dynamicznych (`FILTER`, `SORT`, `UNIQUE`).
> Excel 2019 i starsze ich nie obsługują i wyświetlą `#NAME?`. Inne arkusze (Google Sheets,
> nowsze wersje LibreOffice) obsługują te funkcje, ale skoroszytu w nich nie testowano.

## 8. Ograniczenia

Model zbudowano na zbiorze `credit-g` (OpenML) — klasycznym benchmarku, którego właściwości
wyznaczają sposób interpretacji wyników. Jest to scorecard **aplikacyjny** (nie behawioralny,
bez segmentacji), zwalidowany na jednorazowym, losowym zbiorze testowym. Należy go traktować
jako demonstrację *procesu* modelowania, a nie gotowy komponent produkcyjny.

- **Mały zbiór.** 1000 obserwacji (300 BAD) ogranicza ocenę stabilności, zwłaszcza dla rzadszej
  klasy BAD. Testy statystyczne mają przy tej wielkości ograniczoną moc.
- **Słabe pojedyncze predyktory.** W modelu wielozmiennowym część współczynników nie jest
  indywidualnie istotna (np. `credit_amount` z ≈ −1,2; `property_magnitude`, `other_payment_plans`
  i `housing` ok. −1,5). Zostały, bo przeszły próg IV i mają oczekiwany znak, ale ostrzejsza
  selekcja zmiennych to rozsądny kolejny krok.
- **Brak walidacji out-of-time.** Podział jest losowy, nie czasowy — zachowanie modelu w czasie
  pozostaje nieznane.
- **Brak zmiennych behawioralnych.** Wyłącznie dane aplikacyjne; produkcyjne modele PD korzystają
  też z danych transakcyjnych i historii rachunku.
- **Brak segmentacji.** Jeden model dla całej populacji; w produkcji często stosuje się segmenty
  (produkt, przedział wieku, pre-scoring itd.).
- **Brak braków danych.** Zbiór jest kompletny, więc nie da się ocenić jakości imputacji ani wpływu
  missingów (część „braku” jest zakodowana jako kategoria, np. *no checking account*).
- **Logit bez regularyzacji.** W zasadzie podnosi to ryzyko overfittingu na małej próbie. Dwie
  przesłanki przeczą jednak *istotnemu* przeuczeniu: wynik na teście dorównuje/przewyższa train
  (AUC 0,819 vs 0,800), a samo grube binowanie WoE jest silnym regularyzatorem redukującym
  efektywne stopnie swobody. Dopasowanie z karą L2 pozostaje sensownym testem odporności.
- **Częściowe pokrycie driftu.** PSI policzono na poziomie score (0,075); przy losowym podziale
  odzwierciedla ono spójność prób, a nie drift. Stabilności per-zmienna (CSI) ani driftu w czasie
  nie badano.
- **Ograniczone testy fairness.** `personal_status` (kodującą płeć) wyłączono z modelu, ale formalnej
  oceny biasu nie przeprowadzono. W modelu pozostaje `age` — typowa w scorecardach aplikacyjnych,
  ale w prawie UE również cecha chroniona, więc w realnym wdrożeniu wymagałaby przeglądu.
- **Brak walidacji produkcyjnej.** Model nie był testowany na danych operacyjnych ani w środowisku
  scoringowym.
- **Benchmarkowy charakter danych.** `credit-g` jest zbiorem edukacyjnym; zmienne są uproszczone
  i nie odzwierciedlają pełnej struktury danych kredytowych.

## 9. Odtwarzalność i dalsze kroki

Zbudowano i zweryfikowano na:

| Komponent | Wersja |
|---|---|
| Python | 3.14 |
| pandas | 3.0.3 |
| scikit-learn | 1.9.0 |

`fetch_openml("credit-g", version=1)` przypina wersję zbioru z OpenML, więc surowe pobranie jest
stabilne między środowiskami. Uwaga: podział 700/300 wykonano ręcznie w Excelu (bez ustalonego
ziarna), więc *dokładnej* partycji nie da się odtworzyć z samego skryptu — wynikowe arkusze
train/test są zapisane w skoroszycie.

Naturalne rozszerzenia: kalibracja PD, walidacja out-of-time, reject inference, CSI per-zmienna,
formalny test fairness, ostrzejsza selekcja zmiennych oraz porównanie z modelem regularyzowanym L2.

---

*Autor: [LukaszB-DA](https://github.com/LukaszB-DA) · Projekt portfolio — modelowanie ryzyka kredytowego / quantitative analytics.*
