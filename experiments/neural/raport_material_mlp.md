# Materiał do raportu DOCX — metoda sieciowa MLP

Fragmenty gotowe do wklejenia. Styl spójny z raportem: przecinek dziesiętny,
terminologia techniczna, bez odwołań do wykładów. Edycję DOCX wykonuje zespół
ręcznie — poniżej oznaczono, gdzie każdy fragment trafia.

---

## 3.1 — NOWY ROZDZIAŁ: „Metoda sieciowa — MLP" (proponowane miejsce: rozdział 9, po wynikach klasycznych)

### 9.1. Motywacja i podejście

Trzy metody klasyczne (CURI, Tikhonow, BWTR) rozwiązują problem odwrotny
jawnie: budują liniowy model fizyczny — macierz wrażliwości S ∈ ℝ²¹⁰ˣ⁴⁰⁹⁶ —
a obraz odzyskują, odwracając układ równań z regularyzacją. Metoda sieciowa
odwraca tę logikę: wielowarstwowy perceptron (MLP) uczy się odwzorowania
pomiar→obraz bezpośrednio z par (Δm, maska), bez jawnego modelu propagacji
fali. Wejściem jest wektor 210 cech (górny trójkąt macierzy Δm = M − m_NULL po
tym samym preprocessingu outlierów, co metody klasyczne), wyjściem 4096 logitów
pikseli obrazu 64×64.

Konsekwencja tego podejścia jest zasadnicza i wymaga jawnego nazwania: sieć
rozwiązuje węższy, łatwiejszy problem. Wszystkie fantomy w zbiorze to zwarte
dyski o niemal identycznym polu (mediana 40 px, rozstęp międzykwartylowy
39–41 px). Model nadzorowany może więc wyuczyć się tej regularności jako prioru
i sprowadzić zadanie z pełnej rekonstrukcji 4096 niezależnych pikseli do
detekcji i lokalizacji obiektów o znanej geometrii. Metody klasyczne takiego
prioru nie posiadają — rekonstruują dowolny rozkład pikseli zgodny z pomiarem.
Rozdział 9.3 dowodzi, że poza priorem kształtu model faktycznie odczytuje
sygnał pomiarowy (a nie odtwarza zapamiętane położenia), a rozdział 10
omawia konsekwencje tego kompromisu.

### 9.2. Architektura i konfiguracja

Sieć gęsta o dwóch warstwach ukrytych: 210 → 512 → 1024 → 4096. Po każdej
warstwie ukrytej: normalizacja wsadowa (BatchNorm), aktywacja ReLU i dropout
0,3. Wyjście (4096 logitów) przechodzi przez funkcję sigmoidalną, dając mapę
prawdopodobieństw przynależności pikseli do wtrącenia; binaryzacja progiem 0,30
daje maskę. Liczba parametrów uczonych: 4 834 816 (4,83 mln).

Trzy decyzje konstrukcyjne wymagają uzasadnienia:

- **Standaryzacja wejścia (z-score) liczona wyłącznie na zbiorze treningowym.**
  Parametry (μ, σ per cecha) są wyznaczane z train i aplikowane do walidacji
  i testu. Standaryzacja z całości danych stanowiłaby wyciek informacji ze
  zbiorów oceny do uczenia.
- **Inicjalizacja obciążenia warstwy wyjściowej wartością −4,0.** Sigmoida
  z argumentu −4,0 daje ≈ 0,018, co odpowiada a priori gęstości wtrąceń
  (1,99 % pikseli zbioru treningowego). Bez tej inicjalizacji pierwsze epoki
  uczenia są marnowane na sprowadzenie wyjścia z wartości 0,5 do właściwej
  skali rzadkości.
- **Strata BCE z wagą klasy pozytywnej równą 1 (bez ważenia).** Uzasadnienie
  empiryczne — patrz 9.2.1.

Tabela hiperparametrów (wszystkie dobrane na walidacji):

| Hiperparametr | Wartość | Uzasadnienie |
|---|---|---|
| Architektura warstw ukrytych | [512, 1024] | ablacja: płytsza sieć przewyższa głębszą (9.2.1) |
| Współczynnik uczenia | 3·10⁻⁴ | optimum ablacji; 10⁻² destabilizuje, 10⁻⁴ nie zbiega w budżecie |
| Dropout | 0,3 | najsilniejsza regularyzacja wśród konfiguracji nierozróżnialnych w IoU |
| Waga klasy pozytywnej (pos_weight) | 1,0 | czyste BCE; ważenie pogarsza IoU (9.2.1) |
| Obciążenie warstwy wyjściowej (init) | −4,0 | a priori gęstość wtrąceń ≈ 1,99 % |
| Próg segmentacji | 0,30 | maksimum IoU na walidacji; plateau 0,10–0,40 |
| Optymalizator | Adam, weight_decay 10⁻⁵ | — |
| Harmonogram uczenia | StepLR (krok 25, γ 0,5) | — |
| Rozmiar wsadu | 64 | — |
| Maks. epok / patience | 150 / 20 | wczesne zatrzymanie na stracie walidacyjnej |
| Ziarno losowe | 42 | reprodukowalność (numpy + torch) |

Implementacja: `ust_toolbox/reconstructors/neural.py`, klasa `MLPReconstructor`
dziedzicząca po wspólnym kontrakcie `BaseReconstructor` — sieć wpina się
w tę samą pętlę porównawczą i te same metryki, co metody klasyczne.

### 9.2.1. Dobór hiperparametrów — dwie obserwacje przeciwne intuicji

Cztery ablacje (po jednej zmiennej naraz wokół konfiguracji startowej),
wykonane wyłącznie na walidacji, dały dwa wyniki sprzeczne z domyślnymi
oczekiwaniami; oba mają czytelny mechanizm.

**Waga klasy pozytywnej: czyste BCE (1,0) zamiast wartości z niezbalansowania.**
Standardowa heurystyka przy 1,99 % pikseli pozytywnych nakazywałaby wagę równą
stosunkowi tła do wtrąceń (≈ 49). Ablacja pokazała monotoniczny spadek IoU wraz
ze wzrostem wagi: 0,975 (waga 1) → 0,938 (25) → 0,920 (49) → 0,906 (100).
Mechanizm jest widoczny w progu segmentacji dobieranym automatycznie: rośnie on
z 0,20 (waga 1) do 0,95 (waga 100), co oznacza, że ważenie zawyża przewidywane
prawdopodobieństwa i premiuje czułość kosztem precyzji. Tymczasem metryka
docelowa (IoU) karze fałszywie dodatnie i fałszywie ujemne piksele symetrycznie.
Inicjalizacja obciążenia wartością −4,0 sama wystarcza, by sieć nie utknęła
w przewidywaniu samego tła — dodatkowe ważenie jest zbędne i szkodliwe.

**Architektura: płytsza sieć przewyższa głębszą.** Konfiguracja startowa miała
cztery warstwy ukryte [512, 1024, 2048, 1024] (9,04 mln parametrów). Architektura
płytsza [512, 1024] (4,83 mln) osiągnęła wyraźnie wyższe IoU (0,974 wobec 0,920),
z największą przewagą w najtrudniejszej klasie trzech fantomów (0,952 wobec
0,877). Odwzorowanie Δm→pozycje dysków jest gładkie i niskowymiarowe; przy 2990
próbkach treningowych większa głębokość nie pomaga, a utrudnia optymalizację.
Finalny model jest więc 1,9× mniejszy od konfiguracji startowej i jednocześnie
dokładniejszy oraz mniej podatny na przeuczenie (stosunek straty walidacyjnej
do treningowej 1,52 wobec 2,64).

Wybór dropoutu 0,3 rozstrzygnięto na poziomie kombinacji finalnej: trzy warianty
(0,0; 0,2; 0,3) mieściły się w paśmie 0,005 IoU (statystycznie nierozróżnialne),
więc wybrano najsilniejszą regularyzację — najmniejszy rozjazd straty
walidacyjnej do treningowej.

---

## 3.2 — NAJMOCNIEJSZY PUNKT: „Weryfikacja uczciwości metody" (proponowane miejsce: rozdział 9.3)

### 9.3. Weryfikacja uczciwości: rekonstrukcja czy zapamiętywanie?

Wynik IoU 0,973 na zbiorze testowym — czterokrotnie wyższy niż najlepsza metoda
klasyczna — wymaga dowodu, że jest efektem rekonstrukcji z sygnału, a nie
zapamiętania rozkładu wtrąceń ze zbioru treningowego. Przedstawiamy pięć
niezależnych linii dowodowych oraz uczciwy bilans przypadków porażki.

**1. Brak wycieku danych między zbiorami.** Spośród 588 unikatowych masek
zbioru walidacyjnego tylko jedna występuje również w zbiorze treningowym;
wspólnych macierzy pomiarowych nie ma wcale. Standaryzacja wejścia i pomiar
referencyjny m_NULL są wyznaczane wyłącznie ze zbioru treningowego.

**2. Zgodność wyniku walidacyjnego i testowego.** IoU na próbkach z wtrąceniami
wynosi 0,977 na walidacji i 0,973 na teście — różnica 0,004. Model przeuczony
pamięciowo załamałby się na danych nigdy niewidzianych; spadek o 0,004 świadczy
o generalizacji.

**3. Stabilność per klasa — najrzadsza klasa wypada najlepiej.** Klasa jednego
fantomu (zaledwie 77 próbek w całym zbiorze) osiąga na walidacji IoU 0,996 —
wyżej niż częsta klasa dwóch fantomów (0,987) i klasa trzech (0,945). Gdyby
model „zgadywał typowe układy" wyuczone z częstych przypadków, załamałby się
właśnie na klasie najrzadszej; obserwujemy przeciwieństwo. Dokładność maleje
z liczbą fantomów, czyli z faktyczną trudnością problemu odwrotnego (nakładanie
się śladów w 210 pomiarach), a nie z rzadkością klasy.

**4. Reakcja na wejścia zaburzone (test prioru).** Zbadano odpowiedź modelu na
celowo zdegenerowane wejścia (zbiór testowy):
- czysty pomiar referencyjny m_NULL (brak sygnału) → predykcja pusta (0 px);
- szum gaussowski o amplitudzie rzeczywistego Δm → segmentacja pusta (0 px);
- permutacja cech rzeczywistej próbki (niszczy strukturę par czujników,
  zachowuje rozkład wartości) → odpowiedź stłumiona (51 px wobec 121 px dla
  sygnału oryginalnego);
- przeskalowanie sygnału ×0,5 i ×2 → rekonstrukcja niezmieniona (121 px,
  trzy komponenty w obu przypadkach).

Dwa ostatnie wyniki są kluczowe: model reaguje na *strukturę* opóźnień (które
pary czujników rejestrują wydłużony czas przelotu), a nie na ich amplitudę —
co jest fizycznie poprawne, bo o położeniu wtrącenia decyduje geometria
przeciętych promieni, nie siła sygnału. Zniszczenie tej struktury (permutacja)
tłumi odpowiedź, mimo zachowanego rozkładu wartości.

**5. Prior kształtu nazwany wprost.** Fantomy w zbiorze to niemal identyczne
dyski (mediana pola 40 px, rozstęp 39–41 px, mediana ekscentryczności 0,35).
Sieć uczy się tej regularności: kształt rysowanych obiektów jest zawsze dyskiem.
To nie jest jednak zapamiętywanie położeń — *czy* i *gdzie* rysować dyktuje
sygnał pomiarowy (punkty 3 i 4). Wykorzystanie prioru z rozkładu danych jest
prawidłową i zamierzoną własnością uczenia nadzorowanego, nie artefaktem.

**Uczciwy bilans porażek.** W klasie jednego fantomu na zbiorze testowym
(11 próbek) model daje 10 rekonstrukcji bezbłędnych i jedną całkowitą porażkę
(IoU = 0 — dysk umieszczony ponad 7 px od położenia rzeczywistego), stąd
średnia 0,909. To jedyna spośród 587 próbek z wtrąceniami, na której metoda
klasyczna (BWTR) okazała się lepsza. Pozostałe tryby porażki to scalanie
stykających się fantomów w jeden obiekt oraz przesunięcia o 2–4 px — błędy
typowe dla detekcji, nie dla odtwarzania zapamiętanych wzorców.

---

## 3.3 — AKTUALIZACJA ROZDZIAŁU WYNIKÓW (rozdział 8)

### Akapit wprowadzający tabelę (zastępuje/uzupełnia obecny wstęp 8)

Hiperparametry czterech metod zafiksowano po strojeniu na walidacji. Zbiór
testowy (641 próbek) użyto raz, do oceny końcowej wszystkich metod jednocześnie.
Tabelę wyników rozszerzono o metodę sieciową MLP oraz o dwie metryki dodatkowe:
ICC (współczynnik korelacji obrazu, korelacja Pearsona pikseli rekonstrukcji
i referencji) oraz RIE (względny błąd rekonstrukcji w normie L2), umożliwiające
zestawienie z pracami stosującymi te miary.

### Tabela: wyniki czterech metod + baseline na zbiorze testowym

| Metoda | IoU „all" | IoU (z wtrąceniami) | Dice | MSE | ICC | RIE | błąd poz. [px] |
|---|---|---|---|---|---|---|---|
| Dummy | 0,014 | 0,015 | 0,027 | 0,068 | −0,001 | 1,81 | 21,6 |
| Tikhonow | 0,019 | 0,020 | 0,037 | 0,327 | −0,032 | 3,97 | 14,99 |
| CURI | 0,240 | 0,262 | 0,372 | 0,181 | 0,406 | 2,84 | 6,96 |
| BWTR | 0,244 | 0,267 | 0,373 | 0,145 | 0,484 | 2,47 | 6,75 |
| **MLP** | **0,975** | **0,973** | **0,984** | **0,0007** | **0,984** | **0,118** | **0,13** |

IoU per klasa fantomów (test):

| Metoda | klasa 0 (n=54) | klasa 1 (n=11) | klasa 2 (n=426) | klasa 3 (n=150) |
|---|---|---|---|---|
| CURI | 0,000 | 0,177 | 0,248 | 0,305 |
| BWTR | 0,000 | 0,189 | 0,260 | 0,294 |
| **MLP** | **1,000** | **0,909** | **0,980** | **0,957** |

### Akapit o asymetrii pustych próbek (uczciwość metodologiczna)

Agregat „all" jest dla MLP zawyżony przez próbki pustej sondy (klasa 0): MLP
poprawnie przewiduje na nich pustkę (IoU = 1,0 z konwencji pustego zbioru),
podczas gdy metody klasyczne zawsze rekonstruują pseudo-struktury z szumu
(IoU = 0,0). Z tego powodu jako miarę zasadniczą przyjmujemy średnią po próbkach
z wtrąceniami (587 próbek) — i tam przewaga MLP pozostaje czterokrotna
(0,973 wobec 0,267 dla BWTR).

### Akapit o istotności statystycznej (uzupełnia istniejący test Wilcoxona BWTR vs CURI)

Sparowany test Wilcoxona na IoU per próbka (próbki z wtrąceniami, n = 587)
wykazał istotną przewagę MLP nad najlepszą metodą klasyczną: MLP wobec BWTR
p ≈ 8·10⁻⁹⁸ (mediana różnicy IoU +0,719, MLP lepszy na 586 z 587 próbek),
MLP wobec CURI p ≈ 1·10⁻⁹⁷ (586 z 587). Skala różnicy (mediana 0,72) wskazuje,
że nie jest to efekt strojenia, lecz odmiennej klasy podejścia.

### Akapit o profilu kosztów (wymiar wdrożeniowy)

Profil kosztów obliczeniowych MLP jest odwrotny niż metod klasycznych. Metody
klasyczne nie wymagają uczenia (kalibracja w sekundach), lecz każda predykcja
rozwiązuje układ równań (CURI 0,74 ms/próbkę, BWTR 0,19 ms/próbkę). MLP wymaga
jednorazowego uczenia (234 s na CPU), po czym inferencja jest najszybsza spośród
metod realnych (0,10 ms/próbkę — dwukrotnie szybciej niż BWTR). W scenariuszu
ciągłego monitorowania procesu profil ten jest korzystny.

---

## 3.4 — AKTUALIZACJA WNIOSKÓW: teza ogólność-vs-prior (rozdział 10 / wnioski)

### Akapit syntetyzujący tezę projektu

Zestawienie metod klasycznych i sieciowej ujawnia, że rozwiązują one różne
wersje tego samego zadania. Metody klasyczne odzyskują dowolny obraz zgodny
z pomiarem, bez założeń o jego strukturze, i płacą za tę ogólność limitem
IoU ≈ 0,245 — bliskim fizycznej granicy wykonalności dla modelu liniowego.
Granicę tę wyznacza plateau korelacji modelu prostego na poziomie 0,53 (reżim
bliskiego pola, długość fali porównywalna z czterokrotnością średnicy fantomu),
omówione w rozdziale 4. Metoda sieciowa rezygnuje z ogólności: uczy się
z danych, że obiekty są zwartymi dyskami o stałym rozmiarze, i wykorzystuje
ten prior do redukcji zadania do detekcji i lokalizacji, osiągając IoU 0,973.

Istotne jest, że MLP **omija** ograniczenie plateau modelu liniowego, a nie
je przekracza w ramach tego samego paradygmatu: ucząc odwzorowanie bezpośrednio
z par (pomiar, obraz), nie korzysta z jawnego modelu propagacji fali, którego
liniowość była źródłem sufitu 0,53. Wynik MLP jest jednak warunkowy względem
rozkładu danych treningowych — na obiektach o innym kształcie wtrąceń wymagałby
ponownego uczenia, podczas gdy metody klasyczne zadziałałyby bez zmian.

Wniosek dla diagnostyki przemysłowej: gdy struktura wtrąceń jest regularna
i dostępne są dane treningowe z wiarygodną etykietą referencyjną, uczenie
nadzorowane przewyższa metody klasyczne o rząd wielkości w jakości
rekonstrukcji. Gdy rozkład obiektów jest nieznany, zmienny lub dane treningowe
niedostępne, metody klasyczne pozostają wyborem bezpieczniejszym — nie zakładają
niczego o rekonstruowanym obrazie i są w pełni interpretowalne.

---

## 3.5 — BIBLIOGRAFIA (pozycje do dodania)

Pozycje do dopisania do wykazu literatury (numeracja do dostosowania do
istniejącej listy w raporcie):

1. Rumelhart, D. E., Hinton, G. E., Williams, R. J. (1986). *Learning
   representations by back-propagating errors.* Nature, 323(6088), 533–536.
   — podstawowa praca o uczeniu perceptronów wielowarstwowych metodą propagacji
   wstecznej błędu.

2. Paszke, A., Gross, S., Massa, F. i in. (2019). *PyTorch: An Imperative Style,
   High-Performance Deep Learning Library.* Advances in Neural Information
   Processing Systems, 32, 8024–8035. — biblioteka użyta do implementacji
   i uczenia sieci.

3. Arridge, S., Maass, P., Öktem, O., Schönlieb, C.-B. (2019). *Solving inverse
   problems using data-driven models.* Acta Numerica, 28, 1–174. — przeglądowe
   ujęcie rozwiązywania problemów odwrotnych metodami uczonymi z danych,
   kontekst metodologiczny dla podejścia nadzorowanego.

---

## 3.6 — LISTA AKTUALIZACJI LICZB W RAPORCIE DOCX

Miejsca wymagające zmiany przy edycji DOCX (numery wierszy z bieżącej wersji
`Raport Projekt 1 - UST Tomografia.docx`):

| Gdzie | Obecnie | Poprawić na | Uwaga |
|---|---|---|---|
| wiersz 20 (streszczenie/cel) | „11 modułów, **98** testów jednostkowych" | „16 modułów, **119** testów" | — |
| wiersz 161 (rozdz. 6, implementacja) | „11 modułów, **91** testów pytest" | „16 modułów, **119** testów" | **uwaga: raport jest wewnętrznie niespójny — 98 w w. 20, 91 w w. 161** |
| wiersz 10 (streszczenie) | „porównano **trzy** metody… CURI… Tikhonow… BWTR" | „porównano **cztery** metody… CURI… Tikhonow… BWTR oraz MLP (sieć gęsta)" | dodać MLP do wyliczenia |
| wiersz 12 (streszczenie, wyniki) | „BWTR — IoU = 0,2445… CURI… Tikhonow…" | dopisać: „MLP — IoU = 0,973 (próbki z wtrąceniami)" | najmocniejszy wynik na początku |
| wiersz 19 (cel pracy) | „zaimplementować **trzy** metody (CURI, Tikhonow, BWTR)" | „…trzy metody klasyczne… oraz metodę sieciową MLP jako rozszerzenie porównawcze" | — |
| wiersz 355 (rozdz. 8, wstęp) | „Hiperparametry **trzech** metod zafiksowane…" | „Hiperparametry **czterech** metod zafiksowane…" | — |
| wiersz 357 (tytuł Tab. 8) | „Wyniki CURI, Tikhonow i BWTR na zbiorze testowym" | „Wyniki CURI, Tikhonow, BWTR i MLP na zbiorze testowym" | rozszerzyć tabelę o wiersz MLP (dane: 3.3) |

Pozostawić bez zmian (poprawne):
- „Zespół: 3 osoby" / „3 osoby" w nagłówkach — liczba członków zespołu, nie metod.
- „identyczny preprocessing dla wszystkich trzech metod" (w. 74) — odnosi się do
  metod klasycznych dzielących pipeline outlierów; MLP używa tego samego
  preprocessingu, więc można rozszerzyć do „czterech", ale nie jest to błąd.
- Test Wilcoxona BWTR vs CURI p = 0,39 (w. 489) — pozostaje; dodać obok nowy
  test MLP vs BWTR (3.3).

Faktyczna liczba modułów (zweryfikowana): **16** plików `.py` z logiką
(bez `__init__.py`) w 7 pakietach: `data/` (2), `physics/` (2),
`preprocessing/` (3), `reconstructors/` (6, w tym `neural.py`),
`postprocessing/` (1), `evaluation/` (2); pakiet `visualization/` bez modułów.
Wcześniejsze „11 modułów" było nieaktualne niezależnie od dodania MLP.

Faktyczna liczba testów (zweryfikowana): **119** (`grep -c "def test_"` po
wszystkich plikach w `tests/`).

### Aktualizacja README.md (osobny plik, też do poprawy)

- wiersz 6–7: „Porównujemy **trzy** metody: CURI… Tikhonow… BWTR" →
  dodać czwartą: „oraz MLP (sieć gęsta, uczenie nadzorowane)".
- wiersz 44 (struktura): „reconstructors/ # CURI, Tikhonow, BWTR + klasa bazowa"
  → dopisać MLP.
