# 2. Przepustowość kontra obliczenia

Cel: policzyć na kartce, ile co najmniej trwa jeden token, i porównać to z pomiarem. Rachunek dla samych ekspertów jest w [WYJASNIENIE.md, punkt 1](../WYJASNIENIE.md). Tu dochodzi reszta modelu i wykres roofline.

## Dlaczego jeden token to czytanie pamięci

Model językowy pisze tekst po kawałku. Kawałek to **token**. Tworzenie kolejnych tokenów nazywa się **dekodowaniem**. W jednej rozmowie każdy krok przetwarza jeden token, więc każda macierz wag jest mnożona przez jeden wektor.

W trenowaniu sieci wizyjnej ten sam filtr działa na wielu pikselach i obrazach. Raz odczytana waga pracuje wiele razy. Przy jednym tokenie waga jest odczytana z pamięci, użyta raz (mnożenie i dodawanie, czyli 2 FLOP) i porzucona.

## Dolna granica z kształtów

Model: Qwen3-30B-A3B, 48 warstw. Wagi są **skwantyzowane**: każda ma 4 bity, a każda grupa 64 wag ma jeszcze skalę i przesunięcie po 16 bitów. Razem 4 + 32/64 = 4,5 bitu, czyli 0,5625 bajtu na wagę.

| Część | Wagi | Bajty |
|---|---|---|
| 8 ekspertów, po 3 macierze 2048×768 | 8 · 3 · 1 572 864 = 37,7 mln | 21,2 MB |
| atencja: `q_proj` i `o_proj`, 2048×4096 | 2 · 8,39 mln | 9,4 MB |
| atencja: `k_proj` i `v_proj`, 2048×512 | 2 · 1,05 mln | 1,2 MB |
| **warstwa** | | **31,8 MB** |
| `lm_head`, 2048×151936 | 311 mln | 175 MB |

**Atencja** to część warstwy, która patrzy na wcześniejsze tokeny. **`lm_head`** to ostatnia macierz. Zamienia wektor na ocenę każdego słowa ze słownika. Te oceny to **logity**. Tabela pomija router (ok. 0,15 MB na warstwę) i normalizacje.

Suma: 48 · 31,8 + 175 = **1701 MB na token**.

Wartości 31,8 MB i 175 MB podaje też `docs/ACHIEVEMENTS.md` (wpisy 2026-11-11 i 2026-12-22). Starsze pliki (np. `docs/visual`) podawały 1,9 GB i sufit 126 tokenów/s. To był błąd: z kształtów wychodzi 1,70 GB, czyli około 141 tokenów/s przy 240 GB/s.

## Która przepustowość?

- 273 GB/s: dane katalogowe (`docs/RESULTS.md`).
- 204–239 GB/s, mediana 232: 40 ostatnich sond na zasilaniu sieciowym (`runs/hw_probe.json`, stan z 2026-12-22).
- 228 GB/s: wartość użyta we wpisie z 2026-12-22 w `docs/ACHIEVEMENTS.md` i w tym tekście.
- 240 i 250 GB/s: starsze dokumenty projektu.

Procent granicy zawsze zależy od tego wyboru. Trzeba go podawać razem z wynikiem.

## Granica a pomiar

1701 MB / 228 GB/s = **7,46 ms**. Pomiary pełnego modelu: `runs/r24/full_1.json`.

| Wersja, krótki kontekst | ms na token | Granica / pomiar |
|---|---|---|
| mlx-lm bez zmian | 10,47 | 71% |
| dokładne połączone kernele i wyższy limit bufora | 9,51 | 78% |

**mlx-lm** to biblioteka, która uruchamia modele językowe na MLX. **Kontekst** to cały dotychczasowy tekst rozmowy.

Brakujące 3 ms to nie jest jedna rzecz. Część to stały koszt każdego kernela. Mnożenie przez `o_proj` (4,72 MB) trwa 32,0 µs (`runs/r22/prefetch_micro_2.json`). To tylko 147 GB/s. Każde wywołanie ma stały koszt startu, a mała macierz nie ma na co go rozłożyć. Inną część opisuje [część 3](03_procesor_tez_hamuje.md).

## Roofline

**Intensywność arytmetyczna** (AI) to liczba FLOP na odczytany bajt. Wydajność ogranicza niższy z dwóch dachów:

`P = min(P_szczyt, AI · BW)`

Jeżeli jednego eksperta używa naraz `n` tokenów, jego wagi czyta się raz, a liczy `n` razy:

`AI = 2n / 0,5625 = 3,56 · n` FLOP/B

Szczyt zmierzony dla mnożenia bloków 8×8 to 6,2 TFLOPS (`docs/RESULTS.md`).

| n | AI | Dach pamięci przy 228 GB/s | Co ogranicza |
|---|---|---|---|
| 1 | 3,56 | 0,81 TFLOPS (13% szczytu) | pamięć |
| 4 | 14,2 | 3,24 TFLOPS | pamięć |
| 7,6 | 27,2 | 6,2 TFLOPS | punkt przegięcia |
| 16 | 56,9 | 13,0 TFLOPS | obliczenia |

Wnioski dla jednej rozmowy (n = 1):

- szybsze mnożenie nie pomoże, bo teoretycznie wystarcza 13% szczytu;
- pomaga czytanie mniejszej liczby bajtów i skracanie przerw między kernelami.

**Uwaga.** Roofline to granica, nie prognoza. Szczyt 6,2 TFLOPS dotyczy innego rodzaju mnożenia niż GEMV. To samo `o_proj` z wagami w pamięci podręcznej trwa 25,9 µs zamiast 32,0 µs. Szybszy odczyt skraca więc czas tylko o 19%. Reszta to liczenie i stały koszt.

## Długi kontekst

Atencja trzyma dla każdego tokenu dwa wektory, klucz i wartość, w **pamięci KV**. W tym modelu to 2 · 512 liczb po 2 bajty, czyli 2048 bajtów na token i warstwę. Kontekst 4022 tokenów daje 48 · 2048 · 4022 = 395 MB, które trzeba czytać w każdym kroku. To 1,73 ms przy 228 GB/s (szacunek).

Pomiar: czas rośnie z 10,47 do 13,38 ms, czyli o 2,9 ms (`runs/r24/full_1.json`). Same bajty tłumaczą więc około 60%. Reszta to otwarte pytanie nr 28 w `docs/RESEARCH_BACKLOG.md`.

## Ćwiczenia

1. Policz granicę dla 273 GB/s. O ile punktów zmieni się „procent granicy” dla 10,47 ms?
2. Ile FLOP ma jeden token (tylko wagi z tabeli)? Ile trwałoby to przy 6,2 TFLOPS?
3. `lm_head` trwa 0,769 ms, a skrócona wersja 0,357 ms (`docs/ACHIEVEMENTS.md`). Jakie przyspieszenie całego tokenu przewiduje rachunek dla 10,47 ms?
4. Przy 8 tokenach na eksperta kernel osiąga 55% granicy bajtów (`docs/ACHIEVEMENTS.md`, tabela „Efficiency by tile size”, 230 GB/s). Jaki byłby najlepszy wynik według roofline?
5. Zmień w skrypcie liczbę bitów na 8. Ile wyniesie granica?

```python
W = 48 * (8*3*2048*768 + 2*2048*4096 + 2*2048*512) + 2048*151936
bity = 4 + 32/64
print(W * bity / 8 / 228e9 * 1e3, "ms")
```

<details>
<summary>Odpowiedzi</summary>

1. 1701 / 273 = 6,23 ms, czyli 60% zamiast 71%. Różnica: 11–12 punktów bez żadnej zmiany w kodzie.
2. Wag jest 1701 MB / 0,5625 = 3,02 mld, więc 6,05 GFLOP. Przy 6,2 TFLOPS to 0,98 ms, około 7,6 razy mniej niż czytanie.
3. Oszczędność 0,412 ms, więc 10,47 / 10,06 = 1,04×. Pomiar pełnego modelu z domyślnymi limitami nie pokazał zysku (0,97–1,02×). Przyczyna jest w części 3.
4. AI = 28,4, więc obliczenia trwają 28,4 · 0,230 / 6,2 = 1,055 razy dłużej niż czytanie. Najlepszy możliwy wynik to 1 / 1,055 = 95% granicy bajtów. Zmierzone 55% oznacza, że kernel nie osiąga także szczytu obliczeń.
5. 8 + 0,5 = 8,5 bitu. 7,47 · 8,5 / 4,5 = 14,1 ms. Skrypt bez zmian drukuje 7,47 ms, a nie 7,46, bo nie zaokrągla rozmiaru warstwy.

</details>

Dalej: [3. Procesor też hamuje](03_procesor_tez_hamuje.md)
