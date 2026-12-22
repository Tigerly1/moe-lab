# 5. Jak połączyć kernele i nie zmienić ani jednego bitu

Cel: umieć połączyć kilka kerneli w jeden tak, żeby wynik był identyczny, i umieć to udowodnić.

Wymaga [części 1](01_cuda_do_metal.md) i [części 4](04_jak_udowodnic_brak_straty.md). Kod: [`r26_hyper.py`](../../scripts/r26_hyper.py), [`r26_moe.py`](../../scripts/r26_moe.py), [`r26_delta.py`](../../scripts/r26_delta.py).

## Po co łączyć

Kernel, który czyta wynik poprzedniego, musi na niego poczekać. MLX wstawia wtedy **barierę**. W CUDA to samo dzieje się między kernelami w jednym strumieniu.

Czas małego kernela to głównie rozruch. `add_norm` przetwarza 16 KB i trwa 3,2 µs. Samo czytanie 16 KB trwałoby 0,07 µs.

Hyper-connection w Qwen4 to ok. 10 takich etapów z rzędu. Po połączeniu w 3 kernele czas spadł z ok. 38 do 19 µs. Występuje 80 razy na token.

## Co wolno połączyć

Granica między kernelami jest potrzebna, gdy następny krok wymaga **wszystkich** wyników poprzedniego.

```text
x (8192) --down--> w (256) --up--> 8192 --sigmoid, razy, średnia--> y (2048)
             ^                ^
             |                każdy wiersz `up` czyta całe w: granica
             każdy wiersz `down` czyta całe x: granica
```

Za `up` granicy nie ma. Wynik `y[d]` potrzebuje tylko 4 wierszy `up`, po jednym na strumień. Jedna grupa SIMD liczy te 4 wiersze, sigmoid, iloczyn i średnią. Zapis 8192 liczb pośrednich znika.

## Trzy reguły zgodności

**1. Zachowaj każde zaokrąglenie.** Oryginał zapisywał wynik pośredni do pamięci w bf16. W połączonym kernelu trzeba to zaokrąglenie wpisać:

```metal
float a = simd_sum(acc);    // fp32
T g = static_cast<T>(a);    // tu oryginał zapisywał bf16
T s = g * sigm(g);          // dalej liczymy na zaokrąglonej wartości
```

Bez drugiej linii wynik jest zwykle dokładniejszy, ale inny.

**2. Zachowaj kolejność dodawania.** Dotyczy trzech poziomów: wewnątrz wątku, między wątkami (`simd_sum`) i między grupami SIMD.

**3. Uważaj na kompilator.** Zapis `total += w * p` może stać się jedną operacją FMA z jednym zaokrągleniem. `#pragma METAL fp contract(off)` tego zabrania.

## Pułapka: ta sama operacja, inny kernel

Router Qwen3 dzieli 8 wag przez ich sumę. Pierwsza wersja dodawała po 4 liczby w wątku, tak jak robi MLX dla tablicy o kształcie `(8,)`. W modelu tablica ma jednak kształt `(1, 1, 8)`, a wtedy MLX dodaje liczby po kolei w jednym wątku. Zgadzały się wszystkie wybory ekspertów, ale 1566 z 6400 wag było innych.

Trzeba więc sprawdzić, **który** kernel biblioteka wybiera dla danego kształtu, a nie tylko co liczy.

## Test, który nie umie oblać, niczego nie dowodzi

Zepsuta celowo wersja kodu to **mutant**. Dobry test go wykrywa.

| Mutant bloku MoE | różnic w wyniku bf16 | różnic w sumie fp32 |
|---|---|---|
| brak (oryginał) | 0 | 0 |
| eksperci dodani od końca | **1** | 48 648 |
| wynik eksperta bez zaokrąglenia | 21 005 | 81 918 |

Z 81 920 wartości. Drugi wiersz to lekcja z tego projektu. Pierwszy test, na mniejszej liczbie przypadków, pokazał 0 różnic dla zepsutego kodu. Zaokrąglenie do bf16 zakryło błąd. Pomogło porównanie **przed** zaokrągleniem.

## Drugi błąd: test na niewłaściwym modelu

Zastępnik nie miał warstwy n-gram, a prawdziwy Qwen4 ma ją jako drugą warstwę. Warunek bezpieczeństwa w kodzie odsyłałby wtedy każdy token do zwykłej ścieżki. Wynik byłby poprawny, a zysk zerowy. Żaden test bitów by tego nie pokazał. Znalazła to osobna recenzja kodu.

Wniosek: poza bitami sprawdź, czy szybka ścieżka w ogóle się uruchamia.

## Sprawdzian na pełnym modelu

Po poprawce kernele uruchomiono na całym Qwen4 ([`r27_full_qwen4.py`](../../scripts/r27_full_qwen4.py)):

- **Czas:** 16,65 → 11,62 ms na token, 1,43×. Zastępnik przewidział 1,37–1,42×.
- **Bity:** równe dla czterech promptów i dla odpowiedzi o długości 1000 tokenów.
- **Szybka ścieżka:** skrypt liczy warstwy i przerywa pracę, jeżeli jest ich mniej niż 40.
- **Punkt odniesienia:** osobno zmierzono zwykłe `mlx_lm generate`. Zaniżona baza to najłatwiejszy sposób na fałszywy zysk.

## Ćwiczenia

1. Hyper-connection skrócono z 38 do 19 µs, a jest ich 80 na token. Ile milisekund to daje? W pełnym kroku zysk wyniósł ok. 1,5 ms (z 14,7 do 13,2 ms). Porównaj.
2. Które z tych par można połączyć w jeden kernel bez granicy: (a) `silu`, potem mnożenie przez skalar; (b) norma RMS wektora, potem mnożenie macierzy przez ten wektor; (c) mnożenie macierzy przez wektor, potem `softmax`?
3. Dlaczego odwrócenie kolejności ekspertów zmienia ponad połowę sum fp32, ale tylko jedną wartość bf16?
4. Zmień w `r26_hyper.py` wyrażenie `static_cast<T>(simd_sum(...))` na `simd_sum(...)` i przewidź, które kolumny `r26_mutants.py` się zmienią. Potem uruchom.
5. Projekt OGP w CUDA: warstwa liniowa, ReLU i warstwa liniowa. Ile kerneli wystarczy i gdzie jest granica?

<details>
<summary>Odpowiedzi</summary>

1. 80 · 19 µs = 1,52 ms. Zgadza się z krokiem. Nie zawsze tak jest: część operacji w kroku nakłada się na inne, więc mikrotest może zawyżać zysk.
2. (a) Tak, każdy element jest niezależny. (b) Nie wprost: norma wymaga wszystkich elementów. Można ją policzyć w każdej grupie od nowa, ale to dodatkowa praca. (c) Nie: `softmax` wymaga maksimum i sumy po wszystkich wierszach.
3. Zmiana kolejności rusza ostatnie bity 24-bitowej mantysy. bf16 zostawia 8 bitów. Różnica jest widoczna tylko wtedy, gdy suma leży tuż przy granicy zaokrąglenia, a szansa na to jest rzędu 2⁻¹⁶ na wartość.
4. Zależy od miejsca. Dla `up` zmieni się wejście bloku („up not rounded”: 24 787 różnic), a strumienie `h` zostaną bez zmian.
5. Dwa. ReLU można dołączyć do pierwszej warstwy, bo działa na każdym wyniku osobno. Druga warstwa czyta cały wektor, więc przed nią jest granica.

</details>

Wstecz: [4. Jak udowodnić brak straty](04_jak_udowodnic_brak_straty.md)

Dalej: [6. Ściana bajtów](06_sciana_bajtow.md)
