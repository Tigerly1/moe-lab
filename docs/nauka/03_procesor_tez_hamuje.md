# 3. Procesor też hamuje

Cel: zrozumieć, co robi CPU, gdy GPU liczy token, i dlaczego tysiące małych operacji wydłużają krok.

## Od Pythona do GPU

W CUDA wywołanie kernela od razu trafia do kolejki. MLX działa inaczej.

1. **Graf.** Zapis `y = a @ b + c` niczego nie liczy. Tworzy węzły grafu: operacje i zależności. To **leniwa ewaluacja**.
2. **`mx.eval(y)`** układa węzły w kolejności, uruchamia je i czeka na wynik. **`mx.async_eval(y)`** robi to samo, ale nie czeka na koniec obliczeń.
3. **Kodowanie.** Dla każdego węzła CPU wybiera kernel, ustawia bufory i zapisuje polecenie w **buforze poleceń** (command buffer). To lista pracy dla GPU.
4. **Zatwierdzenie.** Pełny bufor trafia do GPU i dopiero wtedy może ruszyć.

W CUDA nie ma dokładnego odpowiednika bufora poleceń. Najbliżej są CUDA Graphs, ale tam nagrana lista jest używana wielokrotnie. MLX nagrywa ją przy każdym tokenie od nowa.

## Kiedy bufor się zamyka

Na M4 Pro domyślny limit to 50 operacji albo 50 „MB” różnych wejść. Naraz może czekać około 10 buforów (`docs/ACHIEVEMENTS.md`, wpis „why a cheaper lm_head gives nothing”). Potem CPU staje w `async_eval`.

W Qwen3-30B-A3B jedna tablica wag, na przykład `gate` wszystkich 128 ekspertów warstwy, ma około 100 MB. Do limitu wlicza się cała, choć kernel czyta z niej 8 fragmentów. Bufory zamykają się więc po kilku operacjach.

Szczegół: zmienna nazywa się `MLX_MAX_MB_PER_BUFFER`, ale MLX 0.33.0 dodaje liczbę elementów, a nie bajtów (zgłoszenie mlx#3192, zamknięte bez zmiany).

## Wyprzedzanie między tokenami

Następny token zależy od poprzedniego. CPU nie musi jednak znać jego wartości, żeby zbudować graf. Wystarczy uchwyt do wyniku. Funkcja `generate_step` w mlx-lm buduje więc token `t+1`, zanim `t` jest gotowy.

```text
bez wyprzedzania   CPU [buduj 1]          [buduj 2]
                   GPU          [licz 1 ]          [licz 2 ]

z wyprzedzaniem    CPU [buduj 1][buduj 2]   [buduj 3]
                   GPU          [licz 1    ][licz 2    ]
```

W idealnym przypadku krok trwa `max(CPU, GPU)`, a nie `CPU + GPU`. Trzy rzeczy to psują:

- za krótka kolejka: CPU czeka na miejsce i nie zdąży z następnym tokenem;
- zatrzymanie w środku, na przykład odczyt wartości przez `.item()` w każdej warstwie;
- CPU wolniejszy od GPU.

Pierwszy przypadek zdarzył się naprawdę. Tańszy `lm_head` nie skrócił tokenu na pełnym Qwen3-30B-A3B. Zaoszczędzony czas zamienił się w bezczynność GPU. Na małym modelu zastępczym ta sama zmiana z podniesionym limitem dała 1,05× i 1,06× (ten sam wpis).

## Ile kosztuje mała operacja

**Na GPU.** Sonda `runs/r13/dispatch_probe_default.json`: 48 warstw, w każdej jedno mnożenie macierzy i `n` małych operacji. Każda dodana operacja kosztuje 1,7 µs (`add`) albo 2,7 µs (`rms_norm`, normalizacja wektora). Operacje zależą od siebie, więc nie mogą się nakładać.

To koszt w sztucznym łańcuchu. W warstwie zbudowanej jak w Qwen3 usunięcie obu dodawań dało najwyżej 1,1 µs na warstwę (`docs/ACHIEVEMENTS.md`, runda 13b). Sonda zawyżała więc koszt.

**Na CPU.** Każdy węzeł trzeba utworzyć w Pythonie, posortować i zakodować. Przy małej liczbie operacji to się chowa za pracą GPU. Przy tysiącach już nie.

## Co robi `mx.compile`

`mx.compile(f)` wykonuje `f` raz na tablicach symbolicznych, bez danych, i zapisuje graf. To **śledzenie** (tracing). Kolejne wywołania z tymi samymi kształtami i typami:

- pomijają kod Pythona wewnątrz `f`;
- używają uproszczonego grafu;
- łączą sąsiednie operacje element po elemencie w jeden kernel.

Pułapki:

- tablica użyta w środku, ale niepodana jako argument, zostaje stałą;
- liczba Pythona zapamiętana w środku też zostaje stałą;
- nowy kształt oznacza nowe śledzenie.

To nie jest `nvcc -O3`. Duże mnożenia pozostają tymi samymi kernelami.

## Eksperyment r25

Model: Qwen4-35B-A3B. Pomiar na **zastępniku**: 4 prawdziwe warstwy powtórzone 10 razy, losowe wejście i `lm_head`. Krok to około 5700 małych operacji. Samo czytanie wag zajęłoby około 8,2 ms (szacunek), a krok trwa 16–17 ms (`docs/ACHIEVEMENTS.md`, 2026-12-22).

Skrypt [`r25_compiled.py`](../../scripts/r25_compiled.py) kompiluje całą warstwę. Wagi i stan są argumentami, więc warstwy tego samego rodzaju dzielą jeden ślad. Warstwa z pełną atencją jest kompilowana bez samej atencji, bo jej pamięć KV trzyma pozycję jako liczbę Pythona.

| Uruchomienie (`runs/r25/`) | Krok bez zmian | Krok po kompilacji | Czas CPU | Przyspieszenie |
|---|---|---|---|---|
| `qwen4_4.json` | 17,27 ms | 15,18 ms | 12,0 → 8,5 ms | 1,14× |
| `qwen4_5.json` | 16,79 ms | 15,44 ms | 11,7 → 8,4 ms | 1,10× |
| `qwen4_6.json` | 16,34 ms | 14,84 ms | 10,7 → 7,6 ms | 1,05× |

Czasy to mediany z 5 rund. Przyspieszenie to mediana stosunków z tej samej rundy, dlatego nie zawsze równa się ilorazowi kolumn.

Logity z 16 kroków były identyczne co do bitu. Znaczenie tego testu wyjaśnia [część 4](04_jak_udowodnic_brak_straty.md).

Czego ten wynik nie mówi: pełny Qwen4 nie był mierzony, a w tle działała przeglądarka.

**Sprostowanie z rundy 26.** Na zastępniku Qwen3 ta sama kompilacja nie dała nic (1,00×). Na Qwen4 łączenie kerneli na GPU dało ok. trzy razy więcej niż kompilacja ([część 5](05_kernel_co_do_bitu.md)). Procesor hamuje więc tylko część kroku.

## Ćwiczenia

1. Sonda r13 dla `rms_norm`: 1,551 ms przy n = 0 i 5,725 ms przy n = 32, 48 warstw. Policz koszt jednej operacji.
2. Ile czasu CPU przypada na jedną z 5700 operacji w `qwen4_4.json`? Ile zajęłoby `mx.eval` po każdej z 48 warstw Qwen3, jeżeli jedno kosztuje 130 µs?
3. CPU potrzebuje 3 ms, GPU 9 ms. Ile trwa krok bez wyprzedzania i z idealnym wyprzedzaniem? Co da skrócenie CPU o 1 ms, a co skrócenie GPU o 1 ms? Powtórz dla CPU = 12 ms.
4. W `qwen4_4.json` CPU oszczędza 3,5 ms, a krok tylko 2,1 ms. Podaj możliwą przyczynę.
5. Czy r25 dowodzi, że cały zysk pochodzi z CPU? Zaproponuj pomiar, który to rozdzieli.

<details>
<summary>Odpowiedzi</summary>

1. (5,725 − 1,551) ms / (32 · 48) = 4,174 ms / 1536 = 2,72 µs.
2. 12,0 ms / 5700 = 2,1 µs. Dla Qwen3: 48 · 0,13 = 6,2 ms, czyli ponad połowa tokenu, który trwa 10,5 ms.
3. Bez wyprzedzania 12 ms, z nim 9 ms. Przy wyprzedzaniu krótszy CPU nic nie daje (9 ms), a krótszy GPU daje 8 ms. Dla CPU = 12 ms: 21 ms i 12 ms. Teraz krótszy CPU daje 11 ms, a krótszy GPU nic.
4. Część pracy CPU była schowana za pracą GPU. Po jej usunięciu CPU dłużej czeka na GPU, więc krok skraca się mniej.
5. Nie. Kompilacja łączy też operacje, więc GPU dostaje mniej kerneli. Metal zapisuje w buforze poleceń chwilę startu i końca pracy GPU (`GPUStartTime`, `GPUEndTime`). Trzeba zsumować ten czas w obu wersjach. Jeżeli się nie zmienił, zysk pochodzi z CPU.

</details>

Dalej: [4. Jak udowodnić brak straty](04_jak_udowodnic_brak_straty.md)
