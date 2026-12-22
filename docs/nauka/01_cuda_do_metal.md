# 1. Od CUDA do Metala

Cel: przeczytać prawdziwy kernel z tego repozytorium, znając tylko CUDA. Tabela samych pojęć sprzętowych jest w [rozdziale 2.5](../thesis/rozdzial2_podstawy.md). Tu są odpowiedniki w kodzie.

## Słownik

**Metal** to interfejs GPU firmy Apple. Kernele pisze się w MSL (Metal Shading Language), dialekcie C++. **MLX** to biblioteka tablicowa, podobna do NumPy, która uruchamia takie kernele z Pythona.

| CUDA | Metal / MLX | Różnica |
|---|---|---|
| warp, 32 wątki | grupa SIMD, 32 wątki na M4 | wątek w grupie nazywa się linią (lane) |
| blok wątków | grupa wątków (threadgroup) | |
| `threadIdx` | `thread_position_in_threadgroup` | |
| `blockIdx` | `threadgroup_position_in_grid` | |
| rozmiar siatki w blokach | `grid` w MLX podaje liczbę **wątków** | częsta pomyłka przy przenoszeniu kodu |
| `__device__`, `__shared__` | `device`, `threadgroup` | przestrzeń adresowa jest częścią typu wskaźnika |
| `__syncthreads()` | `threadgroup_barrier(...)` | |
| `__shfl_xor_sync` | `simd_shuffle_xor` | |
| pętla z shuffle, która sumuje warp | `simd_sum(x)` | jedna funkcja |
| kompilacja przez `nvcc` | zwykle kompilacja w czasie działania | parametry szablonu podaje Python |

## Pamięć

- **Wspólna pamięć główna.** CPU i GPU mają tę samą pamięć. Nie ma odpowiednika `cudaMemcpy` z hosta na kartę. Ceną jest wspólna przepustowość: przeglądarka rysująca ekran potrafi zakłócić pomiar.
- **`device`** to pamięć główna, duża i wolna. Tu leżą wagi.
- **`threadgroup`** to mała, szybka pamięć grupy wątków, najwyżej 32 KB ([rozdział 2.5](../thesis/rozdzial2_podstawy.md)).
- **Zmienne lokalne** są w rejestrach, jak w CUDA.
- **SLC** to wspólna pamięć podręczna całego układu. Wagi użyte przed chwilą mogą przyjść z niej, co zawyża wynik pomiaru.

## Trzy różne bariery

1. **Wewnątrz grupy wątków.** `threadgroup_barrier(mem_flags::mem_threadgroup)` działa jak `__syncthreads()`. Muszą do niej dojść wszystkie wątki grupy. Kernel [`metal_q4_decode_v4.py`](../../moelab/variants/mlx/metal_q4_decode_v4.py) zapisuje sumy częściowe do `threadgroup float buf[K][RB]`, czeka na barierze, a potem je dodaje. Wiersze spoza zakresu oznacza flagą `ok` zamiast wyjść przez `return`, więc każdy wątek dociera do bariery.
2. **Między kernelami.** W jednym strumieniu CUDA kernele wykonują się po kolei. MLX koduje kernele w trybie współbieżnym, więc mogą się nakładać. MLX śledzi bufory: gdy kernel czyta to, co zapisał poprzedni, wstawia barierę. Bez wspólnego bufora kolejności nie ma. Ta zasada zepsuła kilka pomiarów w projekcie: samo `mx.depends` nie ustawiło kerneli w kolejce (`docs/ACHIEVEMENTS.md`, 2026-12-22).
3. **Między CPU a GPU.** `mx.eval` uruchamia obliczenia i czeka na wynik. Kosztuje około 130 µs (`docs/RESULTS.md`). Szczegóły: [część 3](03_procesor_tez_hamuje.md).

## Prawdziwy kernel

Plik: [`metal_simd_gemv.py`](../../moelab/variants/mlx/metal_simd_gemv.py), pierwszy z dwóch kerneli. Liczy początek **eksperta**, czyli małej sieci wewnątrz modelu. Wejściem jest wektor `x` o długości `D`, wyjściem wektor `h` o długości `F`:

`h = SiLU(W_gate · x) ⊙ (W_up · x)`, gdzie `SiLU(z) = z / (1 + e^(−z))`, a `⊙` to mnożenie element po elemencie.

Mnożenie macierzy przez wektor nazywa się **GEMV**. `K` to liczba ekspertów wybranych dla jednego tokenu (fragmentu tekstu), a `T` w kodzie MSL to typ liczb, np. `bfloat`.

```cpp
 1  uint lane = thread_index_in_simdgroup;
 2  uint row  = thread_position_in_grid.x / 32;
 3  uint slot = thread_position_in_grid.y;           // t*K + j
 4  if (row >= F) return;
 5  uint e = idx[slot];
 6  uint t = slot / K;
 7  const device T* xr = x + t * D;
 8  const device T* g  = w_gate + ((size_t)e * F + row) * D;
 9  const device T* u  = w_up   + ((size_t)e * F + row) * D;
10  float ag = 0.f, au = 0.f;
11  for (uint i = lane * 4; i < D; i += 32 * 4) {
12      float4 xv = float4(*(const device vec<T, 4>*)(xr + i));
13      ag += dot(xv, float4(*(const device vec<T, 4>*)(g + i)));
14      au += dot(xv, float4(*(const device vec<T, 4>*)(u + i)));
15  }
16  ag = simd_sum(ag);
17  au = simd_sum(au);
18  if (lane == 0) {
19      h[slot * F + row] = ag / (1.f + metal::exp(-ag)) * au;
20  }
```

- **1:** numer linii, od 0 do 31. Odpowiednik `threadIdx.x % 32`.
- **2:** cała grupa SIMD liczy jeden wiersz wyniku. Dzielenie przez 32 zakłada, że grupa ma dokładnie 32 wątki.
- **3:** druga oś siatki to para (token, ekspert), tutaj zwana slotem.
- **4:** zabezpieczenie. Siatka ma dokładnie `32·F` wątków w osi x, więc warunek nie zachodzi.
- **5–6:** `idx` to wybór routera, czyli części modelu wskazującej ekspertów. Z numeru slotu wynika numer tokenu.
- **7–9:** wskaźniki na wejście i na jeden wiersz obu macierzy. Rzutowanie na `size_t` chroni przed przepełnieniem 32 bitów.
- **11:** linia 0 bierze elementy 0–3, linia 1 elementy 4–7 i tak dalej. Razem 32 linie czytają ciągły pas 128 liczb.
- **12–14:** odczyt po 4 liczby i iloczyn skalarny. Typ `T` jest zamieniany na fp32, więc suma powstaje w fp32. `x` jest czytany raz dla dwóch macierzy.
- **16–17:** suma po liniach. Każda linia dostaje ten sam wynik.
- **18–20:** zapisuje tylko linia 0, więc nie ma wyścigu.

Uruchomienie z Pythona podaje `grid=(32*F, T*k, 1)` i `threadgroup=(128, 1, 1)`. Tutaj `T` to liczba tokenów. Grupa wątków zawiera więc 4 grupy SIMD.

Drugi kernel czyta `h`. MLX widzi wspólny bufor i sam wstawia barierę.

Kernel używa wag bez kompresji. Wersja [`metal_q4_gemv.py`](../../moelab/variants/mlx/metal_q4_gemv.py) ma ten sam szkielet, ale czyta wagi 4-bitowe. Kolejne wersje opisuje [rozdział 5.3](../thesis/rozdzial5_implementacja.md).

## Ćwiczenia

Kształt Qwen3-30B-A3B: `D = 2048`, `F = 768`, `K = 8`, jeden token.

1. Ile wątków, grup SIMD i grup wątków uruchamia ten kernel?
2. Które elementy `x` czyta linia 5? Ile obrotów pętli wykona? Co się zmieni dla `D = 2000`?
3. W wersji 4-bitowej jedna linia bierze naraz 32 wagi. Macierz `down` ma wiersze o długości 768. Jaka część linii nie ma pracy?
4. Ktoś usuwa linie 16–17. Co trafi do `h`?
5. Dwa niezależne kernele zapisują różne bufory. Pomiar wykonuje je „po sobie” i dzieli czas przez 2. Dlaczego w Metalu wynik może być zaniżony?

<details>
<summary>Odpowiedzi</summary>

1. Wątki: 32 · 768 · 8 = 196 608. Grupy SIMD: 196 608 / 32 = 6144, czyli 768 wierszy × 8 ekspertów. Grupy wątków: 196 608 / 128 = 1536.
2. Elementy 20–23, 148–151, 276–279 i tak dalej, co 128. Obrotów: 2048 / 128 = 16. Dla 2000: 15 pełnych pasów (1920) i 80 reszty. 80 / 4 = 20, więc linie 0–19 robią 16 obrotów, a linie 20–31 po 15. Kontrola: (20·16 + 12·15)·4 = 2000.
3. 768 / 32 = 24 porcje na 32 linie. Bez pracy jest 8 z 32 linii, czyli 25%. Wersja v4 rozdziela linie inaczej, żeby tego uniknąć.
4. Wynik policzony tylko z elementów linii 0, czyli z 1/32 wejścia. Program się nie wywróci, liczby będą po prostu złe. Dlatego każdy kernel ma test z referencją.
5. Bez wspólnego bufora MLX nie wstawia bariery i kernele mogą się nakładać. Zmierzony czas obejmuje wtedy pracę równoległą. Trzeba zbudować prawdziwą zależność: wynik pierwszego musi być wejściem drugiego.

</details>

Dalej: [2. Przepustowość kontra obliczenia](02_przepustowosc_kontra_obliczenia.md)
