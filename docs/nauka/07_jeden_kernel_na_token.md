# 7. Jeden kernel zamiast dwudziestu: liniowa uwaga dla jednego tokenu

Cel: umieć wytłumaczyć każdą linię kernela `gated_delta_net_step` i obronić go przed recenzentem.

Wymaga [części 4](04_jak_udowodnic_brak_straty.md) i [części 5](05_kernel_co_do_bitu.md).

## Problem

W Qwen3.6 trzy warstwy na cztery mają liniową uwagę. Dla jednego tokenu mlx-lm uruchamia w takiej warstwie ok. 22 małe kernele, a wiele z nich czeka na poprzedni. Samego liczenia jest mało. Czas ucieka na czekaniu.

```mermaid
flowchart LR
  subgraph przed["Przed: długi łańcuch"]
    P1[4 projekcje] --> C[splot] --> S[silu] --> N[normy q, k] --> U[stan] --> O[norma] --> G[bramka] --> W1[out_proj]
  end
  subgraph po["Po: jeden kernel"]
    P2[4 projekcje] --> K[gated_delta_net_step] --> W2[out_proj]
  end
```

Projekcje zostają w MLX. Dlatego kernel nie wie, jak skompresowano wagi, i nie musi.

## Kto co liczy

Jedna grupa wątków obsługuje jedną głowę. Ma 512 wątków, czyli 16 podgrup po 32.

| etap | podział pracy |
|---|---|
| splot i silu | 384 wątki, po jednym na każdą wartość q, k i v (3 × 128) |
| stan 128 × 128 | 4 wątki na wiersz, każdy trzyma 32 liczby |
| norma wyjścia | każda podgrupa liczy tę samą sumę, 8 wątków zapisuje wynik |

## Kernel krok po kroku

**1. Splot.** Trzy poprzednie tokeny leżą w `conv_state`, czwarty to `qkv`. Każda wartość to suma czterech iloczynów w fp32 i **jedno** zaokrąglenie do bf16. Nowy stan to te same dane przesunięte o jeden.

**2. Kto zapisuje stan.** Kilka głów v może dzielić jedną głowę q i k. Gdyby zapisywały wszystkie, dwa wątki pisałyby w to samo miejsce. Dlatego q i k zapisuje tylko pierwsza: `hv % (HV / HK) == 0`.

**3. Bariera.** Dalej każdy wątek czyta wartości policzone przez inne. `threadgroup_barrier` każe poczekać, aż wszystkie będą gotowe.

**4. Trzy liczby na głowę.**

```text
beta  = sigmoid(b)                              ile nowej informacji wpisać
dt    = softplus(a + dt_bias)                   ile „czasu” minęło
decay = exp(-exp(A_log) * dt)                   ile starego stanu zostaje
```

**5. Aktualizacja stanu S.**

```text
S     = S * decay                               zapomnij trochę
delta = (v - S·k) * beta                        co stan przewidział źle
S     = S + delta * k                           popraw
wynik = S·q                                     odczytaj
```

Stan ma stały rozmiar. Dlatego ta warstwa nie zwalnia, gdy rozmowa rośnie.

**6. Norma i bramka.** Wynik jest normowany i mnożony przez silu(z).

## Dlaczego bity są równe

Dodawanie liczb zmiennoprzecinkowych zależy od kolejności: `(a + b) + c` bywa inne niż `a + (b + c)`. Kernel powtarza więc każde zaokrąglenie i każdą kolejność z MLX. `net_row_sum` wygląda dziwnie właśnie dlatego: odtwarza drzewo sumowania z `gated_delta.py`.

Dowód ma dwie połowy:

1. **Test:** wyjście i oba stany mają te same bity co stara ścieżka.
2. **Test testu:** psujemy kernel na 31 sposobów. Każda zepsuta wersja musi zostać złapana. Złapano 31 z 31 ([`r38_mutants.py`](../../scripts/r38_mutants.py)).

Bez drugiej połowy zielony test znaczy mało. Tak wyszło na jaw, że pierwsza wersja testów nie zauważała braku `cache.advance`.

## Ile to daje

| co | zysk | bity |
|---|---|---|
| prawdziwy Qwen3.5-2B, prompt 64 | 1,04× | równe |
| ten sam model, prompt 2048 | 1,01–1,02× | równe |
| kształt Qwen3.6 (atrapa), 46 i 4000 tokenów | 1,04–1,05× | równe |

M4 Pro, MLX 0.33.0. Pełnego Qwen3.6 z tym kernelem jeszcze nie mierzono.

## Zagadka: czemu zysk malał z długością rozmowy

Kernel robi zawsze tyle samo, a zysk spadał. Winny był ktoś inny.

- MLX zbiera kernele w paczki i wysyła do GPU po 50 operacjach.
- Póki paczka działa, trzyma dane, które czyta, w tym pamięć rozmowy (KV cache).
- Nowy token chce dopisać się do tej pamięci. Jeśli stara paczka ją trzyma, MLX **kopiuje całość**.
- Mniej operacji na token to dłużej trzymane paczki, więc więcej kopii.

Przewidywanie: paczki po 25 operacji powinny oddać zysk. Oddały: 1,020× → 1,038× przy 2048 tokenach.

Wniosek ogólny: **przyspieszenie jednego miejsca może odsłonić stratę w innym.**

## Sprawdź się

1. Czemu warunek `mask is None` musi tam być? Co by się stało bez niego?
2. Skąd liczba 384 w kroku pierwszym?
3. Co się zepsuje, jeśli usuniesz pierwszą barierę?
4. Czemu przy pomieszanych typach (bf16 i fp32) kernel oddaje pracę starej ścieżce?
5. Czemu `mx.fast.gated_delta_update` nie wystarczy?

<details><summary>Odpowiedzi</summary>

1. Kernel nie zna maski. Wpisałby do stanu tokeny, które są tylko wypełnieniem.
2. 128 wartości q, 128 k i 128 v jednej głowy.
3. Wątki czytałyby q, k i v, zanim inne wątki je zapiszą. Wynik byłby losowy.
4. MLX podnosi wtedy wynik do fp32, a kernel zaokrągla do jednego typu. Bity by się różniły.
5. Liczy tylko krok 5. Splot, normy i bramka zostają osobnymi kernelami.

</details>
