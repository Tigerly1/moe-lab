# 6.11. Jedna rozmowa: mniej bajtów zamiast szybszego kernela

> Materiał roboczy, stan na 2026-12-22, przygotowany z pomocą AI. Liczby: `runs/r21/`, `runs/r22/`. Skrypty: `scripts/r21_*.py`, `scripts/r22_*.py`. Do przepisania własnymi słowami; przed oddaniem sprawdzić zasady uczelni dotyczące AI.

## Problem

W §6.2 kernel dla jednego tokenu osiągnął 98,5% dolnego ograniczenia wynikającego z przepustowości pamięci. Szybszy kernel nic już nie da: trzeba przeczytać mniej bajtów.

Próby bezstratne nie wystarczyły:

| Pomysł | Wynik |
|---|---|
| kompresja entropijna wag 4-bitowych | co najwyżej 3,6% zysku (ograniczenie z rachunku) |
| czytanie wag na zapas do pamięci podręcznej | mnożenie `o_proj` z rozgrzanych wag: 25,9 µs zamiast 32,0 µs, czyli najwyżej ok. 2–5% na token |

Druga próba pokazuje, że czas liczenia i czas czytania są na tym układzie prawie równe. Pozostaje przybliżenie.

## Pomysł: pomijanie neuronów wewnątrz eksperta

Ekspert oblicza

$$h_j = \mathrm{SiLU}(g_j)\,u_j,\qquad g = W_{gate}x,\quad u = W_{up}x,\qquad y = \sum_e s_e \sum_j h_{ej}\,W_{down}[:,j]$$

gdzie $s_e$ to waga eksperta z routera. Po przeczytaniu wiersza bramki znamy $g_j$. Jeżeli $s_e|\mathrm{SiLU}(g_j)|$ jest małe, neuron wnosi niewiele.

Stosujemy dwa stałe progi na warstwę, wyznaczone raz na tekstach kalibracyjnych:

1. **Próg na bramce.** Poniżej progu nie czytamy wiersza $W_{up}$.
2. **Próg na wartości $h$.** Po policzeniu $u_j$ znamy rzeczywisty wkład neuronu. Poniżej progu nie czytamy kolumny $W_{down}$. Ten test nic nie kosztuje, bo $h_j$ i tak jest już policzone.

Router i wybór ośmiu ekspertów pozostają bez zmian.

## Kernel

- **Bramka i `up` w jednym uruchomieniu.** Grupa SIMD liczy wiersz bramki, porównuje wynik z progiem i tylko w razie potrzeby czyta wiersz `up`.
- **Odwrócony układ `down`.** W standardowym układzie wiersz odpowiada wyjściu, więc wagi jednego neuronu leżą po 4 bity w 2048 miejscach. Pominięcie neuronu niczego wtedy nie oszczędza. Zapisujemy te same kody 4-bitowe według neuronów, bez ponownej kwantyzacji, czyli bez straty.
- **Sumowanie.** Grupa wątków liczy 256 wyjść jednego eksperta. Dwanaście grup SIMD dzieli między siebie neurony, a wyniki ekspertów łączy atomowe dodawanie.

**Poprawność.** Przy progu zero wynik jest zgodny z kernelem mlx-lm #2053 (największy błąd względny 9·10⁻⁸). Przy progach dodatnich błąd względem wzoru policzonego standardowymi operacjami MLX wynosi 0,3–0,4% dla ustawienia 60/40, tyle samo co bez pomijania.

## Jakość

Progi wyznaczono na 3 tekstach, a sprawdzono na 6 innych (dwa zestawy po 1533 tokeny), z wszystkimi 48 warstwami. Zapis 60/40 oznacza: 60% neuronów czytanych z `up`, 40% z `down`.

| Ustawienie | Mniej bajtów na warstwę | Ten sam najlepszy token (zestaw 1 / 2) | KL (1 / 2) | Zmiana NLL (1 / 2) |
|---|---|---|---|---|
| jeden próg, 50/50 | 21% | 91,9% / 88,8% | 0,039 / 0,051 | +0,005 / 0,000 |
| **dwa progi, 60/40** | 21% | **94,4% / 90,8%** | **0,023 / 0,035** | +0,003 / −0,011 |
| dwa progi, 50/30 | 25% | 91,9% / 88,4% | 0,043 / 0,058 | +0,006 / +0,002 |

![Koszt jakości](fig/neuron_skip_quality.png)

Wiersz 50/50 w zestawie 2 kalibrowano na 256 tokenach z każdego tekstu, pozostałe wiersze na 512.

Skala odniesienia: szum o wielkości połowy kroku bf16 na wejściu ekspertów zmienia 2,5% najlepszych tokenów (KL 0,0045, teksty kalibracyjne).

Drugi próg zmniejsza błąd KL o 32–43% przy tej samej liczbie bajtów.

## Szybkość

Zastępnik pełnego modelu: 4 pierwsze warstwy Qwen3-30B-A3B powtórzone 12 razy (2,5 GB). Czas na token jest taki sam jak w pełnym modelu. Mediany z 6 i 5 rund, dwa uruchomienia, zasilanie sieciowe, MLX 0.33.0.

| Wariant | ms na token (1 / 2) | Przyspieszenie | Wynik |
|---|---|---|---|
| mlx-lm main | 10,52 / 10,51 | 1,00× | dokładny |
| #2053 | 10,06 / 10,06 | 1,05× | dokładny |
| #2053 + router z #2054 + wyższy limit bufora poleceń | 9,49 / 9,52 | 1,11× | dokładny |
| pomijanie neuronów 60/40 | 9,36 / 9,37 | 1,12× | przybliżony |
| + router | 8,76 / 8,78 | 1,20× | przybliżony |
| + wyższy limit bufora | 8,66 / 8,69 | 1,21× | przybliżony |
| + skrót `lm_head` | 8,32 / 8,33 | **1,26×** | przybliżony |

![Czas na token](fig/single_chat_stack.png)

## Pełny model

Qwen3-30B-A3B-4bit w całości, dwa uruchomienia, ms na token odpowiedzi (`runs/r24/`):

| wersja | kontekst 29 | zysk | kontekst 4022 | zysk |
|---|---|---|---|---|
| bez zmian | 10,47 / 10,83 | 1,00× | 13,38 / 13,40 | 1,00× |
| dokładne kernele, router i limit bufora | 9,51 / 9,60 | 1,10× / 1,13× | 12,34 / 12,38 | 1,08× / 1,08× |
| to samo + skrót `lm_head` | 9,15 / 9,27 | 1,14× / 1,17× | 11,94 / 11,98 | 1,12× / 1,12× |
| dokładne + pomijanie neuronów | 8,80 / 9,01 | 1,19× / 1,20× | 11,56 / 11,59 | 1,16× / 1,16× |
| wszystko | 8,44 / 8,49 | 1,24× / 1,28× | 11,17 / 11,22 | 1,20× / 1,19× |

W drugim uruchomieniu wersja bez zmian była wolniejsza przy krótkim kontekście, dlatego ostrożny wynik to 1,24×. Na 12 krótkich pytań każda sprawdzona wersja odpowiedziała poprawnie 12 razy.

## Co nie zadziałało

- **Normy wag w mierze ważności:** brak poprawy.
- **Pomijanie słabych wejść `gate` i `up`:** KL ok. 0,06 za połowę oszczędności.
- **Pomijanie wejść `o_proj`:** najwyżej 2 µs na wywołanie i gorsza jakość.
- **Dodawanie średniej utraconej wartości eksperta:** KL spada (0,039 → 0,035), ale NLL rośnie (1,849 → 1,857).

## Co jest nasze, a co znane

- **Znane:** pomijanie neuronów według bramki w modelach gęstych (CATS, arXiv 2404.08763), rzadkość wejść (TEAL, arXiv 2408.14690), rzadkość wewnątrz ekspertów MoE (arXiv 2605.08575: vLLM, karty AMD i NVIDIA, do 1,2× dla całego modelu). Kernele #2053 i #2054 są autorstwa opiekunów mlx-lm. Limit bufora opisuje mlx#4521.
- **Nasze:** kernele Metal dla wag 4-bitowych i jednego tokenu, bezstratne odwrócenie układu `down`, drugi próg w tym układzie oraz pomiary na M4 Pro. Nie sprawdzono systematycznie, czy drugi próg był już opisany.

## Ograniczenia

1. Pełny model zmierzono w dwóch uruchomieniach (niżej), ale na jednym układzie i jednym modelu.
2. Tekst generowany przez zastępnik nie ma sensu, dlatego szybkość i jakość pochodzą z osobnych pomiarów.
3. Zadania sprawdzono tylko na 12 łatwych pytaniach. Potrzebny jest trudniejszy zestaw (kod, matematyka).
4. Prompt korzysta ze starego układu `down`, więc prototyp trzyma dwie kopie: szacunkowo +5,4 GB na pełnym modelu.
5. Jeden model i jeden układ.
