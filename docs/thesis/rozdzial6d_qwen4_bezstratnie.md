# 6.13. Szybszy token bez zmiany wyniku: Qwen4-35B-A3B

*Szkic roboczy z 22.12.2026. Liczby: `runs/r26/` i `runs/r27/`. Do przepisania własnymi słowami.*

## Pytanie

Czy można przyspieszyć każdy token jednej rozmowy tak, żeby wynik był **identyczny co do bitu**? Taki zysk nie wymaga badania jakości: model liczy dokładnie to samo.

## Skąd bierze się miejsce na zysk

Warstwa Qwen4 z liniową atencją to w mlx-lm ok. 73 uruchomienia kerneli w ok. 46 etapach, które czekają na siebie (policzone z kodu, nie zmierzone). Większość z nich przetwarza kilka kilobajtów. Samo czytanie wag zajęłoby ok. 8,2 ms (szacunek), a token trwa ok. 16 ms.

Każdy etap kosztuje kilka mikrosekund, nawet gdy prawie nic nie liczy. Mniej etapów oznacza więc krótszy token, przy tej samej liczbie przeczytanych bajtów.

## Metoda

| część warstwy | było | jest |
|---|---|---|
| hyper-connections (dwa razy na warstwę) | ok. 10 zależnych etapów | 3 kernele |
| blok MoE ze wspólnym ekspertem | osobne mnożenia, aktywacje, sortowanie, sumy | mnożenie routera i 3 kernele |
| liniowa atencja | ok. 22 uruchomienia, 12 etapów | 2 kernele i `out_proj` |
| budowanie grafu | od nowa w każdym tokenie | warstwa śledzona raz (`mx.compile`) |
| wagi routera | zamiana bf16 na fp32 w każdej warstwie i tokenie | jedna zamiana na początku |

Łączenie kerneli zwykle zmienia bity, bo znikają zaokrąglenia pośrednie. Tutaj każde zaokrąglenie do bf16 i każda kolejność dodawania z MLX 0.33.0 zostały zachowane.

## Wyniki: pełny model

Qwen4-35B-A3B w całości (4 bity, 31,3 GB), prawdziwy tekst, M4 Pro 48 GB, macOS 26.6.2, MLX 0.33.0. Jedna rozmowa, 4 rundy po 128 tokenów, dwa uruchomienia, ms na token:

| wersja | kontekst 46 | zysk | kontekst 4033 | zysk |
|---|---|---|---|---|
| mlx-lm | 16,65 / 16,66 | 1,00× | 18,50 / 18,59 | 1,00× |
| kernele i śledzenie warstw | 11,97 / 11,93 | 1,39× / 1,40× | 13,36 / 13,35 | 1,39× / 1,39× |
| + router w fp32 raz | 11,62 / 11,64 | **1,43× / 1,43×** | 13,04 / 13,03 | **1,42× / 1,43×** |

To wzrost z 60 do 86 tokenów na sekundę. Zwykłe polecenie `mlx_lm generate`, bez kodu z tej pracy, daje 60,2 tokena na sekundę, więc punkt odniesienia nie jest zaniżony.

![Pełny model](fig/qwen4_full_model.png)

## Wyniki: zastępnik i kolejne kroki

Zastępnik modelu: 4 prawdziwe warstwy powtórzone 10 razy, losowe wejście i `lm_head`, jedna warstwa n-gram z małymi losowymi tablicami. M4 Pro, macOS 26.6.2, jedna rozmowa, ms na token.

| kontekst | uruchomienie | mlx-lm | kernele i śledzenie | + router w fp32 raz |
|---|---|---|---|---|
| 64 | 1 | 16,05 | 11,80 (1,36×) | 11,61 (**1,39×**) |
| 64 | 2 | 16,16 | 11,79 (1,37×) | 11,41 (**1,42×**) |
| 4096 | 1 | 17,76 | 13,19 (1,35×) | 12,94 (**1,37×**) |

![Kolejne kroki](fig/qwen4_exact_ladder.png)

Wykres pokazuje kolejne kroki bez warstwy n-gram; czarna kreska łączy dwa uruchomienia. Samo śledzenie warstw daje 1,06–1,09×. Większość zysku pochodzi z łączenia kerneli.

## Dowód braku straty

1. **Cała odpowiedź pełnego modelu:** surowe bity tokenów, wszystkich logarytmów prawdopodobieństw i pamięci podręcznej są równe. Sprawdzono 96 tokenów dla czterech promptów (angielski, polski, kod, dokument o 4033 tokenach) i 1000 tokenów dla promptu z kodem. Szybka ścieżka działała w 40 z 40 warstw.
2. **Każdy kernel osobno:** zero różnic na prawdziwych wagach dziesięciu warstw, także dla remisów w routerze.
3. **Test umie oblać:** 19 celowo zepsutych wersji (jedno zmienione zaokrąglenie albo kolejność) zostało wykrytych.

Pierwszy test bloku MoE był za słaby. Dodawanie ekspertów w odwrotnej kolejności przeszło niezauważone, bo końcowe zaokrąglenie do bf16 ukrywa różnicę. Dopiero porównanie sumy w fp32 ją pokazało: 48 648 z 81 920 wartości.

Jedna zepsuta wersja nadal nie jest wykrywana: kolejność 16 sum częściowych w normie RMS. Tę zgodność potwierdza tylko lektura kodu.

## Czy to się przenosi

Na zastępniku Qwen3-30B-A3B ta sama metoda dała **1,06×**, także co do bitu (kontekst 64: 1,066× i 1,065×; 2048: 1,064×). Zysk pochodzi prawie w całości z routera połączonego w jeden kernel. Śledzenie warstw nic tam nie dało (1,00×).

Wniosek: zysk zależy od liczby małych, zależnych od siebie operacji. Qwen4 ma ich dużo, Qwen3 mało.

## Co jest nasze, a co znane

- **Znane:** samo łączenie tych części. oMLX (Apache-2.0) ma mniej uruchomień na warstwę niż ta praca, mlx-serve łączy większość. Śledzenie całego kroku Qwen4 próbowano w oMLX (#3334, niescalone).
- **Możliwe, że nasze:** zgodność całego kroku z mlx-lm co do bitu, testy na zepsutych wersjach oraz rozkład zysku na M4 Pro. Nie znaleziono takiego wyniku, ale przegląd nie był systematyczny.

## Ograniczenia

1. Jeden układ (M4 Pro) i jeden model. Prompt korzysta ze zwykłej ścieżki, więc nie jest szybszy.
2. Zgodność bitów dotyczy tego układu, systemu i MLX 0.33.0. Po aktualizacji testy trzeba powtórzyć.
3. Zmierzono tylko wybór najlepszego tokenu (greedy). Losowanie działa na tych samych logitach, ale nie było mierzone.
4. Kernele działają dla wag 4-bitowych w grupach po 64. Inne formaty wracają do zwykłej ścieżki.
5. Nie porównano szybkości z oMLX ani mlx-serve.
