# 6.13. Szybszy token bez zmiany wyniku: Qwen4-35B-A3B

*Szkic roboczy z 22.12.2026. Liczby: `runs/r26/`, `runs/r27/` i `runs/r29/`–`runs/r35/`. Do przepisania własnymi słowami.*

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

## Długi kontekst

Przy 4033 tokenach zwykła atencja Qwen4 wybiera do 512 bloków z pamięci podręcznej i dopiero na nich liczy. mlx-lm najpierw kopiuje wybrane klucze, potem je czyta. Nowy kernel czyta je od razu na miejscu. Wynik na zastępniku, dwa uruchomienia, ms na token:

| kontekst | mlx-lm | kernele z poprzedniej tabeli | + atencja i warstwa n-gram |
|---|---|---|---|
| 46 | 15,65 / 15,58 | 11,20 / 11,16 | 10,96 / 10,86 (**1,43× / 1,44×**) |
| 4033 | 18,14 / 17,50 | 12,74 / 12,57 | 11,59 / 11,60 (**1,55× / 1,51×**) |

Bity są równe dla pamięci od 5 do 12 000 tokenów.

Z nakładaniem i rzadszym zapisem stanu (opis niżej, przy Qwen3.6) zastępnik osiąga 10,43 / 10,44 ms przy 46 tokenach (**1,50×**) i 11,27 / 11,20 ms przy 4033 (**1,56× / 1,57×**). Ten sam pomiar powtórzono na całym modelu (31,3 GB, 4 rundy po 64 tokeny, dwa uruchomienia), ms na token:

| Kontekst | mlx-lm | kernele z rundy 26 | wszystkie kernele | zysk |
|---|---|---|---|---|
| 46 | 16,79 / 17,05 | 11,74 / 11,78 | 10,59 / 10,68 | **1,58× / 1,60×** |
| 4033 | 18,89 / 19,14 | 13,24 / 13,36 | 11,41 / 11,50 | **1,66× / 1,67×** |

Tokeny, logarytmy prawdopodobieństw i pamięć podręczna są w obu uruchomieniach identyczne z mlx-lm.

**Zastrzeżenie: punkt odniesienia.** Powyższe liczby dotyczą domyślnych ustawień MLX. MLX dzieli pracę na bufory poleceń, a ich wielkość można zmienić (`MLX_MAX_OPS_PER_BUFFER`, `MLX_MAX_MB_PER_BUFFER`). Większe bufory przyspieszają sam mlx-lm, a nowym kernelom prawie nic nie dają, bo te mają mało operacji. Kontekst 46, ms na token:

| ustawienie (operacje / MB) | mlx-lm | wszystkie kernele | zysk |
|---|---|---|---|
| Qwen4, 50 / 50 (domyślne) | 17,68 / 16,63 | 11,06 / 10,72 | 1,60× / 1,55× |
| Qwen4, 200 / 2048 | 14,97 / 15,19 | 10,55 / 10,88 | **1,42× / 1,40×** |
| Qwen3.6, 50 / 50 (domyślne) | 11,11 | 9,00 | 1,23× |
| Qwen3.6, 200 / 2048 | 10,66 / 10,63 | 9,02 / 9,04 | **1,18× / 1,18×** |

Qwen4 mierzono tu ze skróconymi tabelami n-gramów (20 GB), a Qwen3.6 w całości. Dla 4033 tokenów Qwen4 nie ma pomiaru z dostrojonymi buforami, bo zabrakło pamięci. Surowe dane: `runs/r40/`, `runs/r41/`.

Równość bitów można sprawdzić także bez ładowania całego modelu. Warstwa potrzebuje tylko wyjścia poprzedniej, więc w pamięci wystarczy jedna naraz: szczyt to 1,8 GB zamiast 33 GB. Dla kontekstu 46 i 4000 tokenów wyjścia, stany i logity 32 kolejnych tokenów są identyczne. Tabele n-gramów (12 GB) zostają na dysku, a numery wierszy liczone przez kernel sprawdzono osobno (`runs/r35/`).

## Dowód braku straty

1. **Cała odpowiedź pełnego modelu:** surowe bity tokenów, wszystkich logarytmów prawdopodobieństw i pamięci podręcznej są równe. Sprawdzono 96 tokenów dla czterech promptów (angielski, polski, kod, dokument o 4033 tokenach) i 1000 tokenów dla promptu z kodem. Szybka ścieżka działała w 40 z 40 warstw.
2. **Każdy kernel osobno:** zero różnic na prawdziwych wagach dziesięciu warstw, także dla remisów w routerze.
3. **Test umie oblać:** 19 celowo zepsutych wersji (jedno zmienione zaokrąglenie albo kolejność) zostało wykrytych.

Pierwszy test bloku MoE był za słaby. Dodawanie ekspertów w odwrotnej kolejności przeszło niezauważone, bo końcowe zaokrąglenie do bf16 ukrywa różnicę. Dopiero porównanie sumy w fp32 ją pokazało: 48 648 z 81 920 wartości.

Jedna zepsuta wersja nadal nie jest wykrywana: kolejność 16 sum częściowych w normie RMS. Tę zgodność potwierdza tylko lektura kodu.

## Czy to się przenosi

| model | zysk | zgodność bitów | pomiar |
|---|---|---|---|
| Qwen4-35B-A3B | **1,58–1,60×**; 1,40–1,42× wobec dostrojonego MLX | tak | pełny model; dostrojony ze skróconymi tabelami |
| Qwen3.6-35B-A3B | **1,23×**; 1,18× wobec dostrojonego MLX | tak | pełny model |
| Qwen3-30B-A3B | 1,06× | tak | zastępnik |

Dla Qwen3.6 zmierzono 10,95 i 10,97 ms w mlx-lm oraz 8,90 i 8,92 ms z nowymi kernelami (kontekst 46, dwa uruchomienia). Przy 4000 tokenów zysk to 1,22× w obu.

Samo przeniesienie kerneli dało 1,16–1,17×. Do 1,20× doprowadziło nakładanie: wspólny ekspert liczy się w czasie, gdy pracuje router. Router czyta mało bajtów, więc pamięć wtedy czekała. Działania są te same, zmienia się tylko kernel, który je wykonuje.

Ostatni krok to rzadszy zapis stanu. Liniowa atencja zmienia stan głowy według wzoru S ← g·S + k·δ. Zamiast zapisywać co token całe S (2,1 MB na warstwę), kernel oddaje k, δ i g (20 KB). Następne tokeny czytają stare S i powtarzają brakujące zmiany w rejestrach, w tej samej kolejności i z tymi samymi zaokrągleniami. Pełny zapis następuje co czwarty token. Stan porównano z mlx-lm po każdym tokenie i nie znaleziono różnic.

Sam pomysł odkładania zapisu jest znany: DeltaLog [69] trzyma stan jako gęstą bazę i dziennik małych zmian, także dla Qwen3.6. Różnica leży w dwóch miejscach. DeltaLog sumuje dziennik wzorem zamkniętym i podaje wyniki równe w granicach tolerancji, a tutaj zmiany są powtarzane po kolei i bity są równe. DeltaLog mierzy od 64 do 256 rozmów naraz na H200 (1,08–1,20× na token), a tutaj działa jedna rozmowa na GPU Apple.

Różnicę między modelami tłumaczy liczba bajtów. Token musi przeczytać wagi, których używa, oraz przeczytać i zapisać stan liniowej atencji. Tego czasu łączenie kerneli nie skróci. Rzadszy zapis stanu zmniejsza samą liczbę bajtów, o ok. 0,2 ms na token; tabela i wykres liczą granicę dla mlx-lm.

![Ściana bajtów](fig/byte_wall.png)

| model | bajty na token | samo czytanie | ponad to w mlx-lm | ponad to u nas |
|---|---|---|---|---|
| Qwen4 | 2,03 GB | 8,9 ms | 8,0 ms | 1,7 ms |
| Qwen3.6 | 1,80 GB | 7,9 ms | 3,1 ms | 1,0 ms |

Wniosek: zysk zależy od liczby małych, zależnych od siebie operacji. Górną granicę da się policzyć przed napisaniem kernela, z samych nagłówków plików modelu.

## Czy zgadywanie tokenów coś doda

Kernele liczące dwa tokeny naraz mogą dać te same bity co dwa osobne kroki. Sprawdzono to na prawdziwych wagach dla 1, 2, 3, 4 i 8 tokenów. Drugi token kosztuje jednak ok. 0,56 pierwszego, bo ma własnych 8 ekspertów i ich bajty trzeba przeczytać osobno.

Przy 70% trafień i głowicy zgadującej za ok. 2 ms daje to 0,91–0,98×, czyli stratę. To szacunek z sumy części. Koszt głowicy i odsetek trafień pochodzą z cudzych raportów.

## Co jest nasze, a co znane

- **Znane:** odkładanie zapisu stanu (DeltaLog [69]) i chowanie drobnej pracy za czytaniem wag (MonoMoE [27]).
- **Znane:** samo łączenie tych części. oMLX (Apache-2.0) ma mniej uruchomień na warstwę niż ta praca, mlx-serve łączy większość. Śledzenie całego kroku Qwen4 próbowano w oMLX (#3334, niescalone).
- **Możliwe, że nasze:** zgodność całego kroku z mlx-lm co do bitu, testy na zepsutych wersjach oraz rozkład zysku na M4 Pro. Nie znaleziono takiego wyniku, ale przegląd nie był systematyczny.

## Ograniczenia

1. Jeden układ (M4 Pro) i dwa pełne modele. Prompt korzysta ze zwykłej ścieżki, więc nie jest szybszy.
2. Zgodność bitów dotyczy tego układu, systemu i MLX 0.33.0. Po aktualizacji testy trzeba powtórzyć.
3. Zmierzono tylko wybór najlepszego tokenu (greedy). Losowanie działa na tych samych logitach, ale nie było mierzone.
4. Kernele działają dla wag 4-bitowych w grupach po 64. Inne formaty wracają do zwykłej ścieżki.
5. Nie porównano szybkości z oMLX ani mlx-serve.
