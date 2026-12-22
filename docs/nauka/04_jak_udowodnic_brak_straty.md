# 4. Jak udowodnić brak straty

Cel: odróżnić „działa szybciej i liczy to samo” od „działa szybciej i wygląda podobnie”.

## Liczby zmiennoprzecinkowe w minutę

Liczba zmiennoprzecinkowa ma stałą liczbę cyfr znaczących, a nie stałą dokładność bezwzględną.

| Format | Bity znaczące | Największy błąd względny jednego zaokrąglenia |
|---|---|---|
| fp32 | 24 | 2⁻²⁴ ≈ 6·10⁻⁸ |
| fp16 | 11 | 2⁻¹¹ ≈ 5·10⁻⁴ |
| bf16 (`bfloat`) | 8 | 2⁻⁸ ≈ 4·10⁻³ |

**bf16** ma zakres fp32, ale tylko 8 bitów znaczących. Wartości pośrednie w badanych modelach są zwykle w tym formacie.

Każde dodawanie kończy się zaokrągleniem. Dlatego `(a + b) + c` może dać inny wynik niż `a + (b + c)`.

Kernel zmienia bity, gdy:

- dzieli sumę na inną liczbę linii lub grup SIMD;
- zamienia mnożenie i dodawanie na jedną operację FMA, która zaokrągla raz zamiast dwa razy;
- sumuje w fp32 zamiast zaokrąglać po drodze do bf16;
- łączy dwa kernele w jeden i pomija zapis pośredni w bf16.

Dwa ostatnie przypadki zwykle **zmniejszają** błąd. Inny wynik nie oznacza więc gorszego wyniku.

## Dwa dowody i jedno przybliżenie

### Poziom 1: identyczne bity

Logity (oceny wszystkich słów) obu wersji są równe. To najmocniejszy i najprostszy test: `mx.array_equal(a, b)`.

Tak sprawdzono kompilację warstw Qwen4: 16 kroków po jednym tokenie, wynik identyczny (`docs/ACHIEVEMENTS.md`, 2026-12-22).

Ograniczenia:

- test dotyczy tylko sprawdzonych wejść, kształtów, układu i wersji MLX;
- potrzebny jest też argument z kodu: te same operacje w tej samej kolejności;
- `array_equal` uznaje +0 i −0 za równe, a NaN za różne.

### Poziom 2: błąd względem fp32 nie większy niż w oryginale

Gdy bity się różnią, porównanie z oryginałem nie wystarcza, bo oryginał też jest zaokrąglony. Potrzebny jest dokładniejszy sędzia: te same skwantyzowane wagi, ale rachunek w fp32.

`błąd(A) = ‖A − fp32‖ / ‖fp32‖`

Trzeba porównać `błąd(nowy)` z `błąd(oryginał)`. Wyniki warstw na prawdziwych wejściach (`docs/ACHIEVEMENTS.md`, 2026-11-07):

| Model | Nowy kernel | Oryginał | Nowy bliżej fp32 |
|---|---|---|---|
| Gemma-4 | 2,6·10⁻³ | 5,1·10⁻³ | 100% z 1920 wywołań |
| Qwen3.6 | 3,2·10⁻³ | 5,6·10⁻³ | 100% z 2560 wywołań |

To dowód dla warstwy. Osobno trzeba sprawdzić cały model.

Przykład niedokończonego dowodu: połączone kernele z #2053 i #2054 różnią się od oryginału o 2–3% na zastępniku Qwen4. Bez porównania z fp32 nie wolno ich tam nazwać bezstratnymi (ten sam plik, 2026-12-22). Runda 26 zastąpiła je kernelami zgodnymi co do bitu ([część 5](05_kernel_co_do_bitu.md)).

**Rachunek w fp32 odróżnia zaokrąglenie od błędu.** Krok z 2 tokenami w mlx-lm daje na Qwen4 logity inne o ok. 10% niż dwa kroki po jednym tokenie. Wygląda to na błąd w kodzie. Po zamianie wszystkich liczb na fp32 różnica na pierwszych 12 warstwach spadła z 3,5·10⁻² do 8·10⁻⁷ ([`r28_fp32.py`](../../scripts/r28_fp32.py)). Obie ścieżki liczą więc to samo, a różnicę robi zaokrąglanie do bf16.

### Poniżej: przybliżenie

Pomijanie neuronów czyta mniej wag. Średnia jakość na tekście prawie się nie zmienia, ale na jednym zestawie wybór najlepszego tokenu zgadza się w 94,4% przypadków. To świadomy kompromis, a nie brak straty. Opis: [rozdział 6.11](../thesis/rozdzial6b_jedna_rozmowa.md).

## Błędy pomiaru, które zdarzyły się w tym projekcie

Sześć innych opisuje [WYJASNIENIE.md, punkt 6](../WYJASNIENIE.md). Wszystkie poniższe pochodzą z `docs/ACHIEVEMENTS.md` i `docs/RESEARCH_BACKLOG.md`.

| Błąd | Fałszywy wniosek | Poprawka |
|---|---|---|
| Kernele połączone przez `mx.depends` nakładały się | `o_proj` trwa 23,8 µs | prawdziwa zależność danych: 32,0 µs |
| Eksperyment usunął dekodowanie wag tylko z jednej z trzech ścieżek | „dekodowanie kosztuje ok. 3%” | usunięcie ze wszystkich: 4–5% |
| Jedno uruchomienie procesu | „73% granicy przy 32 tokenach” | pięć uruchomień: 69–81% |
| Test na modelu bez dużych tablic wag | „limity bufora poleceń nie mają znaczenia” | prawdziwe warstwy: wyższy limit MB daje 1,01–1,03× sam, a 1,05–1,06× z tańszym `lm_head` |
| Prawdopodobne wyjaśnienie bez testu | „winny jest swap” | czyste powtórzenie: winna za krótka kolejka GPU |
| Oryginał wolniejszy w drugim uruchomieniu | „przyspieszenie 1,28×” | podany wynik ostrożny: 1,24× |
| Stara wersja biblioteki jako punkt odniesienia | 1,60× przy 32 rozmowach naraz | po zmianie MLX 0.32.4 na 0.33.0: 1,52× |

Wszystkie wyszły na jaw dopiero przy ponownym sprawdzeniu, innym eksperymentem albo kolejnym uruchomieniem.

## Lista kontrolna

1. Zapisać przed pomiarem, jaki wynik obali pomysł.
2. Sprawdzić poprawność przed czasem.
3. Uruchamiać wersje na przemian, w co najmniej dwóch procesach.
4. Porównać czas z dolną granicą ([część 2](02_przepustowosc_kontra_obliczenia.md)). Wynik ponad 100% granicy to błąd pomiaru albo pamięć podręczna.
5. Zepsuć kod celowo i sprawdzić, czy test to wykryje.
6. Napisać, czego nie zmierzono.

## Ćwiczenia

1. W bf16 między 256 a 512 dostępne są tylko liczby parzyste. Policz `(256 + 1) + 1` oraz `256 + (1 + 1)`. Remis zaokrągla się do parzystej mantysy, tutaj do 256.
2. Uruchom skrypt. Który kierunek sumowania w fp32 jest bliższy prawdy i dlaczego?

```python
import struct
f32 = lambda x: struct.unpack("f", struct.pack("f", x))[0]
def suma(liczby):
    s = 0.0
    for v in liczby: s = f32(s + f32(v))
    return s
a = [1 / i for i in range(1, 100001)]
print(suma(a), suma(a[::-1]), sum(a))
```

3. Skrót `lm_head` wybrał ten sam token w 4313 z 4315 przypadków. Załóż niezależne błędy. Jaka jest szansa, że odpowiedź o długości 600 tokenów będzie identyczna?
4. Pięć rund z `runs/r25/qwen4_6.json`, w ms. Oryginał: 16,335; 15,343; 15,338; 16,674; 16,934. Kompilacja: 16,277; 14,567; 14,772; 14,844; 15,512. Policz iloraz median i medianę ilorazów w rundach.
5. Logity LFM2.5 (`runs/r12/pr2044_audit.log`): nowy kontra oryginał 4,35·10⁻², nowy kontra fp32 4,70·10⁻², oryginał kontra fp32 6,19·10⁻². Czy nowy kernel spełnia poziom 2? Czego brakuje?

<details>
<summary>Odpowiedzi</summary>

1. 256 + 1 = 257, remis, wynik 256. Znowu + 1 daje 256. W drugiej kolejności 1 + 1 = 2 i 256 + 2 = 258. Te same liczby, różne wyniki.
2. Skrypt drukuje około 12,09085, 12,09015 i 12,09015. Od najmniejszych jest lepiej: małe składniki sumują się, zanim suma urośnie i zacznie gubić ich końcowe bity.
3. (1 − 2/4315)⁶⁰⁰ ≈ 0,76. Zgodność 99,95% na token oznacza, że mniej więcej co czwarta taka odpowiedź się rozejdzie. To nie jest poziom 1.
4. Mediany: 16,335 i 14,844, iloraz 1,10. Ilorazy w rundach: 1,004; 1,053; 1,038; 1,123; 1,092, mediana 1,05. Rozrzut między rundami jest podobny do samego zysku, więc jedno uruchomienie nie wystarcza. Projekt podaje drugą liczbę.
5. Tak, na tym prompcie: 4,70 < 6,19. Brakuje innych tekstów, bo to jeden prompt o 22 tokenach. Samo 4,35·10⁻² niczego nie rozstrzyga, bo nie mówi, która wersja jest bliżej prawdy.

</details>

Dalej: [5. Jak połączyć kernele i nie zmienić ani jednego bitu](05_kernel_co_do_bitu.md)
