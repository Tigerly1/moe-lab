# 6. Ściana bajtów: kiedy szybszy kernel już nic nie da

Cel: umieć policzyć granicę zysku, zanim napiszesz kernel.

Wymaga [części 2](02_przepustowosc_kontra_obliczenia.md) i [części 5](05_kernel_co_do_bitu.md). Kod: [`r31_floor.py`](../../scripts/r31_floor.py), [`r31_qwen36.py`](../../scripts/r31_qwen36.py).

## Rachunek na serwetce

Żeby policzyć jeden token, GPU musi przeczytać każdą użytą wagę. Pamięć M4 Pro daje zmierzone 228 GB/s.

```text
czas minimalny = bajty na token / przepustowość
Qwen3.6:  1,80 GB / 228 GB/s = 7,9 ms
```

Szybciej się nie da, dopóki czytasz te same bajty. Reszta czasu to czekanie jednych kerneli na drugie.

![Ściana bajtów](../thesis/fig/byte_wall.png)

Szara część zostaje. Skracać można tylko niebieską. Dlatego ta sama metoda dała 1,58–1,60× na Qwen4 i 1,23× na Qwen3.6. To liczby dla domyślnych ustawień MLX. Wobec dostrojonego MLX zostaje 1,40–1,42× i 1,18×.

## Skąd biorą się te 1,80 GB

| część | MB na token | uwaga |
|---|---|---|
| liniowa atencja | 570 | wszystkie wagi |
| eksperci | 566 | tylko 8 z 256 na warstwę |
| `lm_head` | 286 | jedna macierz, 248 320 wierszy |
| zwykła atencja | 153 | 10 warstw |
| stan liniowej atencji | 126 | czytany **i** zapisywany |
| router, wspólny ekspert | 93 | |

Bez MoE eksperci zajęliby 32 razy więcej. To jest cały sens MoE na laptopie.

## Trzy sposoby na mniej bajtów

**1. Zgadnij następny token i sprawdź dwa naraz.** Gęste wagi czytasz raz dla obu tokenów. Eksperci są jednak osobni dla każdego tokenu. Wyszło, że drugi token kosztuje ok. 0,56 pierwszego. Przy 70% trafień to strata.

**2. Usuń z pliku to, co wynika z reszty.** MLX dla każdych 64 wag zapisuje skalę i przesunięcie. Kwantyzacja liczy je tak:

```text
przesunięcie = skrajna wartość grupy
skala        = przesunięcie / mała liczba całkowita     (zaokrąglone do bf16)
```

Skala wynika więc z przesunięcia i liczby od 1 do ok. 15. Zgadza się to w ponad miliardzie sprawdzonych grup z dwóch modeli. Wyjątkiem są grupy z przesunięciem 0. Zamiast 16 bitów wystarczą 4, czyli 4,2% mniej bajtów.

**3. Zapisuj stan rzadziej.** Zapis można odłożyć i odtworzyć brakujące kroki w rejestrach. Szacunek mówił 1,7%, pomiar dał 2,9%. Szczegóły niżej.

## Zimne i gorące wagi: test, który skłamał

Pomysł ze skalą zmierzony dwa razy, bity za każdym razem równe:

| macierz | ta sama macierz w kółko | co krok inna warstwa |
|---|---|---|
| `in_proj_qkv` | 35 → 38 µs (gorzej) | 50,2 → **48,6** µs |
| `out_proj` | 23 → 26 µs (gorzej) | 31,7 → **30,7** µs |

`lm_head` nie mieści się w pamięci podręcznej, więc zyskuje od razu: 1104 → 1068 µs.

Lewa kolumna to źle zrobiony test. Mała macierz czytana w kółko zostaje w pamięci podręcznej. Bajty są wtedy prawie za darmo, a widać tylko dodatkowe działania. W modelu każda warstwa ma **inne** wagi i trzeba je przynieść z pamięci. Prawa kolumna to naśladuje i odwraca wniosek.

Pierwsza wersja używała dzielenia i była wolniejsza wszędzie (`lm_head` 1566 µs). Tabela 15 odwrotności to naprawiła. Dzielenie jest na GPU drogie.

W całym modelu ten pomysł i tak przegrał: 9,47 → 9,77 ms. Zwolniły kernele ekspertów, a zysk reszty to tylko 1%. Został w notatkach jako wynik negatywny.

## Co zadziałało: praca w czasie czekania

Router Qwen3.6 czyta pół megabajta i wszyscy na niego czekają. Pamięć stoi wtedy prawie pusta. Wspólny ekspert nie zależy od routera, więc można go policzyć w tym samym czasie:

```text
było:    router | wybór 8 | 8 ekspertów + wspólny (góra) | 8 ekspertów + wspólny (dół)
jest:    router + wspólny (góra) | wybór 8 + wspólny (dół) | 8 ekspertów (góra) | 8 ekspertów (dół)
```

Kroków jest tyle samo i działania są te same. Blok skrócił się z 98 do 93 µs, a cały zysk urósł z 1,17× do 1,20×.

## Co zadziałało: zapisz różnicę, nie całość

Stan liniowej atencji to 32 macierze 128 × 128 na warstwę. Token zmienia każdą prosto:

```text
S = g * S + k * delta        k: 128 liczb,  delta: 128 liczb,  g: jedna liczba
```

Cała nowa macierz to 16 384 liczby, ale opisuje ją 257 liczb. Kernel oddaje więc te 257, a macierz zapisuje co czwarty token. Pozostałe tokeny czytają stare S i powtarzają brakujące zmiany.

Dlaczego bity się zgadzają? Bo powtarzamy **te same** działania w tej samej kolejności, z tym samym `fma`. Wersja z dwoma zaokrągleniami zamiast jednego została złapana: 13 mln różnych wartości stanu.

Ten pomysł ktoś już opublikował: [DeltaLog](https://arxiv.org/abs/2608.15533), sierpień 2026. Oni liczą wiele rozmów naraz i godzą się na małe różnice. My liczymy jedną rozmowę i bity są równe.

Cena: między zapisami pamięć podręczna jest nieaktualna. Kto chce ją przeczytać, musi najpierw wywołać `flush()`.

## Słaby test znowu dał o sobie znać

Bramka wspólnego eksperta to jedna liczba na cały blok. Test na 48 blokach nie zauważył celowo zepsutej wersji. Na 3000 wejść zauważył od razu.

Zasada: policz, **ile liczb** naprawdę sprawdza test, a nie ile razy go uruchamiasz.

## Sprawdź się

1. Model czyta 1,2 GB na token, a token trwa 6 ms. Ile najwyżej można zyskać na M4 Pro?
2. Dlaczego drugi token w tym samym kroku czyta `lm_head` za darmo, a ekspertów nie?
3. Czemu w pierwszym teście mniej bajtów spowolniło `out_proj`?

<details><summary>Odpowiedzi</summary>

1. 1,2 / 228 = 5,3 ms, więc najwyżej 6 / 5,3 = 1,14×.
2. Oba tokeny mnożą się przez tę samą macierz `lm_head`. Ekspertów router wybiera dla każdego tokenu osobno.
3. Macierz leżała w pamięci podręcznej, więc oszczędność bajtów nic nie dała. Został sam koszt dekodowania skali.

</details>

## Jak sprawdzić model 33 GB w 2 GB pamięci

Warstwa 5 nie potrzebuje warstwy 6. Potrzebuje tylko tego, co wyszło z warstwy 4. Można więc iść w poprzek:

```text
zwykle:   token 1 przez 40 warstw, token 2 przez 40 warstw ...   (cały model w pamięci)
tutaj:    warstwa 0 dla wszystkich tokenów, warstwa 1 dla wszystkich ...   (jedna warstwa w pamięci)
```

Wynik jest ten sam, bo token nigdy nie patrzy na przyszłe tokeny. Warunek: tekst musi być znany z góry. Tak sprawdzamy bity, ale **nie** szybkość, bo model nigdy nie działa w całości.
