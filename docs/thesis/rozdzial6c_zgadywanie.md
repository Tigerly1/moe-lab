# 6.12. Jedna rozmowa: zgadywanie tokenów i tanie sprawdzanie

Materiał roboczy. Pomiary: `runs/r23/`, skrypty: `scripts/r23_*.py`. Qwen3-30B-A3B-4bit, MLX 0.33.0, M4 Pro.

## Problem

Kernele z sekcji o wsadach działają, gdy w jednym kroku jest kilka tokenów. Zwykła rozmowa liczy jeden token na krok, więc z nich nie korzysta.

## Pomysł

1. Program szuka ostatnich 2–4 tokenów we wcześniejszym tekście rozmowy.
2. Jeśli je znajdzie, bierze to, co stało po nich, jako zgadnięty ciąg dalszy.
3. Model sprawdza cały ciąg w jednym kroku i zostawia tylko poprawny początek.

O zysku decyduje cena sprawdzenia. W modelu MoE sąsiednie tokeny często wybierają tych samych ekspertów, a kernel czyta wagi takiego eksperta raz. Długość zgadywania wynika ze zmierzonego kosztu kroku i z dotychczasowej trafności.

## Koszt kroku

| tokeny w kroku | `gather_qmm` [ms] | kernele #2044 [ms] | zysk |
|---|---|---|---|
| 2 | 20,8 | 19,8 | 1,05× |
| 4 | 34,1 | 28,5 | 1,19× |
| 8 | 41,6 | 35,0 | 1,19× |
| 16 | 73,8 | 55,2 | 1,34× |
| 32 | 130,3 | 82,8 | 1,57× |

Zwykłe generowanie: 11,7 ms na token.

## Cała rozmowa (600 tokenów odpowiedzi, dwa uruchomienia)

| zadanie | zwykle [ms/token] | zgadywanie, `gather_qmm` | zgadywanie, #2044 | przyspieszenie |
|---|---|---|---|---|
| przepisanie pliku ze zmianą (`convert.py`) | 12,3 | 4,7 | 3,2 | 3,9× |
| przepisanie pliku ze zmianą (`test_generate.py`) | 12,9 | 5,9 | 3,9 | 3,3× |
| zwykły tekst (`README.md`) | 11,9 | 13,5 | 13,5 | 0,88× |

## Co jest nasze, a co znane

- **Znane:** zgadywanie z kontekstu (prompt lookup) i dekodowanie spekulatywne. Praca arXiv 2610.34440 pokazuje, że przy istniejących kernelach czytanie każdego eksperta raz opłaca się dopiero od 5–8 tokenów na krok albo wcale.
- **Nasze:** kernel Metal, który zyskuje już od 2 tokenów, dobór długości ze zmierzonego kosztu i pomiary na M4 Pro.

## Ograniczenia

1. Tekst odpowiedzi był narzucony (prawdziwe zmiany z repozytorium mlx-lm). Nie sprawdzono, jak często model sam kopiuje.
2. Pomiar na zastępniku: 4 prawdziwe warstwy powtórzone 12 razy, nie pełny model.
3. Na zwykłym tekście metoda traci ok. 12%, bo krok czekający na token nie pozwala przygotować następnego z wyprzedzeniem. Poprawka jest tylko zasymulowana (ok. 1,00×).
4. Agent, który wypisuje samą różnicę (diff), skopiuje dużo mniej.
5. Zaokrąglenia zależą od liczby tokenów w kroku, więc wynik może się różnić od zwykłego generowania mimo sprawdzania każdego tokenu.
