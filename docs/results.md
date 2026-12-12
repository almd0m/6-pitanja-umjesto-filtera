# Faza 5 — rezultati simulacije i evaluacije

Generisano komandom `python -m src.simulate`. Sve je determinističko: isti seed-ovi daju identične brojeve.

Katalog: **35** telefona, 4 osobine (`price_eur`, `battery_mah`, `screen_in`, `weight_g`), normalizovane min-max na [0, 1].

Izabrani parametri: **λ = 0.1**, **X = 20%** (prag τ = 0.4145, 476 dopuštenih od 595 parova). Vidi T7.

> **Napomena o q = 1.** Pri prvom pitanju je w = 0, pa je p = 0.5 za svaki par. Tada se oba aktivna kriterijuma svode na max ‖Δx‖: `min |σ(w·Δx) − 0.5|` kroz razrješenje izjednačenja, a `max p(1−p)·‖Δx‖²` jer je p(1−p) = 0.25 konstantno. Zato obje aktivne strategije na q = 1 biraju **isti par** i imaju identične metrike. To je posljedica definicija, a ne greška u kodu.

## T1 — Glavni rezultat: P1, q = 6

Populacija: dosljedni, uniformno na sferi (glavna), n = 2000 korisnika, ‖w*‖ = 8.0.

| strategija | Top-1 | Top-3 | kosinus(w, w*) | pogodak najvažnije osobine |
|---|---|---|---|---|
| nasumična | 40.8% [38.8%, 43.0%] | 66.5% [64.4%, 68.5%] | 0.700 [0.690, 0.711] | 45.8% [43.5%, 47.9%] |
| aktivna |p−0.5| | 45.6% [43.4%, 47.8%] | 70.1% [68.1%, 72.1%] | 0.734 [0.724, 0.743] | 52.1% [50.0%, 54.4%] |
| aktivna trag | 48.2% [46.1%, 50.4%] | 73.4% [71.5%, 75.3%] | 0.722 [0.713, 0.732] | 48.5% [46.3%, 50.7%] |
| *slučajno pogađanje* | 2.9% | 8.6% | 0.000 | 25.0% |
| *fiksna Top 3 (tri najčešća pobjednika)* | — | 39.1% | — | — |

Kontrola bootstrap-a Vilsonovim intervalom (Top-3, q = 6): nasumična 66.5% [64.4%, 68.5%]; aktivna |p−0.5| 70.1% [68.1%, 72.1%]; aktivna trag 73.4% [71.4%, 75.3%].

### Uparena razlika: aktivna |p−0.5| − nasumična

| metrika | razlika (95 % CI, bootstrap nad korisnicima) | značajno |
|---|---|---|
| Top-1 | +4.8 pp [+2.1, +7.5] | da |
| Top-3 | +3.6 pp [+1.1, +6.0] | da |
| kosinus | 0.033 [0.020, 0.046] | da |
| najvažnija osobina | +6.3 pp [+3.4, +9.2] | da |

**Glavni test projekta** (Top-3, q = 6, aktivna |p−0.5| vs nasumična): razlika +3.6 pp [+1.1, +6.0], značajno: da.

## T2 — Sekundarna strategija: trag Hesijanovog člana

Kriterijum `max p(1−p)·‖Δx‖²` je trag doprinosa jednog odgovora Hesijanu gubitka iz faze 2. **Nije** optimalni dizajn i ne predstavlja se tako.

| poređenje | Top-1 | Top-3 | kosinus | najvažnija osobina |
|---|---|---|---|---|
| trag − nasumična | +7.4 pp [+4.8, +10.1] ✓ | +6.9 pp [+4.5, +9.2] ✓ | 0.022 [0.009, 0.034] ✓ | +2.8 pp [-0.1, +5.6] |
| trag − aktivna |p−0.5| | +2.6 pp [+0.2, +5.1] ✓ | +3.3 pp [+1.1, +5.4] ✓ | -0.012 [-0.023, 0.000] | -3.6 pp [-6.5, -0.8] ✓ |

✓ = interval ne sadrži 0.

## T3 — Metrike u zavisnosti od broja pitanja (P1, q = 1…12)

| q | Top-3 nasumična | Top-3 aktivna |p−0.5| | Top-3 aktivna trag | kosinus nasumična | kosinus aktivna |p−0.5| | kosinus aktivna trag |
|---|---|---|---|---|---|---|
| 1 | 37.2% | 41.6% | 41.6% | 0.363 | 0.416 | 0.416 |
| 2 | 46.7% | 52.8% | 50.0% | 0.491 | 0.546 | 0.582 |
| 3 | 54.1% | 63.7% | 67.6% | 0.572 | 0.614 | 0.639 |
| 4 | 58.5% | 62.1% | 69.5% | 0.628 | 0.673 | 0.678 |
| 5 | 64.1% | 67.2% | 73.1% | 0.672 | 0.708 | 0.696 |
| 6 | 66.5% | 70.1% | 73.4% | 0.700 | 0.734 | 0.722 |
| 7 | 68.5% | 73.1% | 76.2% | 0.724 | 0.768 | 0.744 |
| 8 | 71.4% | 76.2% | 78.2% | 0.748 | 0.797 | 0.764 |
| 9 | 73.4% | 78.1% | 80.1% | 0.768 | 0.819 | 0.785 |
| 10 | 75.3% | 80.2% | 81.9% | 0.787 | 0.836 | 0.802 |
| 11 | 76.6% | 82.2% | 83.4% | 0.801 | 0.847 | 0.815 |
| 12 | 78.1% | 83.4% | 85.1% | 0.815 | 0.862 | 0.830 |

Intervali pouzdanosti su na graficima `top3_vs_questions.png` i `cosine_vs_questions.png` (bootstrap, B = 2000).

## T4 — Dijagnostika kvaliteta izabranih pitanja (P1, prvih 6)

Kriterijum `min |w·Δx|` strukturno nagrađuje parove sa malim ‖Δx‖, jer je |z| ≤ ‖w‖·‖Δx‖ malo za **svako** w. Prag τ taj problem samo pomjera. Zato se mjeri prosječna ‖Δx‖ izabranih parova i udio u donjoj četvrtini raspodjele dopuštenih parova.

| strategija | prosječna ‖Δx‖ izabranih parova | udio u donjoj četvrtini |
|---|---|---|
| nasumična | 0.820 [0.815, 0.824] | 25.0% [24.2%, 25.8%] |
| aktivna |p−0.5| | 0.824 [0.822, 0.827] | 32.1% [31.6%, 32.6%] |
| aktivna trag | 1.346 [1.343, 1.349] | 0.0% [0.0%, 0.0%] |
| *svi dopušteni parovi* | 0.820 | 25.0% |

Prva kvartila ‖Δx‖ dopuštenih parova: q₁ = 0.6036; prag τ = 0.4145.

Uparena razlika prosječne ‖Δx‖ (aktivna − nasumična): 0.005 [-0.000, 0.010]. Razlika nije značajna.

Udio u donjoj četvrtini za aktivnu |p−0.5|: 32.1% [31.6%, 32.6%], prema 25 % koliko po definiciji ima nasumična (bira uniformno među dopuštenim parovima, pa je izmjerenih 25.0 % i kontrola ispravnosti mjerenja). Interval **ne sadrži 25 %** → strukturna pristrasnost kriterijuma ka parovima sa malim ‖Δx‖ **postoji i mjerljiva je**, iako nije dovoljno jaka da snizi prosječnu ‖Δx‖. Prosjek je maskira: prvo pitanje je po definiciji par sa najvećom ‖Δx‖, a i kasnije se biraju neki parovi sa velikom normom, pa se pomjeranje u donjem dijelu raspodjele u prosjeku poništi. **Udio u donjoj četvrtini je zato bolja dijagnostika od prosjeka**, i upravo zbog toga su u CLAUDE.md zahtijevane obje mjere.

Sekundarna strategija (trag) ima prosječnu ‖Δx‖ 1.346 i 0.0% u donjoj četvrtini — parove sa malim ‖Δx‖ **ne bira uopšte**, jer joj je ‖Δx‖² eksplicitno u kriterijumu. To je najdirektnije objašnjenje zašto u T1 i T2 nadmašuje glavnu strategiju na Top-1 i Top-3.

## T5 — Kalibracija teksta „podjednako“ (P1, q = 6)

Faza 4 je govorila „podjednako“ kad druga osobina po važnosti ima najmanje 80% udjela prve. Pitanje: da li to govori baš onim korisnicima kojima su dvije osobine stvarno blizu?

| strategija | kaže „podjednako“ kad JESU blizu | kaže „podjednako“ kad NISU blizu | ukupno |
|---|---|---|---|
| nasumična | 37.1% | 32.6% | 34.0% |
| aktivna |p−0.5| | 29.5% | 24.1% | 25.8% |
| aktivna trag | 27.9% | 25.9% | 26.5% |

Stvarno blizu je 30.1% korisnika (603 od 2000).

Ovaj rezultat je razlog zašto je formulacija „podjednako/presudno“ uklonjena iz aplikacije (faza 6).

## T6 — Odbijeni telefon u Top 3 (P1, q = 6)

Korisnik je u nekom pitanju eksplicitno izabrao drugi telefon. Koliko često se odbijeni telefon ipak nađe u preporuci? Dio toga je legitiman (odbijen zbog šuma, a stvarno je dobar), pa se mjeri i to.

| strategija | bilo koji odbijeni u Top 3 | odbijeni u Top 3, a stvarno u pravom Top 3 |
|---|---|---|
| nasumična | 3.5% [2.7%, 4.3%] | 1.1% [0.7%, 1.6%] |
| aktivna |p−0.5| | 3.4% [2.6%, 4.2%] | 1.4% [0.9%, 1.8%] |
| aktivna trag | 1.8% [1.2%, 2.4%] | 0.9% [0.4%, 1.3%] |

## T7 — Podešavanje λ i X, i uloge seed-ova

| seed | uloga | n korisnika |
|---|---|---|
| 1234 | izbor najbolje kombinacije λ × X (maksimum nad mrežom) | 500 |
| 777 | poređenje „najbolja vs početna“ i interval uparene razlike — nezavisno od izbora | 500 |
| 42 | finalna evaluacija; brojevi iz T1–T6 i T8–T10 | 2000 |

Zašto tri seed-a: kombinacija izabrana kao maksimum nad 20 kandidata ima na tom istom seed-u pristrasno visok rezultat (pristrasnost pobjednika). Interval uparene razlike računat tamo bio bi previše optimističan, pa bi pravilo prečesto prelazilo na novu kombinaciju.

### Mreža (seed 1234, n = 500, kriterijum: Top-3 na q = 6, prosjek preko tri strategije)

| λ | X | nasumična | aktivna |p−0.5| | aktivna trag | prosjek |
|---|---|---|---|---|---|
| 0.1 | 0% | 63.2% | 67.2% | 76.2% | **68.9%** |
| 0.1 | 5% | 65.6% | 69.6% | 76.2% | **70.5%** |
| 0.1 | 10% | 68.2% | 69.8% | 76.2% | **71.4%** |
| 0.1 | 20% | 74.2% | 68.4% | 76.2% | **72.9%** ← |
| 0.3 | 0% | 62.8% | 65.8% | 68.8% | **65.8%** |
| 0.3 | 5% | 67.0% | 68.0% | 68.8% | **67.9%** |
| 0.3 | 10% | 65.4% | 68.0% | 68.8% | **67.4%** |
| 0.3 | 20% | 73.6% | 72.6% | 68.8% | **71.7%** |
| 1.0 | 0% | 60.8% | 64.6% | 67.4% | **64.3%** |
| 1.0 | 5% | 65.6% | 64.2% | 67.4% | **65.7%** |
| 1.0 (početna) | 10% | 64.2% | 65.6% | 67.4% | **65.7%** |
| 1.0 | 20% | 69.8% | 70.6% | 67.4% | **69.3%** |
| 3.0 | 0% | 59.2% | 61.6% | 51.4% | **57.4%** |
| 3.0 | 5% | 64.6% | 64.0% | 51.4% | **60.0%** |
| 3.0 | 10% | 62.6% | 64.6% | 51.4% | **59.5%** |
| 3.0 | 20% | 68.2% | 66.8% | 51.4% | **62.1%** |
| 10.0 | 0% | 58.4% | 60.6% | 43.0% | **54.0%** |
| 10.0 | 5% | 64.0% | 64.0% | 43.0% | **57.0%** |
| 10.0 | 10% | 62.0% | 65.8% | 43.0% | **56.9%** |
| 10.0 | 20% | 67.4% | 68.2% | 43.0% | **59.5%** |

Najbolja na mreži: λ = 0.1, X = 20% (prosjek 72.9%). Početna: λ = 1.0, X = 10%.

### Validacija (seed 777, n = 500)

- najbolja: 68.7%
- početna: 63.3%
- uparena razlika (najbolja − početna): +5.5 pp [+2.9, +8.1]

**Pravilo odluke:** ako interval sadrži 0, ostaje početna, jednostavnija vrijednost. Interval ne sadrži 0 → prelazi se na λ = 0.1, X = 20%.

**Zašto mreža nije proširena.** Pravilo izbora je zapisano prije rezultata i primijenjeno je; proširivanje posle gledanja rezultata bilo bi naknadno štelovanje. Uz to, ivicu po X uglavnom pokreće nasumična strategija: za λ = 0.1 njen Top-3 raste sa 63.2% na 74.2% kako X ide od 0% do 20%, dok trag uopšte ne zavisi od X. Veći X bi pustio prag da radi posao kriterijuma izbora, pa bi poređenje strategija mjerilo prag, a ne metodu. Glavna strategija sama ima optimum unutar mreže po λ: λ = 0.3, X = 20% daje 72.6%.

## T8 — Bučni korisnici (‖w*‖ = 3.0)

Populacija: bučni, uniformno na sferi, n = 2000.

| strategija | Top-1 | Top-3 | kosinus | najvažnija osobina | pros. ‖Δx‖ |
|---|---|---|---|---|---|
| nasumična | 28.3% [26.4%, 30.3%] | 49.6% [47.3%, 51.7%] | 0.493 [0.476, 0.510] | 34.4% [32.4%, 36.5%] | 0.820 |
| aktivna |p−0.5| | 28.9% [26.9%, 30.9%] | 51.5% [49.2%, 53.6%] | 0.512 [0.496, 0.527] | 36.9% [34.8%, 39.1%] | 0.824 |
| aktivna trag | 36.5% [34.4%, 38.6%] | 61.1% [58.9%, 63.1%] | 0.586 [0.572, 0.600] | 38.8% [36.6%, 40.8%] | 1.348 |

Uparena razlika Top-3 (aktivna − nasumična): +1.9 pp [-0.7, +4.5], značajno: **ne**.

## T9 — Cijena pretežno negativna

Populacija: dosljedni, cijena pretežno negativna, n = 2000.

| strategija | Top-1 | Top-3 | kosinus | najvažnija osobina | pros. ‖Δx‖ |
|---|---|---|---|---|---|
| nasumična | 41.0% [38.8%, 43.1%] | 65.3% [63.2%, 67.4%] | 0.698 [0.688, 0.708] | 46.1% [43.9%, 48.4%] | 0.820 |
| aktivna |p−0.5| | 48.3% [46.2%, 50.5%] | 70.0% [68.0%, 72.0%] | 0.733 [0.723, 0.742] | 53.6% [51.4%, 55.9%] | 0.824 |
| aktivna trag | 50.5% [48.4%, 52.7%] | 74.0% [72.1%, 75.9%] | 0.716 [0.706, 0.726] | 48.6% [46.4%, 50.8%] | 1.347 |

Uparena razlika Top-3 (aktivna − nasumična): +4.7 pp [+2.2, +7.1], značajno: da.

Napomena: kod ove populacije tri najčešća pobjednika pokrivaju znatno veći dio korisnika nego kod uniformne raspodjele, jer je smjer w* ograničen na polusferu. Zato se P3 ne poredi sa P1 direktno, nego samo strategije unutar P3.

## T10 — Otpornost: korisnik sa budžetskom granicom

Populacija: budžetska granica (otpornost, model pogrešan), n = 2000.

Korisnost: u_i = w*·x_i − 10·1[cijena_i > B], B ∈ {300 €, 500 €, 700 €, 1000 €} uniformno. Ovdje je **pretpostavka modela pogrešna** — korisnost nije linearna po x. Pad metrika je očekivan i to je poenta ovog scenarija.

| strategija | Top-1 | Top-3 | kosinus | najvažnija osobina | pros. ‖Δx‖ |
|---|---|---|---|---|---|
| nasumična | 25.6% [23.6%, 27.5%] | 46.8% [44.6%, 48.9%] | 0.371 [0.351, 0.391] | 30.6% [28.6%, 32.6%] | 0.820 |
| aktivna |p−0.5| | 31.9% [29.9%, 34.0%] | 53.1% [50.9%, 55.2%] | 0.443 [0.424, 0.461] | 36.3% [34.2%, 38.4%] | 0.827 |
| aktivna trag | 27.0% [25.1%, 28.9%] | 48.8% [46.6%, 50.9%] | 0.227 [0.206, 0.247] | 26.2% [24.3%, 28.1%] | 1.380 |

Uparena razlika Top-3 (aktivna − nasumična): +6.3 pp [+4.0, +8.7], značajno: da.

Kosinus se i dalje računa prema linearnom dijelu w*, jer prava korisnost nema linearni ekvivalent — tu metriku za P4 treba čitati sa rezervom.

## Ograničenja

1. **Korisnik odgovara po istom modelu koji pretpostavljamo** (P1–P3): logistički, linearan po normalizovanim osobinama. To je najblagonaklonija provjera i rezultati su gornja granica za čovjeka. P4 (T10) pokazuje šta se dešava kad pretpostavka padne.

2. **Katalog je fiksan** (35 telefona, 595 parova). Rezultati zavise od njegove strukture, prije svega od toga koliko telefona uopšte može biti „pravi najbolji“ za neko w*.

3. **Četiri osobine.** Više osobina znači veći prostor i više pitanja za istu tačnost.

4. **Bootstrap je Monte Karlo približenje**: B = 10000 za tabele, B = 2000 za točke na krivama. Granice intervala imaju i sopstvenu simulacionu grešku reda nekoliko desetinki procentnog poena.

5. **Metrike Top-1/Top-3 su stroge**: traže baš onaj telefon koji je maksimum po w*. Korisniku koji dobije drugi po redu preporuka nije beskorisna, ali se tu računa kao promašaj.

6. **Optimum prosjeka je na ivici mreže** (λ = 0.1, X = 20%). Moguće je da postoje bolje vrijednosti izvan nje, ali ih nismo tražili, da bismo poštovali unaprijed zapisano pravilo izbora (vidi T7).

