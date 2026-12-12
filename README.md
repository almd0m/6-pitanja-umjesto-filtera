# 6 pitanja umjesto filtera

Projekat iz predmeta **Vještačka inteligencija** — Univerzitet Donja Gorica, FIST.
Autori: **Almedin Mekić**, **Daris Velović**.

## Šta projekat radi

Umjesto filtera i klizača, korisnik odgovara na 6 poređenja „Telefon A vs Telefon B“.
Online logistička regresija nad razlikama osobina uči njegove preferencije, posle
svakog odgovora bira sljedeći najinformativniji par i na kraju daje Top 3 telefona
uz objašnjenje šta odgovori pokazuju. Metoda je izmjerena na 2000 simuliranih
korisnika, u poređenju sa nasumičnim izborom pitanja.

Korišćenje je cijelo u šest klikova: aplikacija prikaže dva telefona sa cijenom,
baterijom, ekranom i težinom, korisnik izabere jedan, i to šest puta. Zatim dobije
tri telefona kao ravnopravnu trojku, udjele četiri osobine, jednu rečenicu o tome
po čemu je prvi telefon bolji od drugog u pravim jedinicama, i dugme za još pitanja
ili novi početak.

## Kako radi

**Model.** Osobine su normalizovane min-max na [0, 1]. Za par (A, B) je
Δx = x_A − x_B, a vjerovatnoća da korisnik izabere A:

    P(A) = σ(w · Δx),    σ(z) = 1 / (1 + e^(−z))

Nema bias člana, pa je model invarijantan na zamjenu mjesta A i B
(Δx → −Δx, y → 1−y daje isti gubitak): redoslijed prikazivanja ne može ništa
naučiti.

**Gubitak** je zbir binarne unakrsne entropije po odgovorima plus L2 kazna:

    J(w) = −Σ_k [ y_k·ln p_k + (1−y_k)·ln(1−p_k) ] + (λ/2)·‖w‖²
    ∇J(w) = Σ_k (p_k − y_k)·Δx_k + λ·w

Zbir, a ne prosjek, jer tada uticaj kazne slabi kao λ/K kako odgovori stižu.
Zbog λ > 0 je J strogo konveksna, pa optimum postoji, jedinstven je i rješenje
je determinističko.

**Učenje.** Posle svakog odgovora gradijentni spust nad svim dosadašnjim
odgovorima, od prethodnog w (warm start), do ‖∇J‖ ≤ 10⁻⁸. Korak nije pogođen
nego izveden: pošto je p(1−p) ≤ ¼ i Δx ∈ [−1, 1]⁴, Lipšicova konstanta gradijenta
zadovoljava

    L ≤ ¼·Σ_k ‖Δx_k‖² + λ,    korak η = 1/L

što po lemi o spuštanju garantuje da gubitak opada u svakoj iteraciji.

**Izbor sljedećeg para.** Među parovima koji još nisu pitani uzima se onaj gdje je
model najnesigurniji, tj. gdje je |σ(w·Δx) − 0.5| najmanje. Pošto je
σ(z) − 0.5 = ½·tanh(z/2), to je isto što i min |w·Δx|, pa se računa u logit formi
da sigmoid ne bi zasićio u float aritmetici. Parovi sa najmanjih 20 % ‖Δx‖ se ne
razmatraju: kod skoro istih telefona je p ≈ 0.5 za **svako** w, pa odgovor ne nosi
informaciju. Za prvo pitanje (w = 0) su sve vjerovatnoće izjednačene, pa se bira
par sa najvećom ‖Δx‖.

**Preporuka.** Telefoni se rangiraju po skoru s_i = w · x_i i vraća se Top 3.
Važnost osobine je udio |w_j| / Σ|w|, a smjer iz predznaka.

Izabrani parametri su **λ = 0.1** i **X = 20 %** (prag τ = 0.4145, 476 dopuštenih
od 595 parova kataloga), podešeni u fazi 5 na odvojenom seed-u.

## Pokretanje

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py --server.address localhost
pytest
```

`--server.address localhost` je tu jer Streamlit po podrazumijevanom podešavanju
sluša na svim mrežnim interfejsima.

## Reprodukcija evaluacije

```
python -m src.simulate
```

Jedna komanda determinističko generiše `docs/results.md` i oba grafika. Traje
**oko 22 minuta** (mjereno: 1328 s i 1335 s u dva pokretanja, koja su dala
identične bajtove).

Tri seed-a, sa odvojenim ulogama:

| seed | uloga | n korisnika |
|---|---|---|
| 1234 | izbor najbolje kombinacije λ × X nad mrežom | 500 |
| 777 | poređenje „najbolja vs početna“ i interval uparene razlike | 500 |
| 42 | finalna evaluacija — svi brojevi ispod | 2000 |

Zašto tri: kombinacija izabrana kao maksimum nad 20 kandidata ima na tom istom
seed-u pristrasno visok rezultat. Interval uparene razlike se zato računa na
trećem, nezavisnom seed-u, a finalna evaluacija na četvrtom koraku lanca.

## Rezultati evaluacije

Glavna populacija: 2000 simuliranih korisnika, w* uniformno na jediničnoj sferi,
‖w*‖ = 8 (84 % odgovora u skladu sa pravim preferencijama). Intervali su 95 %,
bootstrap nad korisnicima.

**Glavni test** — Top-3 pogodak posle 6 pitanja, aktivna `|p−0.5|` vs nasumična:

| strategija | Top-3 | Top-1 | kosinus(w, w*) |
|---|---|---|---|
| nasumična | 66.5 % [64.4, 68.5] | 40.8 % [38.8, 43.0] | 0.700 [0.690, 0.711] |
| **aktivna \|p−0.5\|** | **70.1 % [68.1, 72.1]** | 45.6 % [43.4, 47.8] | 0.734 [0.724, 0.743] |

Uparena razlika: **+3.6 pp [+1.1, +6.0]** — interval ne sadrži nulu, pa je razlika
značajna. Isto važi i za Top-1 (+4.8 pp [+2.1, +7.5]) i kosinus (+0.033).

Referentni nivoi za Top-3 govore koliko toga dolazi od samih pitanja:

| nivo | Top-3 |
|---|---|
| slučajno pogađanje (3/35) | 8.6 % |
| tri najčešća pobjednika, **bez ijednog pitanja** | 39.1 % |
| 6 nasumičnih pitanja | 66.5 % |
| 6 aktivno izabranih pitanja | 70.1 % |

Dakle 6 poređenja donose oko +27 pp, a način njihovog izbora još +3.6 pp. Pošten
naslov je „6 poređenja je dovoljno“, a ne „aktivni izbor je ključ“.

![Top-3 pogodak u zavisnosti od broja pitanja](docs/top3_vs_questions.png)

Kriva se ne zaravnjuje do 12 pitanja (83.4 % na q = 12), pa je 6 kompromis u korist
korisnika, a ne optimum.

### Tri nalaza koja treba znati

1. **Sekundarna strategija je bolja kad model odgovara podacima.** Kriterijum
   `max p(1−p)·‖Δx‖²` („trag Hesijanovog člana“) daje Top-3 73.4 % [71.5, 75.3],
   što je +3.3 pp [+1.1, +5.4] iznad glavne strategije. Razlog je mjerljiv:
   glavna strategija 32.1 % pitanja postavlja u najslabijoj četvrtini parova,
   a sekundarna 0.0 %.
2. **Glavna strategija je otpornija kad model ne odgovara podacima.** Za korisnika
   sa budžetskom granicom, kome je sve iznad B € neprihvatljivo, glavna strategija
   daje Top-3 53.1 % [50.9, 55.2] a sekundarna 48.8 % [46.6, 50.9]; kosinus
   sekundarne pada na 0.227. Pravi korisnik sigurno ne odgovara tačno po našem
   modelu, pa aplikacija koristi glavnu strategiju.
3. **Objašnjenje je slabo kalibrisano, pa je formulisano oprezno.** Prava
   najvažnija osobina se pogađa u 52.1 % [50.0, 54.4] slučajeva (slučajno
   pogađanje među 4 osobine je 25 %). Stara formulacija „podjednako“ palila se u
   29.5 % slučajeva kod korisnika kojima su osobine stvarno bliske i u 24.1 % kod
   onih kojima nisu, pa o korisniku nije govorila gotovo ništa. Zato je uklonjena:
   tekst sada iznosi samo udjele, uokvirene sa „tvoji odgovori“.

Sve tabele — po broju pitanja, dijagnostika izabranih parova, bučni korisnici,
budžetski scenario, mreža podešavanja — su u **[docs/results.md](docs/results.md)**.

## Ograničenja

1. **Simulirani korisnici odgovaraju po istom modelu koji pretpostavljamo**
   (logistički, linearan po normalizovanim osobinama). To je najblagonaklonija
   moguća provjera i rezultati su gornja granica onoga što se očekuje od čovjeka.
   Scenario sa budžetskom granicom pokazuje šta se dešava kad pretpostavka padne:
   Top-3 pada sa 70.1 % na 53.1 %.
2. **Metrike Top-1/Top-3 su stroge**: traže baš onaj telefon koji je maksimum po
   w*. Korisniku koji dobije drugi po redu preporuka nije beskorisna, ali se tu
   računa kao promašaj.
3. **Katalog je fiksan** (35 telefona, 595 parova). Rezultati zavise od njegove
   strukture, prije svega od toga koliko telefona uopšte može biti „pravi
   najbolji“ za neko w*.
4. **Optimum mreže za podešavanje je na njenoj ivici** (λ = 0.1, X = 20 %).
   Moguće je da postoje bolje vrijednosti izvan nje, ali ih nismo tražili, da
   bismo poštovali unaprijed zapisano pravilo izbora.
5. **Četiri osobine.** Više osobina znači veći prostor i više pitanja za istu
   tačnost.

## Podaci (katalog)

`data/phones.csv` sadrži **35 telefona lansiranih 2024–2025**, sa četiri osobine:
`price_eur` (€), `battery_mah` (mAh), `screen_in` (inč), `weight_g` (g).

**Cijena je MSRP na lansiranju** — službena preporučena cijena (UVP) za **baznu
konfiguraciju memorije** na **njemačkom/EU tržištu** — a **ne današnja tržišna cijena.**

Zašto baš tako:
- To je **jedna, jasno definisana vrsta cijene za svaki model**, pa su poređenja
  međusobno dosljedna. Scrape-ovane cijene preprodavaca nisu: za dio modela ne
  postoje, a gdje postoje protivrječne su same sa sobom (npr. GSMArena za Galaxy
  S23 FE navodi €222 za 128 GB i €360 za 256 GB).
- **Zamrznuta je u vremenu**, pa su katalog i evaluacija iz faze 5 reproducibilni.
  Snapshot uličnih cijena znači da projekat daje druge rezultate svakog mjeseca.
- Objavljena je i provjerljiva — izvor za svaku cijenu je naveden ispod.

Posljedica koju treba znati: modeli iz 2024. u katalogu izgledaju skuplje nego što
danas realno koštaju (npr. Galaxy S25 Ultra je lansiran na €1449).

Ako za model nije postojao pouzdan MSRP u evrima iz izvještaja sa lansiranja, model
je **izbačen iz kataloga**, a ne procijenjen. Tako su ispali Motorola Edge 50 Pro,
Moto G15, Redmi Note 14, Poco X7, Honor X9b, Galaxy A36 5G i Oppo Find X8.

**Specifikacije** (baterija, ekran, težina): GSMArena i službene stranice proizvođača,
uz njemačku tehničku štampu (teltarif.de, Notebookcheck, heise, inside-digital).
**Datum pristupa svim izvorima: 10.12.2026.**

Dvije napomene o specifikacijama:
- Gdje postoje regionalne verzije, uzeta je **evropska/globalna**: Honor 400 ima
  5300 mAh u EU (6000 mAh u Kini), Xiaomi 15 ima 5240 mAh globalno (5400 mAh u Kini),
  Redmi Note 14 Pro+ ima 5110 mAh u EU.
- Gdje se izvori razlikuju za nekoliko grama, uzeta je vrijednost sa specifikacije
  proizvođača ili GSMArena-e.

### Izvor cijene po modelu

| Telefon | MSRP | Izvor |
|---|---|---|
| Xiaomi Redmi 14C | 140 € | [Notebookcheck](https://www.notebookcheck.com/Xiaomi-Redmi-14C-Neues-Einsteiger-Smartphone-startet-mit-Rabatt-in-Deutschland.910054.0.html) |
| Honor 400 Smart 5G | 199 € | [Notebookcheck](https://www.notebookcheck.com/Honor-400-Smart-5G-startet-ab-179-Euro-mit-6-500-mAh-Akku-in-Deutschland.1128942.0.html) |
| Samsung Galaxy A16 5G | 229 € | [Notebookcheck](https://www.notebookcheck.com/Samsung-Galaxy-A16-5G-startet-in-Deutschland-mit-6-Android-Updates-und-90-Hz-AMOLED-Display-fuer-229-Euro.899745.0.html) |
| Nothing CMF Phone 1 | 239 € | [ComputerBase](https://www.computerbase.de/2024-07/cmf-phone-1-dieses-smartphone-hat-den-dreh-raus-und-kostet-239-euro/) |
| Nothing Phone (3a) | 329 € | [inside-digital](https://www.inside-digital.de/handys/nothing-phone-3a) |
| Motorola Moto G85 | 349 € | [Notebookcheck](https://notebookcheck.com/Motorola-Moto-G85-startet-fuer-349-Euro-mit-1-600-Nits-OLED-Display-LYT-600-Kamera-und-Snapdragon-6s-Gen-3.852883.0.html) |
| Xiaomi Poco X7 Pro | 370 € | [Galaxus](https://galaxus.de/en/page/poco-x7-and-x7-pro-two-new-mid-range-smartphones-36276) |
| Sony Xperia 10 VI | 399 € | [teltarif](https://www.teltarif.de/smartphone/sony/xperia-10-vi/) |
| Honor 400 | 450 € | [Honor](https://www.honor.com/global/news/honor-400-launch/) |
| Xiaomi Poco F6 | 450 € | [GSMChoice](https://www.gsmchoice.com/en/news/7803/) |
| Xiaomi Redmi Note 14 Pro+ 5G | 469 € | [Notebookcheck](https://www.notebookcheck.com/Xiaomi-Redmi-Note-14-Pro-Plus-Smartphones-sind-ab-sofort-in-Deutschland-erhaeltlich-mit-bis-zu-3-000-cd-m2-und-Snapdragon-7s-Gen-3.933249.0.html) |
| Samsung Galaxy A56 5G | 479 € | [Samsung Newsroom DE](https://news.samsung.com/de/einfach-awesome-die-neue-samsung-galaxy-a-serie-ist-ab-sofort-erhaltlich) |
| OnePlus Nord 4 | 499 € | [Notebookcheck](https://www.notebookcheck.com/OnePlus-Nord-4-startet-mit-Metall-Unibody-6-Jahren-Updates-und-2-150-Nits-AMOLED-Display-fuer-499-Euro.863986.0.html) |
| Google Pixel 9a | 549 € | [nextpit](https://www.nextpit.de/handys/google-pixel-9a) |
| Honor 200 | 600 € | [Notebookcheck](https://www.notebookcheck.com/Honor-200-und-Honor-200-Pro-starten-in-Deutschland-mit-4-000-Nits-AMOLED-50-MP-Triple-Kamera-und-5-200-mAh.846428.0.html) |
| Motorola Edge 60 Pro | 600 € | [teltarif](https://www.teltarif.de/smartphone/motorola/edge-60-pro/) |
| Apple iPhone 16e | 699 € | [Macwelt](https://www.macwelt.de/article/2613098/iphone-16e-vorgestellt.html) |
| OnePlus 12R | 699 € | [Notebookcheck](https://www.notebookcheck.com/OnePlus-12R-Genshin-Impact-Edition-startet-fuer-699-Euro-mit-Vorbesteller-Bonus-16-GB-RAM-und-viel-Zubehoer.808197.0.html) |
| Samsung Galaxy S24 FE | 749 € | [teltarif](https://www.teltarif.de/smartphone/samsung/galaxy-s24-fe/) |
| Nothing Phone (3) | 799 € | [teltarif](https://www.teltarif.de/smartphone/nothing/phone-3/) |
| Samsung Galaxy S25 | 899 € | [mobiFlip](https://www.mobiflip.de/shortnews/samsung-galaxy-s25-reihe-ist-offiziell-preise-und-datum-fuer-deutschland/) |
| Google Pixel 10 | 899 € | [teltarif](https://www.teltarif.de/h/google/pixel-10/) |
| Apple iPhone 16 | 949 € | [Vodafone DE](https://www.vodafone.de/featured/smartphones-tablets/iphone-16-preis-so-viel-sollen-die-modelle-kosten/) |
| Asus Zenfone 11 Ultra | 999 € | [Notebookcheck](https://notebookcheck.com/Asus-Zenfone-11-Ultra-startet-fuer-999-Euro-mit-144-Hz-AMOLED-50-MP-Gimbal-Kamera-und-5-500-mAh-Akku.813190.0.html) |
| OnePlus 13 | 999 € | [GSMArena](https://m.gsmarena.com/oneplus_13_begins_global_rollout_with_a_100_price_hike-amp-65994.php) |
| Xiaomi 15 | 1000 € | [netzwelt](https://www.netzwelt.de/news/239637-xiaomi-15-15-ultra-vorgestellt-neuen-leica-handys-kosten.html) |
| Apple iPhone 16 Plus | 1099 € | [GSMArena](https://m.gsmarena.com/here_are_the_apple_iphone_16_and_iphone_16_pro_prices_around_the_world-news-64467.php) |
| Apple iPhone Air | 1199 € | [teltarif](https://www.teltarif.de/smartphone/apple/iphone-air-1tb/) |
| Google Pixel 9 Pro XL | 1199 € | [inside-digital](https://www.inside-digital.de/handys/google-pixel-9-pro-xl) |
| Samsung Galaxy S25 Edge | 1249 € | [teltarif](https://www.teltarif.de/smartphone/samsung/galaxy-s25-edge/) |
| Honor Magic7 Pro | 1300 € | [GSMArena](https://m.gsmarena.com/honor_launches_the_magic7_pro_and_magic7_lite_in_europe-amp-66093.php) |
| Sony Xperia 1 VI | 1399 € | [teltarif](https://www.teltarif.de/smartphone/sony/xperia-1-vi/) |
| Samsung Galaxy S25 Ultra | 1449 € | [mobiFlip](https://www.mobiflip.de/shortnews/samsung-galaxy-s25-reihe-ist-offiziell-preise-und-datum-fuer-deutschland/) |
| Apple iPhone 16 Pro Max | 1449 € | [teltarif](https://www.teltarif.de/smartphone/apple/iphone-16-pro-max/) |
| Xiaomi 15 Ultra | 1500 € | [Notebookcheck](https://www.notebookcheck.com/Xiaomi-15-Ultra-mit-200-MP-Leica-Tele-Kamera-startet-mit-Launch-Aktionen-im-Wert-von-500-Euro-in-Deutschland.969106.0.html) |

Cijene sa decimalama zaokružene su na cijeli evro (npr. €449,90 → 450).

Napomena: naslov članka za Honor 400 Smart navodi 179 € — to je cijena **4G**
verzije; u katalogu je **5G** verzija (4/128 GB), koju isti članak navodi na 199 €.

### Normalizacija

Min-max po koloni: `x' = (x − min) / (max − min)`, računato nad cijelim katalogom.
Izabrana je umjesto z-score jer je `Δx = x_A − x_B` tada ograničen na `[−1, 1]`
(sigmoid se ne zasićuje, gradijent ostaje zdrav uz samo 6 odgovora), jer L2 kazna
`(λ/2)‖w‖²` jednako kažnjava sve četiri osobine kad im je opseg identičan, i jer
`|w_i|` postaje direktno uporediv, što je neophodno za objašnjenje preporuke.

## Struktura projekta

```
sest-pitanja/
├── app.py                      # Streamlit aplikacija (faza 6)
├── data/phones.csv             # katalog, 35 telefona
├── src/
│   ├── catalog.py              # učitavanje i min-max normalizacija
│   ├── model.py                # logistička regresija nad Δx, L2, gradijentni spust
│   ├── selection.py            # izbor para |p − 0.5|, prag na ‖Δx‖
│   ├── recommend.py            # Top 3, udjeli osobina, tekst objašnjenja
│   └── simulate.py             # simulirani korisnici i evaluacija (faza 5)
├── tests/                      # 82 testa (pytest)
├── docs/
│   ├── results.md              # tabele T1–T10
│   ├── top3_vs_questions.png
│   └── cosine_vs_questions.png
├── requirements.txt
├── CLAUDE.md
└── README.md
```
