# CLAUDE.md — "6 pitanja umjesto filtera"

Studentski projekat iz predmeta Vještačka inteligencija (UDG, FIST). Autori: Almedin Mekić i Daris Velović.

## Ideja u jednoj rečenici
Umjesto filtera i klizača, korisnik odgovori na 6 poređenja "Telefon A vs Telefon B"; online logistička regresija nad razlikama osobina uči njegove preferencije, bira sljedeći najinformativniji par i na kraju daje Top 3 telefona uz objašnjenje šta je bilo presudno.

## Pravila rada (obavezno)
1. **Minimalizam.** Najjednostavnije rješenje koje radi. Bez dodatnih biblioteka, slojeva apstrakcije, klasa "za svaki slučaj" i konfiguracionih sistema.
2. **Samo tehnike sa predmeta.** Logistička regresija sa gradijentnim spustom i L2 regularizacijom, napisana ručno u NumPy-ju. **Bez scikit-learn modela, bez bajesovskih metoda (MCMC, Laplace, D-optimalnost), bez neuronskih mreža.**
3. **Autor mora razumjeti svaki red.** Posle svake faze ukratko objasni (na crnogorskom) šta je urađeno i zašto, i navedi formule koje kod implementira.
4. **Plan → Implementacija → Provjera.** Prije pisanja koda za fazu, predloži plan i sačekaj potvrdu. Posle implementacije pokreni testove i pokaži rezultat.
5. **Jedna faza po jedna.** Ne prelazi na sljedeću fazu bez odobrenja.
6. Komentari i UI tekst na crnogorskom; nazivi varijabli i funkcija na engleskom.

## Tehnologije
- Python 3.11+
- NumPy, pandas — podaci i model
- Streamlit — korisnički interfejs
- matplotlib — grafici evaluacije
- pytest — testovi

## Planirana struktura
```
sest-pitanja/
├── CLAUDE.md
├── README.md
├── requirements.txt
├── data/
│   └── phones.csv          # katalog telefona (~30–50 modela)
├── src/
│   ├── catalog.py          # učitavanje i normalizacija osobina
│   ├── model.py            # online logistička regresija nad Δx, L2
│   ├── selection.py        # izbor para (p ≈ 0.5) + nasumični baseline
│   ├── recommend.py        # Top 3 + objašnjenje iz težina
│   └── simulate.py         # simulirani korisnici i evaluacija
├── tests/
├── docs/
└── app.py                  # Streamlit aplikacija
```

## Model (suština)
- Osobine telefona: cijena, baterija (mAh), ekran (inči), težina (g). Normalizacija na [0, 1] (min-max) ili z-score — izabrati jedno i obrazložiti.
- Za par (A, B): Δx = x_A − x_B.
- P(korisnik bira A) = σ(w · Δx), σ(z) = 1 / (1 + e^(−z)). Bez bias člana (redoslijed A/B ne smije biti bitan).
- Gubitak: binarna unakrsna entropija + (λ/2)·‖w‖².
- Učenje: posle svakog odgovora nekoliko koraka gradijentnog spusta nad svim dosadašnjim odgovorima (mali skup, brzo je).
- Izbor sljedećeg para: među parovima koji još nisu pitani, uzeti onaj gdje je |σ(w · Δx) − 0.5| najmanje (najveća nesigurnost). Za prvo pitanje (w = 0) izabrati par sa najvećom razlikom osobina ili nasumično — obrazložiti.
- Preporuka: rangirati sve telefone po skoru w · x, vratiti Top 3. Objašnjenje: osobina sa najvećim |w_i| i njen smjer ("najviše ti je bilo važno da je telefon lakši").

## Evaluacija
- Simulirani korisnik ima skriveni vektor težina w* i odgovara po σ(w* · Δx) (sa šumom).
- Poređenje: aktivni izbor pitanja vs nasumični izbor pitanja, uz isti broj pitanja (6).
- Metrike (na N = 500+ simuliranih korisnika, fiksni seed):
  - Top-1 pogodak: da li je stvarno najbolji telefon (po w*) na prvom mjestu
  - Top-3 pogodak: da li je u Top 3
  - Kosinusna sličnost između w i w*
- Grafik: metrika u zavisnosti od broja pitanja (1–6) za obje strategije.

## Faze
1. **Katalog** — `data/phones.csv` sa realnim modelima (naziv, cijena €, baterija, ekran, težina) + `catalog.py` + testovi.
2. **Model** — `model.py` (sigmoid, gubitak, gradijent, fit) + testovi (npr. model nauči očiglednu preferenciju).
3. **Izbor para** — `selection.py`, aktivni + nasumični + testovi.
   - Parovi sa malim ‖Δx‖ (skoro isti telefoni) se **ne razmatraju** pri aktivnom izboru pitanja:
     kod njih je p = σ(w · Δx) ≈ 0.5 za **svako** w, pa kriterijum |p − 0.5| → min lažno prepoznaje
     takav par kao „najinformativniji“, a odgovor korisnika ne nosi informaciju — gradijent
     (σ − y)·Δx je blizu nule i učenje stoji. Prag za minimalno ‖Δx‖ određujemo u fazi 3.
4. **Preporuka i objašnjenje** — `recommend.py` + testovi.
5. **Simulacija i evaluacija** — `simulate.py`, tabela rezultata i grafik u `docs/`.
   - **Tri strategije se porede, i ništa više:** (a) nasumična, (b) aktivna
     `min |p − 0.5|` — **glavna**, iz sažetka projekta, (c) aktivna `max p(1−p)·‖Δx‖²` —
     **sekundarna**, opisuje se kao „trag Hesijanovog člana“, nikako kao optimalni dizajn.
   - **Dijagnostika kvaliteta izabranih pitanja.** Kriterijum `min |w·Δx|` **strukturno
     nagrađuje parove sa malim ‖Δx‖**, jer je `|z| ≤ ‖w‖·‖Δx‖` malo za **svako** w.
     Prag τ taj problem samo pomjera: parovi odmah iznad τ i dalje imaju prednost.
     Zato za **svaku** strategiju bilježimo i poredimo:
       * prosječnu ‖Δx‖ izabranih parova,
       * udio izabranih parova sa ‖Δx‖ u donjoj četvrtini raspodjele **dopuštenih** parova.
     Ako aktivna strategija ima osjetno manju prosječnu ‖Δx‖ od nasumične, ona bira
     slaba pitanja i to se mora prijaviti, bez obzira na to kako ispadnu Top-1/Top-3.
6. **Streamlit aplikacija** — `app.py`: 6 pitanja → Top 3 → objašnjenje.
   - **Raspored A/B na ekranu je nasumičan.** Modelu redoslijed ne smeta — nema bias člana,
     pa je gubitak invarijantan na zamjenu (Δx → −Δx, y → 1−y) — ali **ljudi imaju sklonost
     ka lijevom izboru**, pa bi fiksni raspored unio sistematsku grešku u same odgovore.
     Što se bilježi: Δx uvijek u kanonskom smjeru (i < j iz kataloga), a y se postavlja
     prema tome koji je telefon korisnik stvarno izabrao, bez obzira gdje je bio prikazan.
7. **README** — kako se pokreće, rezultati evaluacije.

## Komande
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pytest
streamlit run app.py
```
