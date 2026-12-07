# Dataset frcsub_v1

Zadaci oduzimanja razlomaka (FrcSub domen) i odgovori simuliranih učenika za svih 26 stanja ekspertskog prostora znanja (notebook 04). Tačan odgovor, Q-red zadatka i odgovor učenika računa rešavač sa pravilima (`src/twins/solver.py`), nikad model. Svaki odgovor ima trag rešavanja korak po korak i listu primenjenih grešaka iz kataloga.

Dataset služi za treniranje digitalnih blizanaca (neuronskih mreža koje rešavaju test kao učenik sa zadatim stanjem znanja) i za evaluaciju: IITA nad odgovorima blizanaca i poređenje sa realnim FrcSub podacima.

## Kako se pravi

```bash
# generisanje i sve provere (izvršava se ceo notebook)
jupyter nbconvert --to notebook --execute --inplace 05_frcsub_dataset_build.ipynb

# ili samo generisanje, iz korena repozitorijuma
PYTHONPATH=src python -m twins.generate configs/frcsub_v1.yaml

# testovi
python -m pytest
```

Isti config uvek daje isti dataset. Generator odbija da prepiše postojeći folder; notebook 05 to radi namerno, za istu verziju. Nova verzija je nova kopija configa (`configs/frcsub_v2.yaml`, `name: frcsub_v2`) i novi folder.

**Izveštaj (PDF).** Notebook 06 samo čita dataset. PDF se pravi preko HTML-a (LaTeX nije potreban):

```bash
jupyter nbconvert --to notebook --execute --inplace 06_frcsub_dataset_showcase.ipynb
jupyter nbconvert --to html --no-input --output izvestaj 06_frcsub_dataset_showcase.ipynb
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless --no-pdf-header-footer \
    --print-to-pdf=Generator_zadataka_i_dataset_blizanaca.pdf izvestaj.html
```

## Fajlovi

| Fajl | Sadržaj |
| --- | --- |
| `tasks.parquet` | jedan red = jedan jedinstven zadatak (1771) |
| `students.parquet` | jedan red = jedan simulirani učenik (5200, po 200 iz svakog stanja) |
| `responses.parquet` | jedan red = jedan odgovor, učenik × zadatak (540 800) |
| `states.json` | veštine, 26 stanja, 47 prelaza, preduslovi, 10 ciljnih Hase implikacija |
| `bugs.json` | katalog grešaka: oznaka, veština, opis, primer, uslov, izvor |
| `families.json` | familije F1–F12, D1–D8 i FrcSub: opis, primer, uslov, ciljane veštine, izvor, broj zadataka |
| `metadata.json` | seed, git commit, ceo config, broj redova po tabeli i skupu, datum, verzije paketa |
| `checks.json` | rezultati provera 1–8 i pytest-a (piše ih notebook 05) |
| `sample.csv` | 200 nasumičnih odgovora za pregled u Excelu, trag kao tekst |
| `viewer.html` | samostalan pregled u browseru: jedan učenik po stanju, trag na klik |

Parquet fajlovi nisu u git-u (`.gitignore`), jer se uvek mogu regenerisati iz configa. Tabele se učitavaju sa `pandas.read_parquet` ili `twins.generate.load_dataset`.

## Kolone

**tasks.parquet**

| Kolona | Opis |
| --- | --- |
| `task_id` | oznaka zadatka: `F5_0042`, `D3_02`, `FRC_10` |
| `family` | F1–F12, D1–D8 ili FrcSub |
| `kind` | `subtract` (oduzimanje), `convert` (ceo broj u razlomak), `reduce` (skrati), `expand` (proširi na zajednički imenilac), `borrow` (pozajmi celinu) |
| `split` | `train`, `test`, `diagnostic`, `frcsub` |
| `w1, n1, d1` | prvi broj kao (ceo deo, brojilac, imenilac) |
| `w2, n2, d2` | drugi broj; kod `convert` samo `d2` (traženi imenilac); prazno kod `reduce` i `borrow` |
| `text` | tekst zadatka, npr. `4 1/4 − 2 3/4` |
| `correct` | tačan odgovor; kod oduzimanja skraćen mešoviti broj (`1 1/2`), kod ostalih vrsta tačno traženi zapis (`6/3`, `2 7/5`) |
| `correct_intermediate` | tačan međukorak (skraćeni prvi razlomak) kad zadatak traži V3, inače prazno |
| `q_V1 … q_V8` | Q-red (0/1), izračunat rešavačem |
| `diag_skill` | veština koju meri dijagnostički zadatak |
| `frcsub_item` | Z1–Z20 za originalne FrcSub zadatke |

**students.parquet**

| Kolona | Opis |
| --- | --- |
| `student_id` | `st00001` … `st05200` |
| `state_id` | stanje kao u notebooku 04, npr. `s1257` = {V1, V2, V5, V7} |
| `V1 … V8` | veštine stanja (0/1) |
| `bug_choice` | JSON: za svaku veštinu koja fali, izabrana greška iz kataloga |
| `strategy` | strategija rešavanja; u v1 uvek `B` |
| `consistency`, `slip`, `omit` | parametri šuma; u v1 `1.0`, `0.0`, `0.0` |

**responses.parquet**

| Kolona | Opis |
| --- | --- |
| `student_id`, `task_id` | veza sa druge dve tabele |
| `split` | skup zadatka (isto kao u `tasks`), radi lakšeg filtriranja |
| `answer` | odgovor učenika kao tekst (nikad kao `Fraction`, da bi `4/8` i `1/2` ostali različiti) |
| `answer_clean` | odgovor bez šuma; u v1 isti kao `answer` |
| `intermediate` | međukorak učenika kod zadataka sa V3 |
| `trace` | lista koraka: `step`, `skill`, `has_skill`, `rule` (`correct`, oznaka greške ili rezervno pravilo), `result` (međurezultat) |
| `bugs` | lista primenjenih grešaka |
| `slipped`, `omitted` | šum; u v1 uvek `False` |
| `value_ok` | vrednost odgovora je tačna |
| `form_ok` | oblik je ispravan (skraćeno do kraja, razlomački deo mešovitog broja pravi; kod ostalih vrsta tačno traženi zapis) |
| `intermediate_ok` | međukorak je tačan (samo kod zadataka sa V3) |
| `correct` | 0/1, kao u FrcSub-u: `value_ok`, `form_ok` i, kad se traži, `intermediate_ok` |

## Odluke

Mesta gde plan nije bio precizan ili je morao da se prilagodi stvarnom repozitorijumu.

1. **Raspored foldera.** Podaci su u `data/`, a notebookovi u korenu repozitorijuma (kao 01–04), pa su tamo i 05 i 06.
2. **Zapis negativnih brojeva.** Kod negativnog broja ceo deo i brojilac imaju isti znak (`-1 3/5` = `(-1, -3, 5)`). Kad pogrešno pravilo da ceo i razlomački deo suprotnog znaka, spajaju se u jedan broj sa istim imeniocem, bez skraćivanja. Brojilac 0 briše razlomački deo (`0/3` se piše `0`) i to se ne računa kao skraćivanje.
3. **V1 u strategiji B.** Kad od celog broja treba oduzeti razlomak, jedna celina se piše kao `d/d` (`2 − 1/3` → `1 3/3 − 1/3`), prema „jedna celina = n/n“ iz ekspertskog dokumenta. Zato FrcSub zadaci 7 i 15 dobijaju V1 bez V5, kao u originalnoj Q-matrici. U dijagnostičkom zadatku D1 traži se ceo broj sa zadatim imeniocem (`2 = 6/3`).
4. **V3 se računa samo nad umanjenim.** Korak „skrati pre oduzimanja“ je potreban kad prvi razlomak može tačno da se skrati na imenilac drugog (6/8 − 1/4), kao u primeru iz dokumenta i uslovu F9. Zato FrcSub zadatak 5 (4 3/5 − 3 4/10) zadržava V4 i V8, kao u originalu.
5. **Ocena zadataka sa V3.** Pošto preskakanje V3 može da da tačan konačan rezultat drugim putem, kod svakog zadatka čiji Q-red sadrži V3 traži se i tačan međukorak. Zato postoji kolona `intermediate_ok`.
6. **V6 se određuje automatski.** Pozajmica između cifara je potrebna kad je umanjeni brojilac bar dvocifren i bar jedna njegova cifra manja od odgovarajuće cifre umanjioca. Zbog toga FrcSub zadatak 10 dobija V6 (16 − 7), a zadatak 1 ga dobija kao u originalu (20 − 9).
7. **Oduzimanje celih delova** (korak 7) je aritmetika celih brojeva; veština V2 se beleži u koraku 1 (razdvajanje), gde su i njene greške.
8. **Uslov primenljivosti greške.** Greška je primenljiva kad važi njen uslov i kad menja rezultat koraka. „Uzima veći imenilac“ se ponaša deterministički (uvek veći), a „skraćuje samo brojilac“ deli brojilac najmanjim zajedničkim prostim činiocem (4/8 → 2/8).
9. **Bez slučajno tačnih odgovora u v1.** Retko se desi da kombinacija grešaka slučajno da tačan odgovor (npr. 3/5 − 4/10 uz oduzimanje imenilaca daje 1/5). Pošto je u v1 učenik potpuno dosledan i bez pogađanja, tada se koristi najbliža druga kombinacija primenljivih grešaka (najmanje promena u odnosu na izabrane, prvo po redosledu kataloga), a ako takve nema, rezervno pravilo „preskoči korak“. Slučajno tačni odgovori pripadaju modelu šuma u v2. Zbog ovoga konjunktivno pravilo važi za sve zadatke, uključujući FrcSub 20.
10. **Familije zadataka.** Zadatak se prihvata samo ako je njegov Q-red baš skup ciljanih veština familije (kod F9 V8 sme da izostane), ako su ulazni razlomci pravi i skraćeni (osim prvog razlomka u F9) i ako važi konjunktivno pravilo za sva stanja i sve kombinacije grešaka. Familije F1, F8 i F9 imaju manje od 200 zadataka jer opseg imenilaca 2–12 ne dozvoljava više. F2 i D6 koriste dvocifrene brojioce i imenioce do 99.
11. **Preklapanje skupova.** F zadaci ne ponavljaju zapis iz dijagnostičkog testa ni iz FrcSub 20. Dijagnostički zadaci D2_01 (3 7/8 − 2) i D7_01 (6/7 − 4/7) su namerno isti kao FrcSub Z9 i Z6, jer su to primeri iz plana.
12. **Dijagnostički zadaci D4 i D5.** D4 traži da se prvi razlomak proširi na najmanji zajednički imenilac oba razlomka (jedan broj kao odgovor). D5 traži da se mešoviti broj napiše sa celim delom manjim za 1 (`3 2/5` → `2 7/5`).
13. **Odgovori na test zadatke.** Svaki učenik pored 40 trening zadataka rešava i 12 test zadataka (`test_tasks_per_student`), da bi kasnije postojali referentni odgovori za evaluaciju blizanaca na zadacima koje mreža nije videla. Ti redovi imaju `split = test` i ne ulaze u trening.
14. **Seed-ovi.** Glavni seed (2026) se deli na nezavisne tokove (zadaci, podela, učenici, raspodela zadataka) preko `numpy.random.SeedSequence`. Dijagnostički test ima poseban seed (1984), pa se ne menja kad se promeni glavni.
15. **Šum.** Struktura postoji (`NoiseModel`, `NoNoise`, kolone `answer_clean`, `slipped`, `omitted`, `consistency`, `slip`, `omit`), ali je u v1 isključena. Kad se uključi, `answer_clean` se računa ponovnim rešavanjem bez šuma.
16. **Nove greške.** Nova greška se dodaje kao novi zapis u `CATALOG` u `src/twins/bugs.py`, sa poljem `source` (rad i mesto u radu) i primerom u `BUG_EXAMPLES` u `src/twins/checks.py`, koji test automatski proverava.

## FrcSub 20 naspram originalne Q-matrice

Automatski Q-red se poklapa sa originalnom Q-matricom kod 16 od 20 zadataka. Razlike:

| Zadatak | Original | Automatski | Razlog |
| --- | --- | --- | --- |
| Z4 (3 1/2 − 2 3/2) | V2, V3, V5, V7 | V2, V5, V7 | original beleži V3 zbog nepravog razlomka u umanjiocu; ovde ga rešava pozajmljivanje |
| Z10 (4 4/12 − 2 7/12) | V2, V5, V7, V8 | V2, V5, V6, V7, V8 | posle pozajmljivanja 16 − 7 traži pozajmicu između cifara |
| Z19 (4 − 1 4/3) | V1, V2, V3, V5, V7 | V1, V2, V5, V7 | isto kao Z4 |
| Z20 (4 1/3 − 1 5/3) | V2, V3, V5, V7 | V2, V5, V7 | isto kao Z4 |
