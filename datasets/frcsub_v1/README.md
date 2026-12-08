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
| `tasks.parquet` | jedan red = jedan jedinstven zadatak (3324) |
| `students.parquet` | jedan red = jedan simulirani učenik (5200, po 200 iz svakog stanja) |
| `responses.parquet` | jedan red = jedan odgovor, učenik × zadatak (540 800) |
| `states.json` | veštine, 26 stanja, 47 prelaza, preduslovi, 10 ciljnih Hase implikacija |
| `bugs.json` | katalog grešaka: oznaka, veština, opis, primer, uslov, izvor |
| `families.json` | familije FS01–FS15, DP1–DP3, D1–D8 i FrcSub: opis, primer, izvor, struktura, Q-red (i FrcSub Q-red), razlog uključivanja, korišćeni opsezi brojeva, broj zadataka |
| `metadata.json` | seed, git commit, ceo config, broj redova po tabeli i skupu, datum, verzije paketa |
| `checks.json` | rezultati provera 1–12 i pytest-a (piše ih notebook 05) |
| `sample.csv` | 200 nasumičnih odgovora za pregled u Excelu, trag kao tekst |
| `viewer.html` | samostalan pregled u browseru: jedan učenik po stanju, trag na klik |

Parquet fajlovi nisu u git-u (`.gitignore`), jer se uvek mogu regenerisati iz configa. Tabele se učitavaju sa `pandas.read_parquet` ili `twins.generate.load_dataset`.

## Kolone

**tasks.parquet**

| Kolona | Opis |
| --- | --- |
| `task_id` | oznaka zadatka: `FS08_0042`, `DP1_0003`, `D3_02`, `FRC_10` |
| `family` | FS01–FS15, DP1–DP3, D1–D8 ili FrcSub |
| `kind` | `subtract` (oduzimanje), `convert` (ceo broj u razlomak), `reduce` (skrati), `expand` (proširi na zajednički imenilac), `borrow` (pozajmi celinu) |
| `split` | `train`, `test`, `diagnostic`, `frcsub` |
| `w1, n1, d1` | prvi broj kao (ceo deo, brojilac, imenilac) |
| `w2, n2, d2` | drugi broj; kod `convert` samo `d2` (traženi imenilac); prazno kod `reduce` i `borrow` |
| `text` | tekst zadatka, npr. `4 1/4 − 2 3/4` |
| `correct` | tačan odgovor; kod oduzimanja skraćen mešoviti broj (`1 1/2`), kod ostalih vrsta tačno traženi zapis (`6/3`, `2 7/5`) |
| `correct_intermediate` | tačan međukorak kad zadatak traži V3 (skraćeni prvi razlomak ili sređeni umanjilac), inače prazno |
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
4. **V3 = pojednostavljivanje pre oduzimanja.** Korak je potreban u dva slučaja: (a) prvi razlomak može tačno da se skrati na imenilac drugog (6/8 − 1/4 → 3/4 − 1/4), ili (b) umanjilac je mešoviti broj sa nepravim razlomljenim delom, koji se sređuje (2 3/2 → 3 1/2), kao u FrcSub definiciji veštine. Slučaj (b) gleda samo umanjilac: u FrcSub zadacima nepravi deo je uvek tamo, a umanjenik namerno dobija oblik 1 3/3 u koraku V1. Slučaj (a) gleda samo umanjeni, pa FrcSub zadatak 5 (4 3/5 − 3 4/10) zadržava V4 i V8, kao u originalu. Slučaj (b) je dodat u izmeni familija (videti dole).
5. **Ocena zadataka sa V3.** Pošto preskakanje V3 može da da tačan konačan rezultat drugim putem (u slučaju (a) preko zajedničkog imenioca, u slučaju (b) preko višestrukog pozajmljivanja), kod svakog zadatka čiji Q-red sadrži V3 traži se i tačan međukorak: skraćeni prvi razlomak, odnosno sređeni umanjilac. Zato postoji kolona `intermediate_ok`.
6. **V6 se određuje automatski.** Pozajmica između cifara je potrebna kad je umanjeni brojilac bar dvocifren i bar jedna njegova cifra manja od odgovarajuće cifre umanjioca. Zbog toga FrcSub zadatak 10 dobija V6 (16 − 7), a zadatak 1 ga dobija kao u originalu (20 − 9).
7. **Oduzimanje celih delova** (korak 7) je aritmetika celih brojeva; veština V2 se beleži u koraku 1 (razdvajanje), gde su i njene greške.
8. **Uslov primenljivosti greške.** Greška je primenljiva kad važi njen uslov i kad menja rezultat koraka. „Uzima veći imenilac“ se ponaša deterministički (uvek veći), a „skraćuje samo brojilac“ deli brojilac najmanjim zajedničkim prostim činiocem (4/8 → 2/8).
9. **Bez slučajno tačnih odgovora u v1.** Retko se desi da kombinacija grešaka slučajno da tačan odgovor (npr. 3/5 − 4/10 uz oduzimanje imenilaca daje 1/5). Pošto je u v1 učenik potpuno dosledan i bez pogađanja, tada se koristi najbliža druga kombinacija primenljivih grešaka (najmanje promena u odnosu na izabrane, prvo po redosledu kataloga), a ako takve nema, rezervno pravilo „preskoči korak“. Slučajno tačni odgovori pripadaju modelu šuma u v2. Zbog ovoga konjunktivno pravilo važi za sve zadatke, uključujući FrcSub 20.
10. **Familije zadataka.** Zadatak se prihvata samo ako je njegov Q-red baš Q-red familije, ako je rezultat ≥ 0 i ako važi konjunktivno pravilo za sva stanja i sve kombinacije grešaka. Detalji su u sekciji „Izmena familija zadataka“ ispod.
11. **Preklapanje skupova.** Zadaci familija ne ponavljaju zapis iz dijagnostičkog testa ni iz FrcSub 20. Dijagnostički zadaci D2_01 (3 7/8 − 2) i D7_01 (6/7 − 4/7) su namerno isti kao FrcSub Z9 i Z6, jer su to primeri iz plana.
12. **Dijagnostički zadaci D4 i D5.** D4 traži da se prvi razlomak proširi na najmanji zajednički imenilac oba razlomka (jedan broj kao odgovor). D5 traži da se mešoviti broj napiše sa celim delom manjim za 1 (`3 2/5` → `2 7/5`).
13. **Odgovori na test zadatke.** Svaki učenik pored 40 trening zadataka (2–3 iz svake od 18 familija) rešava i 12 test zadataka (`test_tasks_per_student`), da bi kasnije postojali referentni odgovori za evaluaciju blizanaca na zadacima koje mreža nije videla. Ti redovi imaju `split = test` i ne ulaze u trening.
14. **Seed-ovi.** Glavni seed (2026) se deli na nezavisne tokove (zadaci, podela, učenici, raspodela zadataka) preko `numpy.random.SeedSequence`. Dijagnostički test ima poseban seed (1984), pa se ne menja kad se promeni glavni.
15. **Šum.** Struktura postoji (`NoiseModel`, `NoNoise`, kolone `answer_clean`, `slipped`, `omitted`, `consistency`, `slip`, `omit`), ali je u v1 isključena. Kad se uključi, `answer_clean` se računa ponovnim rešavanjem bez šuma.
16. **Nove greške.** Nova greška se dodaje kao novi zapis u `CATALOG` u `src/twins/bugs.py`, sa poljem `source` (rad i mesto u radu) i primerom u `BUG_EXAMPLES` u `src/twins/checks.py`, koji test automatski proverava.

## Izmena familija zadataka (FS01–FS15, DP1–DP3)

Stare familije F1–F12 zamenjene su sa 18 novih, prema planu izmene familija. Ostalo (format tabela, kolone, config osim dela za familije, seed, broj učenika i zadataka po učeniku, D1–D8, katalog grešaka) je isto. Dijagnostički zadaci su provereno identični kao pre izmene.

**Kriterijumi.** (1) Uključen je svaki tip zadatka iz FrcSub-a: 15 različitih Q-obrazaca iz 20 originala daje FS01–FS15. (2) Svaki od 47 prelaza u grafu znanja je vidljiv: postoji familija koju stanje posle prelaza rešava, a stanje pre prelaza ne. Za prelaze koje FS familije ne pokrivaju dodate su DP1 (V1: ceo broj kao razlomak sa zadatim imeniocem, odgovor se ne skraćuje), DP2 (V6, V7: isti imenilac 11–20, dvocifren umanjenik) i DP3 (V3, V7: prvi razlomak se skraćuje na imenilac drugog, rezultat neskrativ, uz međukorak).

**Rezultat.** Samo FS familije pokrivaju 39/47 prelaza i razdvajaju 18/26 stanja; svih 18 familija pokriva 47/47 prelaza i razdvaja 26/26 stanja (provere 9 i 10). Plan je predviđao 36/47 i 16/26 samo za FS, računato sa Q-redovima iz FrcSub Q-matrice; stvarne brojke su veće zbog odluka 1 i 3 ispod.

**FS familije** čuvaju strukturu originala: tip umanjenika i umanjioca (ceo broj, pravi razlomak, nepravi razlomak, mešoviti broj, mešoviti broj sa nepravim razlomljenim delom) i da li su imenioci isti. Familija sa više originala ima više struktura i za svaku instancu bira jednu nasumično. Pozajmljivanje i skrativost rezultata slede iz Q-reda, jer se instanca prihvata samo kad je njen automatski Q-red jednak Q-redu familije. Nijedna instanca nije jednaka nekom od originala.

Odluke u ovoj izmeni:

1. **Proširena veština V3 (jedina izmena rešavača).** Pored skraćivanja prvog razlomka, V3 sada obuhvata i sređivanje nepravog razlomljenog dela mešovitog umanjioca (2 3/2 → 3 1/2), kao u FrcSub definiciji („simplify before subtracting“). Bez toga FS03 i FS15 ne bi mogle da traže V3, a učenik bez V3 bi ih rešavao tačno. Greška `V3_skip_simplify` tada ostavlja nesređen umanjilac kao međukorak; `V3_numerator_only` važi samo za skraćivanje razlomka.
2. **FS09 bez strukture Z11.** Posle sređivanja umanjioca Z11 (4 1/3 − 2 4/3) traži V3, a ne V5, pa nijedna instanca te strukture nema Q-red familije (V2, V5, V7). FS09 koristi samo strukturu Z17.
3. **FS15 ima Q-red iz rešavača.** Ceo broj se piše kao 3 3/3 (V1), a umanjilac se sređuje (V3), pa pozajmljivanje nije potrebno: Q-red je V1, V2, V3, V7 umesto FrcSub V1, V2, V3, V5, V7.
4. **FS08 bez pozajmice između cifara.** Original Z10 traži i V6 (16 − 7), pa se prihvataju samo instance familije bez V6, sa Q-redom iz FrcSub-a (V2, V5, V7, V8).
5. **Rezultat ≥ 0.** Originali Z4 i Z8 imaju rezultat 0, pa familije dozvoljavaju i nulu (dijagnostički zadaci i dalje traže pozitivan rezultat, da ostanu isti).
6. **Veličina familija.** Svaka familija ima najmanje 50 jedinstvenih zadataka u trening delu i najmanje 10 u test delu (`min_train_per_family`, `min_test_per_family`); test deo je 15% familije, a najmanje 10. Ako sa opsezima iz configa nema dovoljno zadataka, opseg se proširuje: prvo imenioci do 20, pa celi delovi do 9 (`numbers_extended`). To je bilo potrebno za DP1 i DP3 (imenioci do 20); korišćeni opsezi su u `families.json`.
7. **Raspodela po učeniku.** 40 trening zadataka se deli ravnomerno na 18 familija (2–3 iz svake). Redosled familija u `assign_tasks` je sada abecedni (ranije je zavisio od oznaka oblika F1–F12); to je jedina izmena u `student.py`.
8. **Putanje.** Plan navodi `data/frcsub/`, a podaci su u `data/` (`items_and_skills.md`, `frcsub_qmatrix.csv`). Tekstovi i Q-redovi originala iz tabele u planu poklapaju se sa tim fajlovima (test `test_fs_q_frcsub_matches_qmatrix`).
9. **Naziv veštine V3** u prikazu je „Pojednostavljivanje pre oduzimanja“ (kao u notebooku 04), jer više nije samo skraćivanje.

## FrcSub 20 naspram originalne Q-matrice

Automatski Q-red se poklapa sa originalnom Q-matricom kod 16 od 20 zadataka. Razlike (provera 6):

| Zadatak | Original | Automatski | Razlog |
| --- | --- | --- | --- |
| Z4 (3 1/2 − 2 3/2) | V2, V3, V5, V7 | V2, V3, V7 | posle sređivanja umanjioca razlika je 3 1/2 − 3 1/2, pa pozajmljivanje nije potrebno |
| Z10 (4 4/12 − 2 7/12) | V2, V5, V7, V8 | V2, V5, V6, V7, V8 | posle pozajmljivanja 16 − 7 traži pozajmicu između cifara |
| Z11 (4 1/3 − 2 4/3) | V2, V5, V7 | V2, V3, V7 | umanjilac 2 4/3 se sređuje u 3 1/3 (V3); original ovde ne beleži V3, iako ga beleži za isti oblik u Z4, Z19 i Z20; pozajmljivanje tada nije potrebno |
| Z19 (4 − 1 4/3) | V1, V2, V3, V5, V7 | V1, V2, V3, V7 | ceo broj se piše kao 3 3/3, a umanjilac se sređuje u 2 1/3, pa pozajmljivanje nije potrebno |

Svaki original pripada tačno jednoj FS familiji (provera 12). Q-red originala je jednak Q-redu familije za 17 od 20 zadataka; izuzeci su Z4 (familija FS03 uzima instance koje traže pozajmljivanje, kao Z20), Z10 (odluka 4) i Z11 (odluka 2).
