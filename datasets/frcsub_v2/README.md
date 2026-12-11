# Dataset frcsub_v2

Druga verzija dataseta za digitalne blizance. Generator, rešavač, katalog grešaka, format tabela i kolone su isti kao u `frcsub_v1` (opis kolona je u `datasets/frcsub_v1/README.md`). `frcsub_v1` se ne menja i iz svog configa se i dalje generiše identično.

## Kako se pravi

```bash
python scripts/build_dataset.py --config configs/frcsub_v2.yaml            # generisanje + provere 1–14
python scripts/build_dataset.py --config configs/frcsub_v2.yaml --checks-only
```

Rezultati provera su u `checks.json`.

## Sadržaj

| | v1 | v2 |
| --- | --- | --- |
| familija zadataka | 18 | 22 (+ DG1–DG4) |
| jedinstvenih zadataka | 3324 | 4040 (3388 trening, 600 test, 32 dijagnostička, 20 FrcSub) |
| učenika | 5200 (200 po stanju) | 6800 (200, 300 ili 400 po stanju) |
| trening zadataka po učeniku | 40 | 50 |
| odgovora | 540 800 | 775 200 |

Broj učenika po stanju je u `metadata.json` (`students_per_state`).

## Šta je promenjeno i zašto

Analiza prvog blizanca (notebook 07, v1) pokazala je dva glavna izvora grešaka: (1) zajednički imenilac kod zadataka sa različitim imeniocima bio je i do 132, dok u originalnim FrcSub zadacima nije veći od 24; (2) dijagnostički test sadrži vrste zadataka kojih u treningu nije bilo, pa ih mreža nije mogla da reši.

1. **Zajednički imenilac najviše 24** (`limits.max_common_denominator`). Važi za oduzimanje i proširivanje sa različitim imeniocima (NZS). Zadaci sa istim imeniocem nisu ograničeni (npr. dvocifreni brojioci, imenilac do 99).
2. **Proizvod kod `convert` najviše 24** (`limits.max_convert_product`). Kod DP1 (npr. „Napiši 5 kao razlomak sa imeniocem 17“) tačnost prvog blizanca je padala već sa imeniocem većim od 6, jer je problem množenje (5 · 17 = 85). Sa granicom ostaje 53 zadatka, pa je za DP1 minimum ublažen na 40 trening + 10 test (`family_min`). Svi dijagnostički V1 zadaci (D1_01–D1_04) imaju proizvod 6, 8, 8 i 10, dakle unutar opsega treninga.
3. **Trening familije za vrste zadataka iz dijagnostičkog testa** (DG1–DG4), po istom pravilu kao dijagnostički zadaci:
   - DG1 `reduce` (skrati razlomak, Q = V8),
   - DG2 `expand` (proširi na zajednički imenilac, Q = V4),
   - DG3 `borrow` (pozajmi celinu, Q = V5),
   - DG4 dvocifreni brojioci sa istim imeniocem do 99 (Q = V6, V7).
   Vrsta `convert` već postoji kao DP1 (isto pravilo kao D1), pa nije pravljena dvaput; D2, D3 i D7 već imaju odgovarajuće familije (FS07, DP3, FS05). Svih 32 dijagnostička zadatka ostaju neviđena: nijedan trening ili test zadatak nije jednak nekom od njih (provera 14).
4. **Više vežbe za teške familije.** Svaki učenik rešava 50 trening zadataka: po 2 iz svake od 22 familije i po 1 više iz FS01, FS02, FS04, FS10, FS11 i DP1 (`hard_families`).
5. **Više učenika iz stanja sa V4 i V8** (`students_per_state_by_skill`): 400 za stanja sa V4 (tačan račun sa zajedničkim imeniocem je inače redak), 300 za ostala stanja sa V8, 200 za ostala.
6. **Proširenje opsega** kad familija nema dovoljno zadataka ide najviše do imenioca 24 (`numbers_extended`). Korišćeni opsezi su u `families.json` (DG1, DP1 i DP3 koriste imenioce do 24).
7. **Oracle IITA na balansiranom uzorku.** Pošto stanja imaju različit broj učenika, IITA neke pogrešne implikacije sa malo kontraprimera (400 od 6800) prihvata kao šum. Provera 7 se zato računa na po 200 učenika iz svakog stanja (kao u v1) i daje tačno 10 strelica; rezultat nad svim učenicima je zapisan u `checks.json`. Isto važi i za kasniju IITA proveru blizanaca.

DP3 nije menjana: njena tačnost kod prvog blizanca nije padala sa veličinom imenioca.
