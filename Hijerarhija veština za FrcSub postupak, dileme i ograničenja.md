# Hijerarhija veština za FrcSub: postupak, dileme i ograničenja

Nov 24, 2026 · @Marko

## Uvod

Cilj je prostor znanja za FrcSub definisan veštinama: graf koji kaže koja veština je preduslov kojoj i kroz koja stanja učenik može da prođe od nijedne do svih 8 veština.

- **Podaci:** FrcSub (Tatsuoka), 536 učenika × 20 zadataka oduzimanja razlomaka, odgovori 0/1.
- **Q-matrica:** 20 × 8, veštine V1–V8 (V1 pretvaranje celog broja u razlomak, V2 odvajanje celog dela, V3 skraćivanje pre oduzimanja, V4 zajednički imenilac, V5 pozajmljivanje od celog dela, V6 pozajmljivanje po koloni, V7 oduzimanje brojilaca, V8 svođenje na najprostiji oblik).
- **Postupak:** DINA procenjuje profile veština iz odgovora, IITA nad tim profilima traži preduslove, a stanja znanja su svi skupovi veština koji poštuju preduslove.

Dokument prati odluke koje su usput morale da se donesu, šta je od njih zavisilo i gde podaci postavljaju granicu.

## 1. Zašto prvo DINA, pa tek onda IITA

Veštine se ne vide, vide se samo odgovori na zadatke. Zato se iz odgovora prvo procenjuje koje veštine učenik ima, pa se tek onda među veštinama traže preduslovi.

Za to služi **DINA** (Deterministic Inputs, Noisy „And“ gate). Prvo za svaki zadatak proceni koliko često znalac pogreši iz nepažnje (s) i koliko često neznalac pogodi (g). Zatim za svakog učenika uporedi njegove odgovore sa onim što bi uradio učenik iz svakog mogućeg stanja veština, uzimajući u obzir s i g, i za svako stanje da verovatnoću da je učenik baš u njemu.

DINA je izabran jer je konjunktivan kao KST (zadatak se rešava samo uz sve potrebne veštine) i standardan je za FrcSub. Na ovim podacima daje objavljene vrednosti: prosečno s = 0,142 i g = 0,103.

### Zašto ne IITA direktno nad odgovorima

Ideja je bila da se IITA pusti direktno na odgovore, pa da se preduslovi zadataka prevedu u preduslove veština preko Q-matrice. Tako se dobija redosled **zadataka**, u obliku „ko reši zadatak A, reši i zadatak B“. Problem je što se iz toga ne vidi redosled veština.

- **Većina toga se zna i bez podataka.** „Ko reši Z13 reši i Z6“: Z13 traži V2, V4, V5 i V7, a Z6 samo V7. Naravno da ko reši teži zadatak rešava i onaj koji je njegov deo.
- **Kad zadaci nemaju zajednički deo, ne zna se koja veština je „kriva“.** Ako bi se dobilo „ko reši Z15 (V1 + V7) reši i Z2 (V4 + V7)“, to može da znači da je V4 preduslov za V1, ali i da je Z2 samo lakši zadatak. Iz jedne strelice među zadacima može se izvesti više različitih strelica među veštinama, ili nijedna.
- **Težina se pomeša sa preduslovom.** Lak zadatak rešava skoro svako ko reši težak, i kada njihove veštine nemaju nikakve veze.

Zato IITA nad zadacima može da služi samo kao provera, a ne kao izvor preduslova veština.

## 2. Učenici bez ijedne i sa svih 8 veština

IITA zaključuje da je veština A preduslov za B kada skoro niko nema B bez A. Učenik koji ima B a nema A je **kontraprimer** i ruši taj preduslov.

Učenik koji ne zna ništa i učenik koji zna sve ne mogu da budu kontraprimer ni za jedan par veština: prvi nema ni A ni B, drugi ima obe. A takvih je u FrcSub oko trećine. Kad su u podacima, kontraprimera ima relativno malo za svaki par, pa IITA skoro svaki par proglasi preduslovom i dobija se skoro lanac sa 7 stanja.

Bez njih ostaju samo učenici koji su negde na pola puta, a samo oni pokazuju redosled učenja. Tada se graf grana i ima 28 stanja.

&#91;image: Preduslovi veština sa i bez ∅ i svih 8\]

Isključenje važi samo za traženje preduslova. Učenici iz ∅ i iz stanja sa svih 8 se posle normalno dodeljuju stanjima, jer su oba stanja deo prostora.

## 3. Rezultat

Dobijena su dva prostora znanja: čista IITA (28 stanja) i IITA uz pretpostavku da je V7 osnova (29 stanja). Drugi ima bolji fit i sva stanja osim ∅ su merljiva.

### 3.1 IITA (posterior, bez ∅ i svih 8)

Preduslovi: V3 → V5, V6 → V4 i V5, V4 → V1, V8 → V1 i V5, V8 → V2 = V7 (V2 i V7 su nerazdvojni). Iz ∅ se kreće sa V3, V6 ili V8, prostor se grana i skuplja u svih 8 veština.

Problem je donji deo grafa: 17 od 28 stanja nema V7 i ne rešava nijedan zadatak. Test ne može da ih razlikuje od ∅, pa je njihov redosled (npr. pozajmljivanje pre oduzimanja brojilaca) posledica šuma, ne nalaz.

&#91;image: IITA: putanje učenja, 28 stanja\]

Boja i broj učenika su za celu grupu stanja koju test ne razlikuje; isti broj rešenih zadataka znači istu grupu.

### 3.2 IITA + V7 kao osnova

Pretpostavka: V7 (oduzimanje brojilaca) je preduslov svih ostalih veština. IITA implikacije koje bi stavile nešto pre V7 se izbacuju, a sve ostalo određuje IITA.

- **Iz domena:** V7 je sama operacija oduzimanja razlomaka, ostale veštine su koraci oko nje.
- **Iz Q-matrice:** V7 je u 19 od 20 zadataka, test je sastavljen oko nje.
- **Iz podataka:** ne može se ni potvrditi ni oboriti, jer ko nema V7 ne rešava ništa. Zato je ovo pretpostavka, a ne nalaz.

Preduslovi: V7 → V3, V6, V8; V3 → V5; V6 → V4, V5; V4 → V1; V8 → V1, V2, V5. Posle V7 prostor se grana u tri pravca.

&#91;image: IITA + V7 osnova: preduslovi veština\]

&#91;image: IITA + V7 osnova: putanje učenja, 29 stanja\]

### 3.3 Poređenje

| prostor | stanja | merljivih grupa | stanja koja rešavaju 0 | učenika u dozvoljenom stanju | AIC | BIC |
| --- | --- | --- | --- | --- | --- | --- |
| bez hijerarhije | 256 | 58 | 64 | 100% | 9394,6 | 10658,4 |
| IITA | 28 | 7 | 17 | 68,2% | 9152,5 | 9439,5 |
| **IITA + V7 osnova** | **29** | **12** | **1 (∅)** | 67,1% | **9065,2** | **9356,5** |

„Merljive grupe“ su skupovi stanja koje test razlikuje (rešavaju različite zadatke). Grafovi oba prostora su u odeljcima 3.1 i 3.2.

## 4. Ograničenja: test teško razdvaja veštine

Glavno ograničenje nije u algoritmu nego u testu: veštine su zbijene u iste zadatke, pa podaci o redosledu veština govore malo.

### 4.1 Koliko zadataka meri svaku veštinu

| veština | zadataka | % tačnih u tim zadacima |
| --- | --- | --- |
| V7 oduzimanje brojilaca | 19 | 53% |
| V2 odvajanje celog dela | 13 | 49% |
| V5 pozajmljivanje od celog dela | 8 | 41% |
| V4 zajednički imenilac | 5 | 50% |
| V1 pretvaranje celog broja u razlomak | 3 | 39% |
| V3 skraćivanje pre oduzimanja | 3 | 41% |
| V8 svođenje na najprostiji oblik | 3 | 57% |
| V6 pozajmljivanje po koloni | 2 | 50% |

V7 je u 19 od 20 zadataka, pa učenik bez V7 ne rešava ništa, šta god drugo znao. V1, V3, V6 i V8 mere se u samo 2–3 zadatka, pa je njihov položaj u bilo kom grafu nepouzdan.

### 4.2 Stanja koja test ne razlikuje

Dva profila veština koja rešavaju isti skup zadataka test ne može da razlikuje. Od 256 profila nastaje samo 58 takvih dijagnostičkih grupa, a najveća ima 64 profila. DINA verovatnoću unutar grupe deli ravnomerno, pa IITA te izmišljene udele broji kao prave kontraprimere.

Za svaki par veština zato je proveren najbolji i najgori slučaj, po svim mogućim rasporedima unutar grupa (prag 0,12; red je preduslov kolone):

|  | V1 | V2 | V3 | V4 | V5 | V6 | V7 | V8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **V1** | · | x | ? | x | ? | x | x | x |
| **V2** | ? | · | ? | ? | ? | ? | + | ? |
| **V3** | ? | ? | · | ? | ? | ? | ? | ? |
| **V4** | ? | x | ? | · | ? | ? | x | x |
| **V5** | ? | x | ? | x | · | ? | x | x |
| **V6** | ? | ? | ? | ? | ? | · | ? | ? |
| **V7** | ? | + | ? | ? | ? | ? | · | ? |
| **V8** | ? | + | ? | ? | ? | ? | + | · |

**+** drži kako god da se raspodele profili koje test ne razlikuje, **x** pada u svakom slučaju, **?** test ne može da presudi.

Od 56 mogućih strelica podaci sigurno potvrđuju samo V8 → V2 = V7, a sigurno odbacuju 12. Sve ostalo, uključujući većinu strelica iz oba prostora iz odeljka 3, test ne može da potvrdi ni da obori.

### 4.3 Preduslovi koji nastaju iz sastava zadataka

Neki preduslovi ne govore o učenju, nego o tome kako su zadaci sastavljeni. Obrazac je uvek isti: veština koja se meri samo u lakom zadatku izgleda kao preduslov, a veština koja se meri samo u teškim zadacima izgleda kao poslednja.

| preduslov iz podataka | šta se zapravo vidi u zadacima |
| --- | --- |
| V8 → V7 i V8 → V2 | V8 se javlja samo zajedno sa V7, a najjači dokaz za V8 je Z12 (V7 + V8, 73% tačnih). On je skoro jednako lak kao zadaci samo za V7 (Z6 79%, Z8 75%) i bar jednako lak kao svaki zadatak sa V2 (najlakši ima 72%). Ko pokaže V7 ili V2, skoro sigurno reši i Z12, pa izgleda da ima V8. Učenik sa V7 bez V8 se na ovom testu ne može ni videti. |
| V6 → V4 | V6 se meri u Z1 (V4 + V6 + V7, 53%), koji je jednako težak kao zadaci samo za V4 (Z2 58%, Z3 51%). Ko reši Z2 i Z3, uglavnom reši i Z1, pa V6 izgleda kao preduslov za V4. |
| V6 → V5 | Isto: Z18 (V2 + V5 + V6 + V7, 47%) jednako je težak kao zadaci za V5 bez V6 (Z11 47%, Z17 43%). |
| V3 → V5 | V3 se javlja **samo** u zadacima koji traže i V5 (Z4, Z19, Z20). Test zato nikad ne može da vidi učenika koji ima V3 bez V5, a može da vidi V5 bez V3 (Z11, Z17). Odatle asimetrija koja izgleda kao preduslov. |
| V1 poslednji | V1 se meri samo u teškim zadacima (Z15 45%, Z7 40%, Z19 31%), pa ga pokazuju samo jaki učenici koji imaju i većinu ostalih veština. Detaljnije u 4.4. |

Svi ovi preduslovi su upravo oni koji su na grafovima izgledali neobično, na primer pozajmljivanje po koloni (V6) pre zajedničkog imenioca (V4).

### 4.4 Primer: V1 uvek ispada poslednji

V1 se meri samo u 3 zadatka, među najtežima (39% tačnih). Jedini dokaz da učenik ima V1 je da reši te zadatke, a ko ih reši, ima i većinu ostalih veština. Zato V1 izgleda kao poslednja veština, iako to nije nužno redosled učenja.

| varijanta (IITA + V7) | stanja | AIC | BIC |
| --- | --- | --- | --- |
| V4 i V8 → V1 (kako je dobijeno) | 29 | 9065,2 | 9356,5 |
| V1 traži samo V7 | 46 | 9025,9 | 9390,0 |
| V1 rano (preduslov za V4, V5, V8) | 28 | 9343,9 | 9631,0 |

Podaci ne traže da V1 bude poslednji, ali odbacuju da je V1 preduslov za ostale veštine. Hijerarhija iz ovih podataka je zato „redosled vidljivosti na testu“, a ne nužno redosled učenja.

## 5. Zaključak i sledeći koraci

Postupak DINA → IITA nad posteriorom, bez ∅ i svih 8, daje razgranat prostor znanja nad veštinama. Uz pretpostavku da je V7 osnova, prostor ima 29 stanja, najbolji fit i sva stanja osim ∅ su merljiva. FrcSub, međutim, o redosledu veština govori malo: od 56 mogućih preduslova podaci sigurno potvrđuju jedan, a odbacuju 12.

Za dalje vidim dva puta:

1. **Prihvatiti nesavršenost podataka.** Koristi se prostor dobijen iz podataka (IITA + V7 osnova), uz jasno navedena ograničenja iz odeljka 4. Hijerarhija se predstavlja kao „redosled vidljiv na ovom testu“, ne kao redosled učenja.
2. **Izgraditi ekspertski graf, pa ga uporediti sa podacima.** Hijerarhija se zadaje iz logike domena (šta se u školi uči pre čega). Zatim se svaka strelica proverava na podacima: ako je podaci odbacuju, pretpostavka se odbija; ako je podržavaju ili ćute, zadržava se.

Uz oba puta korisno je još:

- **Simulacija:** učenici generisani iz hijerarhije u kojoj se V1 uči rano, preko iste Q-matrice. Ako i tada V1 ispadne poslednji, to dokazuje da je reč o artefaktu testa.
- **Isti postupak na druga dva dataseta** (oduzimanje i verovatnoća), gde veštine možda imaju više zadataka i manje se preklapaju.

Za digitalne blizance ovo ograničenje ne smeta, jer se odgovori simuliraju iz stanja. Ograničenje se tiče poređenja sa realnim podacima, gde test razlikuje samo 12 grupa stanja.
