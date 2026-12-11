# Digitalni blizanci studenata: dnevnik projekta

Dec 2, 2026 · @Marko

## O projektu

**SOTIS · Projekat 2.** Digitalni blizanac studenta je neuronska mreža koja rešava test kao student sa zadatim, nesavršenim znanjem.

## Nedelja 0 · Pregled literature

Urađen je pregled literature o teoriji prostora znanja, modelima šuma u odgovorima (BLIM) i simuliranim učenicima. Istražena su tri načina gradnje prostora znanja: od eksperata, preko veština i iz podataka. Prvi predlog je bio sopstveni domen veština, ali je dogovoreno da se uzme prostor znanja iz literature, uz pravi dataset za poređenje.

Dokument: `Pregled literature – Digitalni blizanci studenata.pdf`

## Nedelja 1 · Izbor FrcSub-a

Kao polazni domen izabran je FrcSub, Tatsuokin test oduzimanja razlomaka sa Q-matricom veština i odgovorima pravih učenika. Opisani su poreklo podataka, ključni radovi i osnovne statistike. Uočeno je da je test neravnomeran: jedna veština se traži u skoro svim zadacima, a neke samo u par njih.

Notebook: `01_frcsub_overview.ipynb` · Dokument: `FrcSub: prostor znanja i dataset za digitalne blizance.pdf`

## Nedelja 2 · Prvi prostor znanja nad zadacima

Iz Q-matrice je izveden prvi prostor znanja, u kom su stanja skupovi zadataka koje učenik može da reši, i nacrtan je njegov Haseov dijagram. Na podacima je fitovan DINA model i postavljen plan poređenja blizanaca sa realnim učenicima. Pokazalo se da ovakav prostor ne govori ništa o preduslovima među veštinama, pa je sledeći korak bio prostor nad veštinama.

Notebook: `02_frcsub_knowledge_states.ipynb`

## Nedelja 3 · Prostor nad veštinama iz podataka

Preduslovi među veštinama traženi su iz odgovora učenika: DINA model procenjuje koje veštine učenik ima, a IITA iz toga izvodi graf preduslova. Isprobano je više varijanti, od kojih je najsmisleniji bio hibrid sa oduzimanjem brojilaca kao osnovnom veštinom. Analiza je pokazala da FrcSub test slabo razdvaja veštine, pa podaci malo govore o stvarnom redosledu učenja.

Notebook: `03_frcsub_skill_space.ipynb` · Dokument: `Hijerarhija veština za FrcSub: postupak, dileme i ograničenja.pdf`

## Nedelja 4 · Ekspertski prostor znanja

Prostor znanja je izgrađen ekspertski, na osnovu literature o učenju razlomaka i tipičnim greškama učenika. Za svaku veštinu definisani su preduslovi, primeri i karakteristične greške, a stanja i putanje učenja generisani su automatski. Napravljeni su katalog grešaka i plan za generisanje dataseta, treniranje blizanaca i evaluaciju.

Notebook: `04_frcsub_expert_knowledge_space.ipynb` · Dokument: `Ekspertski_prostor_znanja.pdf`

## Nedelja 5 · Generator zadataka i dataset blizanaca

Napravljen je generator zadataka i dataset odgovora simuliranih učenika za svih 26 stanja ekspertskog prostora. Zadaci nastaju iz 18 familija (15 tipova zadataka iz FrcSub testa i 3 dopunske, tako da je svaki prelaz u grafu znanja vidljiv i da se svih 26 stanja razlikuje), a tačan odgovor, Q-red i odgovor učenika računa rešavač sa pravilima, korak po korak, uz katalog od 15 tipičnih grešaka iz literature. Dataset ima 3324 zadatka (3272 iz familija, 32 dijagnostička i 20 originalnih FrcSub), 5200 učenika (200 po stanju) i 540 800 odgovora, svaki sa tragom rešavanja. Veština V3 obuhvata i sređivanje nepravog razlomljenog dela mešovitog broja (2 3/2 → 3 1/2), kao u FrcSub definiciji, pa i familije iz FrcSub zadataka sa takvim brojevima traže V3. Sve provere prolaze: svaki od 47 prelaza u grafu znanja vidljiv je u zadacima, svih 26 stanja se razlikuje po odgovorima, a IITA nad dijagnostičkim testom vraća tačno Haseov dijagram ekspertskog prostora.

Izveštaj prikazuje familije zadataka, rad rešavača korak po korak za učenike iz ekspertskog dokumenta, katalog grešaka, odgovore svih 26 stanja na isti zadatak, testove pojedinačnih učenika, dijagnostički test i statistike dataseta. Opisan je i format čuvanja podataka: tri povezane tabele (zadaci, učenici, odgovori) i šta se od toga daje neuronskoj mreži kao ulaz i izlaz. Uz dataset je napravljen i HTML pregled u kome se za svako stanje vide zadaci, odgovori i trag rešavanja.

Kod: `src/twins/` · Notebookovi: `05_frcsub_dataset_build.ipynb`, `06_frcsub_dataset_showcase.ipynb` · Dataset: `datasets/frcsub_v1/` · Dokument: `Generator_zadataka_i_dataset_blizanaca.pdf`

## Nedelja 6 · Prvi neuronski blizanac (transformer)

Napravljena je prva neuronska mreža blizanaca: mali decoder-only transformer (oko 0,8 miliona parametara), napisan od nule u PyTorch-u. Jedna mreža glumi učenika iz bilo kog od 26 stanja: dobija stanje znanja (8 bitova) i zadatak, a piše trag rešavanja, odnosno međurezultate i konačan odgovor, kao učenik. Mreža ne dobija greške koje je učenik izabrao, nego sama uči koje greške prave učenici iz datog stanja, pa uzorkovanjem isto stanje može da da različite greške.

Na zadacima koje nikad nije videla mreža je tačna ili netačna isto kao generator u 93% slučajeva, a njen odgovor je jedan od mogućih odgovora za dato stanje u 86%. Na originalnih 20 FrcSub zadataka rezultati su slični. Najslabija je aritmetika sa većim brojevima (zajednički imenilac, množenje), pa su najslabija stanja sa najviše veština. Dijagnostički test ima vrste zadataka kojih nema u treningu, pa je provera preko njega za sada slabija.

Na osnovu analize grešaka prve mreže napravljena je druga verzija dataseta i mreže. Zajednički imenilac je ograničen na opseg kakav imaju originalni FrcSub zadaci, jer su preveliki brojevi otežavali učenje računa. Dodati su trening zadaci istih vrsta kao u dijagnostičkom testu, da mreža uči i njih, dok sam dijagnostički test ostaje neviđen. Teži zadaci se više vežbaju, a stanja kojima je potreban složeniji račun dobila su više učenika. Model se sada bira po tome koliko često ceo trag rešavanja odgovara nekom mogućem tragu za dato stanje. Rezultati druge verzije prikazani su u istom notebooku.

Kod: `src/twins/nn/`, `scripts/train_twin.py`, `scripts/build_dataset.py` · Notebook: `07_twin_transformer.ipynb` · Dataset: `datasets/frcsub_v2/` · Modeli: `models/frcsub_v1_transformer/`, `models/frcsub_v2_transformer/`

## Sledeći koraci

1. Poređenje sa GRU mrežom i raspodela grešaka koje blizanci daju uzorkovanjem, po stanju.
2. Provera blizanaca preko dijagnostičkog testa i IITA.
3. Šum i neviđena stanja, zatim poređenje sa realnim FrcSub podacima.
4. Isti postupak na druga dva domena (oduzimanje celih brojeva, verovatnoća).
