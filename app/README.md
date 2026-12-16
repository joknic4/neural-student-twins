# Digitalni blizanci učenika: web aplikacija

Aplikacija prikazuje graf 26 stanja znanja iz oduzimanja razlomaka i dozvoljava da se istraže stanja i veštine. Na ekranu Simulacija izabrano stanje rešava zadatak pomoću istrenirane neuronske mreže (`models/frcsub_v2_transformer`): prikazuje se pet učenika iz istog stanja, njihov postupak korak po korak i greške koje prave.

![Ekran Simulacija](screenshot.png)

## Preduslovi

- Python 3.12 sa paketima iz `requirements.txt` (`pip install -r requirements.txt`)
- istreniran model u `models/frcsub_v2_transformer/` (bez njega server ne startuje i javlja koji fajl nedostaje)
- Node.js 22.22+, 24.15+ ili 26+ i npm (samo za izradu interfejsa)

Prvi put, u folderu `app/web`:

```bash
npm install
```

## Pokretanje za razvoj

Dva terminala, oba iz korena repozitorijuma:

```bash
uvicorn app.api.main:app --reload --port 8000
```

```bash
cd app/web && npx ng serve
```

Aplikacija je na http://localhost:4200, a zahtevi ka `/api` idu na server na portu 8000 (`proxy.conf.json`).

## Pokretanje jednom komandom

```bash
cd app/web && npx ng build && cd ../..
uvicorn app.api.main:app --port 8000
```

Aplikacija je na http://localhost:8000. Server tada služi i interfejs, pa osvežavanje stranice radi na svakoj ruti.

## Testovi

```bash
pytest tests/test_api.py
cd app/web && npx ng test --watch=false
```

## Mapa foldera

```
app/
├── api/
│   ├── main.py            rute i serviranje izgrađenog interfejsa
│   ├── schemas.py         oblik zahteva i odgovora
│   └── twin_service.py    učitavanje modela, simulacija, plava stanja, objašnjenje koraka
└── web/src/
    ├── styles/            boje i font na jednom mestu
    └── app/
        ├── core/          stanje aplikacije, poziv API-ja, svi tekstovi interfejsa
        ├── graph/         graf: raspored čvorova i pravila bojenja
        ├── shared/        prikaz izraza sa razlomcima
        └── pages/         Početna, Stanja, Veštine, Simulacija
```
