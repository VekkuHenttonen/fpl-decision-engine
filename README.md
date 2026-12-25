# FPL-päätöksentekomoottori (Vaihe 1: MVP)

Deterministinen Python-pohjainen data- ja laskentamoottori Fantasy Premier League (FPL) -suunnitteluun. Moottori hakee virallisen FPL API:n datan, laskee 5 kierroksen odotetut pisteet (`xP`), optimoi avauskokoonpanon, vertailee yhden ja kahden siirron (-4) vaihtoehdot sekä kapteeniehdokkaat, ja kirjoittaa lopuksi tiiviin `output/gameweek_brief.json`-tiivistelmän laadullista AI-analyysia varten.

## Projektirakenne

```text
.
├── config/
│   └── my_team_overrides.json   # Valinnaiset ylikirjoitukset (team_id, free_transfers, selling_prices)
├── output/
│   └── gameweek_brief.json      # Generoitu tiivistelmä AI Studiolle / Geminille
├── src/
│   ├── __init__.py
│   ├── models.py                # Dataclass-tietomallit
│   ├── api.py                   # Virallisen FPL API:n haku, myyntihinta- ja FT-päättely
│   ├── xp_model.py              # Kevyt 5 kierroksen ottelukohtainen xP-ennustemalli
│   ├── optimizer.py             # Avauskokoonpanon, siirtojen ja kapteenin optimointi
│   └── main.py                  # Komentorivikäyttöliittymä ja JSON-ulostulo
├── tests/
│   └── test_engine.py           # Yksikkötestit optimoinnille, säännöille ja xP-mallille
├── requirements.txt
└── README.md
```

## Asennus

```bash
pip install -r requirements.txt
```

## Käyttö

Aja komentoriviltä omalla FPL-joukkueen tunnisteella (`TEAM_ID`):

```bash
python -m src.main --team-id <TEAM_ID>
```

### Valinnaiset parametrit

- `--team-id <INT>`: FPL-joukkueen ID (ylikirjoittaa `config/my_team_overrides.json`-tiedoston `team_id`-arvon).
- `--overrides <PATH>`: Polku ylikirjoitustiedostoon (oletus: `config/my_team_overrides.json`).
- `--output <PATH>`: Polku tulostiedostolle (oletus: `output/gameweek_brief.json`).
- `--roll-threshold <FLOAT>`: Rollauksen xP-kynnysarvo 1 FT -siirrolle (oletus: `1.2`).
- `--free-transfers <INT>`: Kertaluonteinen vapaiden siirtojen (1–5) ylikirjoitus komentoriviltä.
- `--only-before-deadline-hours <FLOAT>`: Ajaa laskennan vain, jos tulevan kierroksen deadlineen on enintään `N` tuntia (käytetään ajastetussa ajossa).
- `--skip-existing-gw`: Ohittaa ajon, jos `output/gameweek_brief.json` sisältää jo tulevan kierroksen tiivistelmän.
- `--summary-md <PATH>`: Kirjoittaa tiiviin Markdown-yhteenvedon annettuun polkuun (esim. `$GITHUB_STEP_SUMMARY`).

### Ylikirjoitustiedosto (`config/my_team_overrides.json`)

Julkinen FPL API ei paljasta varmasti tulevan kierroksen vapaita siirtoja eikä aina kaikkia alkuperäisiä ostohintoja. Voit tarvittaessa antaa poikkeukset tiedostossa `config/my_team_overrides.json`:

```json
{
  "team_id": 2818541,
  "free_transfers": 2,
  "selling_prices": {
    "351": 14.8,
    "328": 12.7
  }
}
```

- `selling_prices`-kentässä avain on pelaajan FPL `element_id` ja arvo myyntihinta miljoonina puntina (esim. `14.8` = £14.8m; myös kymmenesosamuoto kuten `148` tunnistetaan automaattisesti).
- Jos `free_transfers` on `null`, moottori päättelee vapaat siirrot siirtohistorian perusteella (huomioiden 1–5 FT:n pankitussäännön).

## Automaattinen ajastus (GitHub Actions)

Projekti sisältää valmiin työnkulun `.github/workflows/fpl_brief.yml`, joka:
1. Tarkistaa päivittäin klo **12:00 UTC** (klo 14:00 talviaika / 15:00 kesäaika Suomessa), onko seuraavaan FPL-deadlineen enintään **25 tuntia**.
2. Ajaa automaattisesti yksikkötestit ja generoi `output/gameweek_brief.json`-tiivistelmän täsmälleen kerran jokaiselle kierrokselle (sekä viikonloppu- että arkikierrokset).
3. Tallentaa tuloksen suoraan repoon (`output/gameweek_brief.json`), lataa sen ladattavaksi artifactiksi ja tulostaa luettavan yhteenvedon suoraan GitHub Actions -ajon sivulle.
4. On ajettavissa milloin tahansa myös käsin GitHubin **Actions -> FPL Gameweek Brief -> Run workflow** -painikkeella.

### Käyttöönotto GitHubissa

1. Luo uusi (julkinen tai yksityinen) repositorio GitHubissa ja puske tämä projekti sinne.
2. Varmista repositorion asetuksista: **Settings -> Actions -> General -> Workflow permissions -> Read and write permissions** (sallii `output/gameweek_brief.json`-tiedoston automaattisen päivittämisen).
3. Testaa heti käsin välilehdeltä **Actions -> FPL Gameweek Brief -> Run workflow**.

## Mallin ja optimoinnin periaatteet

1. **5 kierroksen xP-malli (`src/xp_model.py`):**
   - Laskee jokaiselle pelaajalle ottelukohtaisen xP:n seuraaville 5 kierrokselle huomioiden BGW:t (`0.0` p) ja DGW:t (otteluiden summa).
   - Yhdistää odotetut minuutit (pelikunto + kauden minuutit), hyökkäyspisteet (`xG/90` ja `xA/90` skaalattuna vastustajan `xGC`-vahvuudella ja koti/vieras-kertoimella) sekä Poisson-pohjaisen nollapelitodennäköisyyden $P(\text{CS}) = e^{-\lambda}$.
   - Painottaa horisonttia painoilla `[1.0, 0.95, 0.90, 0.85, 0.80]`.
2. **Optimointi (`src/optimizer.py`):**
   - `solve_starting_xi`: valitsee tasan 11 pelaajan laillisen avauksen (1 GKP, 3–5 DEF, 2–5 MID, 1–3 FWD), maksimoi kierroksen xP:n ja järjestää penkin (varamaalivahti + kenttäpelaajat xP-järjestyksessä).
   - **1 FT:** vertailee lailliset 1 pelaajan vaihdot (sama pelipaikka, max 3 pelaajaa/joukkue, `selling_price + bank >= buy_price`) koko avauskokoonpanon 5 kierroksen painotetun xP-muutoksen kautta. Jos paras jää alle `1.2` xP:n, suositellaan `ROLL`.
   - **2 siirtoa / -4:** etsii parhaat 2 pelaajan yhdistelmät sallien budjetin siirtämisen pelipaikkojen välillä pelipaikkakiintiöt säilyttäen, vähentää osuman hinnan (`4.0` jos `FT == 1`, `0.0` jos `FT >= 2`) ja laskee takaisinmaksuajan kierroksina (`payback_gws`).
   - **Kapteeni:** listaa kärkiehdokkaat (`xp_gw1`, `ceiling_score`, `ownership`) ja merkitsee matemaattisen ykkösen (`safe_ev`) sekä parhaan differential-vaihtoehdon (`differential`).

## Testien ajaminen

```bash
pytest -v
```
