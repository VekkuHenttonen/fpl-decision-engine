"""Virallisen FPL API:n datanhaku, ylikirjoitukset ja myyntihinta-/FT-päättely."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import requests

from src.models import (
    Event,
    Fixture,
    OverrideConfig,
    Player,
    SquadPlayer,
    Team,
    TransferRecord,
)

FPL_API_BASE = "https://fantasy.premierleague.com/api"
MAX_FREE_TRANSFERS = 5


@dataclass(frozen=True)
class BootstrapData:
    """Jäsennetty `bootstrap-static/`-vastaus."""

    players: dict[int, Player]
    teams: dict[int, Team]
    events: list[Event]
    element_types: list[dict[str, Any]]
    current_gw: int
    next_gw: int


@dataclass(frozen=True)
class EntryPicksData:
    """Jäsennetty `entry/{team_id}/event/{gw}/picks/`-vastaus."""

    picks: list[dict[str, Any]]
    bank: int
    team_value: int
    active_chip: Optional[str]


def _safe_float(value: Any, default: float = 0.0) -> float:
    """Muuntaa API:n merkkijono- tai lukuarvon turvallisesti liukuluvuksi."""
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    """Muuntaa API:n arvon turvallisesti kokonaisluvuksi."""
    if value is None or value == "":
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def calculate_selling_price(purchase_price: int, now_cost: int) -> int:
    """Laskee FPL:n myyntihinnan (kymmenesosamiljoonina) 50 % voittosäännöllä.

    Jos pelaajan hinta on laskenut tai pysynyt samana, myyntihinta on `now_cost`.
    Jos hinta on noussut, myyntihintaan lisätään puolet hinnannoususta alaspäin pyöristettynä.
    Esim. ostohinta 60 (£6.0m), nykyhinta 63 (£6.3m) -> myyntihinta 61 (£6.1m).
    """
    if now_cost <= purchase_price:
        return now_cost
    profit = now_cost - purchase_price
    return purchase_price + (profit // 2)


def _normalize_price_to_tenths(raw_price: Any) -> int:
    """Normalisoi konfiguraation hinnan kymmenesosamiljooniksi.

    Tukee sekä miljoonamuotoa (esim. 7.5 -> 75) että FPL API:n kymmenesosamuotoa (75 -> 75).
    """
    val = float(raw_price)
    if val <= 0:
        raise ValueError(f"Myyntihinnan täytyy olla positiivinen, saatiin: {raw_price}")
    if val < 30.0:
        return int(round(val * 10))
    return int(round(val))


def load_overrides(path: Path | str) -> OverrideConfig:
    """Lataa valinnaisen `my_team_overrides.json`-konfiguraation."""
    file_path = Path(path)
    if not file_path.exists():
        return OverrideConfig()

    with file_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    if not isinstance(raw, dict):
        raise ValueError(f"Ylikirjoitustiedoston täytyy olla JSON-objekti: {file_path}")

    team_id_raw = raw.get("team_id")
    team_id = int(team_id_raw) if team_id_raw is not None else None

    ft_raw = raw.get("free_transfers")
    free_transfers: Optional[int] = None
    if ft_raw is not None:
        free_transfers = int(ft_raw)
        if not (1 <= free_transfers <= MAX_FREE_TRANSFERS):
            raise ValueError(
                f"free_transfers täytyy olla välillä 1–{MAX_FREE_TRANSFERS}, saatiin: {free_transfers}"
            )

    selling_prices: dict[int, int] = {}
    raw_prices = raw.get("selling_prices") or {}
    if not isinstance(raw_prices, dict):
        raise ValueError("selling_prices täytyy olla sanakirja {element_id: price}")
    for key, value in raw_prices.items():
        if value is None:
            continue
        selling_prices[int(key)] = _normalize_price_to_tenths(value)

    return OverrideConfig(
        team_id=team_id,
        free_transfers=free_transfers,
        selling_prices=selling_prices,
    )


def infer_squad_selling_prices(
    squad_ids: list[int],
    players: dict[int, Player],
    transfers: list[TransferRecord],
    override_selling_prices: Optional[dict[int, int]] = None,
) -> dict[int, tuple[int, int]]:
    """Päättelee jokaisen joukkueen pelaajan (ostohinta, myyntihinta) -parin.

    1. Jos pelaaja löytyy siirtohistoriasta (`element_in`), käytetään viimeisimmän
       hankinnan `element_in_cost`-arvoa ostohintana.
    2. Muuten pelaajan oletetaan olleen joukkueessa GW1:stä alkaen, jolloin
       ostohinta arvioidaan kaavalla `now_cost - cost_change_start`.
    3. Lopuksi mahdolliset `override_selling_prices`-arvot ylikirjoittavat myyntihinnan.
    """
    overrides = override_selling_prices or {}

    # Etsi kunkin pelaajan viimeisin ostohetki (event, time)
    latest_buy: dict[int, TransferRecord] = {}
    for tr in sorted(transfers, key=lambda t: (t.event, t.time)):
        latest_buy[tr.element_in] = tr

    result: dict[int, tuple[int, int]] = {}
    for pid in squad_ids:
        player = players[pid]
        if pid in latest_buy:
            purchase_price = latest_buy[pid].element_in_cost
        else:
            purchase_price = max(35, player.now_cost - player.cost_change_start)

        selling_price = calculate_selling_price(purchase_price, player.now_cost)
        if pid in overrides:
            selling_price = overrides[pid]

        result[pid] = (purchase_price, selling_price)
    return result


def infer_free_transfers(
    transfers: list[TransferRecord],
    current_gw: int,
    chips_by_gw: Optional[dict[int, str]] = None,
    event_transfers_by_gw: Optional[dict[int, int]] = None,
) -> int:
    """Päättelee tulevan kierroksen vapaiden siirtojen määrän (1–5).

    Käy pelikierrokset läpi 2..current_gw. Noudattaa FPL:n 2024/25+ sääntöä:
    - Enintään 5 vapaata siirtoa pankissa.
    - Wildcard ja Free Hit säilyttävät pankitetut vapaat siirrot (eivät nollaa 1:een,
      eivätkä kuluta tai kerrytä lisäsiirtoa ko. kierrokselta).
    """
    if current_gw <= 0:
        return 1

    chips = chips_by_gw or {}
    transfers_per_gw: dict[int, int] = {}
    if event_transfers_by_gw is not None:
        transfers_per_gw.update(event_transfers_by_gw)
    else:
        for tr in transfers:
            transfers_per_gw[tr.event] = transfers_per_gw.get(tr.event, 0) + 1

    # GW1:n jälkeen GW2:lle tullaan yhdellä vapaalla siirrolla
    ft = 1
    for gw in range(2, current_gw + 1):
        chip = (chips.get(gw) or "").lower()
        if chip in {"wildcard", "freehit"}:
            # Pankitetut FT:t säilyvät, ei kerrytetä uutta kyseiseltä kierrokselta
            continue
        made = transfers_per_gw.get(gw, 0)
        remaining = max(0, ft - made)
        ft = min(MAX_FREE_TRANSFERS, remaining + 1)

    return max(1, min(MAX_FREE_TRANSFERS, ft))


def parse_bootstrap_static(raw: dict[str, Any]) -> BootstrapData:
    """Jäsentää raakan `bootstrap-static/` JSON-datan tietomalleiksi."""
    teams = {
        int(t["id"]): Team(
            id=int(t["id"]),
            name=str(t["name"]),
            short_name=str(t["short_name"]),
        )
        for t in raw.get("teams", [])
    }

    events = [
        Event(
            id=int(e["id"]),
            name=str(e.get("name", f"Gameweek {e['id']}")),
            is_current=bool(e.get("is_current", False)),
            is_next=bool(e.get("is_next", False)),
            finished=bool(e.get("finished", False)),
            deadline_time=str(e.get("deadline_time") or ""),
        )
        for e in raw.get("events", [])
    ]

    current_event = next((e for e in events if e.is_current), None)
    next_event = next((e for e in events if e.is_next), None)

    if current_event is not None:
        current_gw = current_event.id
    else:
        finished_events = [e.id for e in events if e.finished]
        current_gw = max(finished_events) if finished_events else 1

    if next_event is not None:
        next_gw = next_event.id
    else:
        next_gw = min(len(events) or 38, current_gw + 1)

    players: dict[int, Player] = {}
    for el in raw.get("elements", []):
        chance_raw = el.get("chance_of_playing_next_round")
        chance = int(chance_raw) if chance_raw is not None else None
        pid = int(el["id"])
        players[pid] = Player(
            id=pid,
            web_name=str(el["web_name"]),
            team=int(el["team"]),
            element_type=int(el["element_type"]),
            now_cost=_safe_int(el.get("now_cost")),
            cost_change_start=_safe_int(el.get("cost_change_start")),
            selected_by_percent=_safe_float(el.get("selected_by_percent")),
            status=str(el.get("status") or "a"),
            chance_of_playing_next_round=chance,
            news=str(el.get("news") or ""),
            minutes=_safe_int(el.get("minutes")),
            starts=_safe_int(el.get("starts")),
            expected_goals=_safe_float(el.get("expected_goals")),
            expected_assists=_safe_float(el.get("expected_assists")),
            expected_goals_conceded=_safe_float(el.get("expected_goals_conceded")),
            ep_next=_safe_float(el.get("ep_next")),
            saves=_safe_int(el.get("saves")),
        )

    return BootstrapData(
        players=players,
        teams=teams,
        events=events,
        element_types=list(raw.get("element_types", [])),
        current_gw=current_gw,
        next_gw=next_gw,
    )


def parse_fixtures(raw: list[dict[str, Any]]) -> list[Fixture]:
    """Jäsentää raakan `fixtures/` JSON-listan `Fixture`-olioiksi."""
    fixtures: list[Fixture] = []
    for item in raw:
        ev = item.get("event")
        fixtures.append(
            Fixture(
                id=int(item["id"]),
                event=int(ev) if ev is not None else None,
                team_h=int(item["team_h"]),
                team_a=int(item["team_a"]),
                team_h_difficulty=_safe_int(item.get("team_h_difficulty"), 3),
                team_a_difficulty=_safe_int(item.get("team_a_difficulty"), 3),
                finished=bool(item.get("finished", False)),
            )
        )
    return fixtures


def build_squad(
    picks_data: EntryPicksData,
    players: dict[int, Player],
    transfers: list[TransferRecord],
    override_selling_prices: Optional[dict[int, int]] = None,
) -> list[SquadPlayer]:
    """Rakentaa 15 pelaajan `SquadPlayer`-listan myyntihintoineen."""
    squad_ids = [int(p["element"]) for p in picks_data.picks]
    prices = infer_squad_selling_prices(
        squad_ids=squad_ids,
        players=players,
        transfers=transfers,
        override_selling_prices=override_selling_prices,
    )

    squad: list[SquadPlayer] = []
    for pick in sorted(picks_data.picks, key=lambda p: int(p["position"])):
        pid = int(pick["element"])
        purchase_price, selling_price = prices[pid]
        squad.append(
            SquadPlayer(
                player=players[pid],
                selling_price=selling_price,
                purchase_price=purchase_price,
                position_index=int(pick["position"]),
                is_captain=bool(pick.get("is_captain", False)),
                is_vice_captain=bool(pick.get("is_vice_captain", False)),
            )
        )
    return squad


class FPLApiClient:
    """Kevyt HTTP-asiakas virallisen FPL API:n hakuihin."""

    def __init__(
        self,
        base_url: str = FPL_API_BASE,
        timeout: int = 20,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = session or requests.Session()
        self.session.headers.setdefault(
            "User-Agent",
            "FPL-Decision-Engine/1.0 (+https://fantasy.premierleague.com)",
        )

    def _get_json(self, endpoint: str) -> Any:
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        response = self.session.get(url, timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def fetch_bootstrap_static(self) -> BootstrapData:
        """Hakee ja jäsentää `bootstrap-static/`-päätepisteen."""
        raw = self._get_json("bootstrap-static/")
        return parse_bootstrap_static(raw)

    def fetch_fixtures(self) -> list[Fixture]:
        """Hakee ja jäsentää `fixtures/`-päätepisteen."""
        raw = self._get_json("fixtures/")
        return parse_fixtures(raw)

    def fetch_entry_picks(self, team_id: int, gw: int) -> EntryPicksData:
        """Hakee managerin 15 pelaajan joukkueen, pankin ja arvon kierrokselta `gw`."""
        raw = self._get_json(f"entry/{team_id}/event/{gw}/picks/")
        history = raw.get("entry_history") or {}
        return EntryPicksData(
            picks=list(raw.get("picks", [])),
            bank=_safe_int(history.get("bank")),
            team_value=_safe_int(history.get("value")),
            active_chip=raw.get("active_chip"),
        )

    def fetch_entry_transfers(self, team_id: int) -> list[TransferRecord]:
        """Hakee managerin siirtohistorian myyntihintojen ja FT-määrän päättelyä varten."""
        raw = self._get_json(f"entry/{team_id}/transfers/")
        return [
            TransferRecord(
                element_in=int(item["element_in"]),
                element_in_cost=_safe_int(item.get("element_in_cost")),
                element_out=int(item["element_out"]),
                element_out_cost=_safe_int(item.get("element_out_cost")),
                event=int(item["event"]),
                time=str(item.get("time") or ""),
            )
            for item in raw
        ]

    def fetch_entry_history_optional(
        self, team_id: int
    ) -> tuple[dict[int, str], dict[int, int]]:
        """Hakee valinnaisesti pelatut chipit ja kierroskohtaiset siirtomäärät FT-päättelyn tueksi."""
        try:
            raw = self._get_json(f"entry/{team_id}/history/")
        except requests.RequestException:
            return {}, {}

        chips_by_gw = {
            int(c["event"]): str(c["name"])
            for c in raw.get("chips", [])
            if c.get("event") is not None and c.get("name")
        }
        event_transfers_by_gw = {
            int(row["event"]): _safe_int(row.get("event_transfers"))
            for row in raw.get("current", [])
            if row.get("event") is not None
        }
        return chips_by_gw, event_transfers_by_gw

    def fetch_entry_summary_optional(self, team_id: int) -> tuple[str, str]:
        """Hakee valinnaisesti joukkueen ja managerin nimen tulosteen varmistukseksi."""
        try:
            raw = self._get_json(f"entry/{team_id}/")
        except requests.RequestException:
            return "", ""

        team_name = str(raw.get("name") or "")
        first = str(raw.get("player_first_name") or "").strip()
        last = str(raw.get("player_last_name") or "").strip()
        manager_name = f"{first} {last}".strip()
        return team_name, manager_name

