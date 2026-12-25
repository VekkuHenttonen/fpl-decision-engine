"""Tietomallit (dataclasses) FPL-päätöksentekomoottorille."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

POSITION_NAMES: dict[int, str] = {
    1: "GKP",
    2: "DEF",
    3: "MID",
    4: "FWD",
}


@dataclass(frozen=True)
class Team:
    """Valioliiga-joukkue bootstrap-static-datasta."""

    id: int
    name: str
    short_name: str


@dataclass(frozen=True)
class Event:
    """FPL-pelikierros (Gameweek)."""

    id: int
    name: str
    is_current: bool
    is_next: bool
    finished: bool
    deadline_time: str = ""


@dataclass(frozen=True)
class Fixture:
    """Yksittäinen Valioliiga-ottelu."""

    id: int
    event: Optional[int]
    team_h: int
    team_a: int
    team_h_difficulty: int
    team_a_difficulty: int
    finished: bool


@dataclass(frozen=True)
class Player:
    """Pelaajan perustiedot ja kauden tilastot.

    Hinnat (`now_cost`, `cost_change_start`) tallennetaan kokonaislukuina
    kymmenesosamiljoonina (esim. 75 = £7.5m) tarkan budjettilaskennan vuoksi.
    """

    id: int
    web_name: str
    team: int
    element_type: int
    now_cost: int
    cost_change_start: int
    selected_by_percent: float
    status: str
    chance_of_playing_next_round: Optional[int]
    news: str
    minutes: int
    starts: int
    expected_goals: float
    expected_assists: float
    expected_goals_conceded: float
    ep_next: float
    saves: int = 0

    @property
    def position_short(self) -> str:
        """Pelipaikan kolmikirjaiminen lyhenne (GKP/DEF/MID/FWD)."""
        return POSITION_NAMES.get(self.element_type, "UNK")

    @property
    def price_m(self) -> float:
        """Nykyhinta miljoonina puntina."""
        return round(self.now_cost / 10.0, 1)


@dataclass(frozen=True)
class SquadPlayer:
    """Oman 15 pelaajan joukkueen pelaajapaikka myyntihintoineen."""

    player: Player
    selling_price: int
    purchase_price: int
    position_index: int
    is_captain: bool = False
    is_vice_captain: bool = False

    @property
    def selling_price_m(self) -> float:
        return round(self.selling_price / 10.0, 1)


@dataclass(frozen=True)
class TransferRecord:
    """Yksittäinen toteutunut siirto pelaajan siirtohistoriasta."""

    element_in: int
    element_in_cost: int
    element_out: int
    element_out_cost: int
    event: int
    time: str = ""


@dataclass
class OverrideConfig:
    """Käyttäjän valinnaiset ylikirjoitukset (`config/my_team_overrides.json`)."""

    team_id: Optional[int] = None
    free_transfers: Optional[int] = None
    # {element_id: selling_price_in_tenths}
    selling_prices: dict[int, int] = field(default_factory=dict)


@dataclass(frozen=True)
class PlayerProjection:
    """Pelaajan 5 kierroksen xP-ennuste ja ottelutiedot."""

    player_id: int
    gw_xp: dict[int, float]
    gw_attack_xp: dict[int, float]
    gw_cs_xp: dict[int, float]
    gw_fixture_count: dict[int, int]
    gw_fixture_labels: dict[int, list[str]]
    weighted_xp_5gw: float


@dataclass(frozen=True)
class LineupResult:
    """Optimoidun avauskokoonpanon ja penkin tulos yhdelle kierrokselle."""

    gw: int
    starters: list[Player]
    bench_order: list[Player]
    captain: Player
    vice_captain: Player
    xi_xp: float
    total_xp: float
    formation: str


@dataclass(frozen=True)
class TransferOption1FT:
    """Yhden siirron (1 FT) arvioitu vaihtoehto."""

    out_player: Player
    in_player: Player
    selling_price: int
    buy_price: int
    cost_diff: float
    net_ev_5gw: float
    gw1_delta: float


@dataclass(frozen=True)
class TransferOption2:
    """Kahden siirron / -4-osuman arvioitu vaihtoehto."""

    out_players: tuple[Player, Player]
    in_players: tuple[Player, Player]
    hit_cost: float
    net_ev_5gw: float
    payback_gws: Optional[float]
    cost_diff: float


@dataclass(frozen=True)
class CaptainOption:
    """Kapteeniehdokkaan pisteytys seuraavalle kierrokselle."""

    player: Player
    xp_gw1: float
    ceiling_score: float
    ownership: float
    tag: str
