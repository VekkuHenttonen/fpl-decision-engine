"""Kevyt 5 kierroksen ottelukohtainen xP-ennustemalli FPL-pelaajille."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from src.models import Fixture, Player, PlayerProjection, Team

HORIZON_WEIGHTS: tuple[float, ...] = (1.0, 0.95, 0.90, 0.85, 0.80)

GOAL_POINTS_BY_POS: dict[int, float] = {
    1: 6.0,  # GKP
    2: 6.0,  # DEF
    3: 5.0,  # MID
    4: 4.0,  # FWD
}
ASSIST_POINTS: float = 3.0

CLEAN_SHEET_POINTS_BY_POS: dict[int, float] = {
    1: 4.0,  # GKP
    2: 4.0,  # DEF
    3: 1.0,  # MID
    4: 0.0,  # FWD
}

HOME_ATTACK_FACTOR: float = 1.06
AWAY_ATTACK_FACTOR: float = 0.94
HOME_CONCEDE_FACTOR: float = 0.92
AWAY_CONCEDE_FACTOR: float = 1.08

MIN_MINUTES_FULL_TRUST: float = 270.0  # 3 täyttä ottelua ennen per-90-luottoa


@dataclass(frozen=True)
class TeamStrength:
    """Joukkueen arvioitu hyökkäys- ja puolustusvahvuus (xG ja xGC / ottelu)."""

    team_id: int
    matches_played: int
    xg_per_match: float
    xgc_per_match: float


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def compute_team_strengths(
    players: dict[int, Player],
    teams: dict[int, Team],
    fixtures: Sequence[Fixture],
) -> tuple[dict[int, TeamStrength], float, float]:
    """Laskee joukkuekohtaiset xG- ja xGC-keskiarvot sekä sarjan keskiarvot.

    Hyödyntää päättyneitä otteluita ottelumäärän laskentaan ja pelaajien
    kumulatiivista xG / xGC -dataa (bootstrap-static ei aina täytä joukkueen
    `played`- tai `strength`-kenttiä kauden aikana).
    """
    matches_by_team: dict[int, int] = {tid: 0 for tid in teams}
    for fx in fixtures:
        if fx.finished:
            if fx.team_h in matches_by_team:
                matches_by_team[fx.team_h] += 1
            if fx.team_a in matches_by_team:
                matches_by_team[fx.team_a] += 1

    team_xg_sum: dict[int, float] = {tid: 0.0 for tid in teams}
    team_xgc_sum: dict[int, float] = {tid: 0.0 for tid in teams}
    team_mins_sum: dict[int, int] = {tid: 0 for tid in teams}
    team_max_mins: dict[int, int] = {tid: 0 for tid in teams}

    for player in players.values():
        tid = player.team
        if tid not in teams:
            continue
        team_xg_sum[tid] += player.expected_goals
        team_xgc_sum[tid] += player.expected_goals_conceded
        team_mins_sum[tid] += player.minutes
        if player.minutes > team_max_mins[tid]:
            team_max_mins[tid] = player.minutes

    raw_xg: dict[int, float] = {}
    raw_xgc: dict[int, float] = {}
    effective_matches: dict[int, int] = {}

    for tid in teams:
        matches = matches_by_team[tid]
        if matches <= 0 and team_max_mins[tid] > 0:
            matches = max(1, round(team_max_mins[tid] / 90.0))
        effective_matches[tid] = matches

        if matches > 0 and team_xg_sum[tid] > 0:
            raw_xg[tid] = team_xg_sum[tid] / matches
        else:
            raw_xg[tid] = 1.35

        # 11 pelaajaa kentällä samaan aikaan => sum(xGC) / (sum(min)/90) = joukkueen xGC/90
        if team_mins_sum[tid] >= 90 and team_xgc_sum[tid] > 0:
            raw_xgc[tid] = team_xgc_sum[tid] / (team_mins_sum[tid] / 90.0)
        else:
            raw_xgc[tid] = 1.35

    league_avg_xg = sum(raw_xg.values()) / max(1, len(raw_xg))
    league_avg_xgc = sum(raw_xgc.values()) / max(1, len(raw_xgc))

    # Pieni kutistus kohti sarjan keskiarvoa alkukauden pienen otoksen vakauttamiseksi
    shrinkage_prior_matches = 4.0
    strengths: dict[int, TeamStrength] = {}
    for tid in teams:
        m = effective_matches[tid]
        w = m / (m + shrinkage_prior_matches) if m > 0 else 0.0
        xg_pm = w * raw_xg[tid] + (1.0 - w) * league_avg_xg
        xgc_pm = w * raw_xgc[tid] + (1.0 - w) * league_avg_xgc
        strengths[tid] = TeamStrength(
            team_id=tid,
            matches_played=m,
            xg_per_match=xg_pm,
            xgc_per_match=xgc_pm,
        )

    return strengths, league_avg_xg, league_avg_xgc


def get_availability_factor(player: Player) -> float:
    """Palauttaa pelaajan pelikuntokertoimen välillä [0.0, 1.0]."""
    if player.chance_of_playing_next_round is not None:
        return _clamp(player.chance_of_playing_next_round / 100.0, 0.0, 1.0)
    if player.status == "a":
        return 1.0
    if player.status == "d":
        return 0.5
    return 0.0


def estimate_expected_minutes(
    player: Player,
    team_matches_played: int,
) -> tuple[float, float]:
    """Arvioi pelaajan odotetut minuutit ottelua kohden sekä >=60 min todennäköisyyden.

    Returns:
        (expected_minutes, prob_play_60)
    """
    availability = get_availability_factor(player)
    if availability <= 0.0:
        return 0.0, 0.0

    matches = max(1, team_matches_played)
    season_min_per_match = _clamp(player.minutes / matches, 0.0, 90.0)
    expected_minutes = season_min_per_match * availability
    prob_play_60 = availability * min(1.0, season_min_per_match / 60.0)
    return expected_minutes, prob_play_60


def _poisson_expected_gc_penalty(lam: float) -> float:
    """Laskee tarkan Poisson-odotusarvon E[floor(X/2)] päästettyjen maalien miinuspisteille."""
    if lam <= 0.0:
        return 0.0
    return (lam / 2.0) - (1.0 - math.exp(-2.0 * lam)) / 4.0


def project_fixture_xp(
    player: Player,
    is_home: bool,
    team_strength: TeamStrength,
    opp_strength: TeamStrength,
    league_avg_xgc: float,
) -> tuple[float, float, float]:
    """Laskee yhden yksittäisen ottelun xP-komponentit.

    Returns:
        (total_fixture_xp, attack_xp, cs_xp)
    """
    expected_minutes, prob_play_60 = estimate_expected_minutes(
        player=player,
        team_matches_played=team_strength.matches_played,
    )
    if expected_minutes <= 0.0:
        return 0.0, 0.0, 0.0

    # 1. Esiintymispisteet: 2 p jos odotetut minuutit >= 60, muuten skaalattuna alas
    if expected_minutes >= 60.0:
        appearance_xp = 2.0
    else:
        appearance_xp = 2.0 * (expected_minutes / 60.0)

    # 2. Hyökkäyspisteet (xG/90 + xA/90 skaalattuna vastustajan xGC:llä ja koti/vieras-kertoimella)
    min_share = expected_minutes / 90.0
    if player.minutes > 0:
        sample_trust = min(1.0, player.minutes / MIN_MINUTES_FULL_TRUST)
        xg_per_90 = (player.expected_goals / player.minutes) * 90.0 * sample_trust
        xa_per_90 = (player.expected_assists / player.minutes) * 90.0 * sample_trust
        saves_per_90 = (player.saves / player.minutes) * 90.0 * sample_trust
    else:
        xg_per_90 = 0.0
        xa_per_90 = 0.0
        saves_per_90 = 0.0

    opp_def_factor = _clamp(
        opp_strength.xgc_per_match / max(0.25, league_avg_xgc),
        0.65,
        1.50,
    )
    ha_attack = HOME_ATTACK_FACTOR if is_home else AWAY_ATTACK_FACTOR
    goal_pts = GOAL_POINTS_BY_POS.get(player.element_type, 4.0)
    attack_xp = (
        min_share
        * opp_def_factor
        * ha_attack
        * (xg_per_90 * goal_pts + xa_per_90 * ASSIST_POINTS)
    )

    # 3. Nollapelipisteet (Poisson: P(CS) = exp(-lambda)) sekä GKP/DEF päästettyjen maalien miinus
    venue_concede = HOME_CONCEDE_FACTOR if is_home else AWAY_CONCEDE_FACTOR
    team_def_ratio = team_strength.xgc_per_match / max(0.25, league_avg_xgc)
    lam_opp = _clamp(
        opp_strength.xg_per_match * team_def_ratio * venue_concede,
        0.25,
        3.50,
    )
    prob_cs = math.exp(-lam_opp)
    cs_pts = CLEAN_SHEET_POINTS_BY_POS.get(player.element_type, 0.0)
    cs_xp = prob_play_60 * prob_cs * cs_pts

    # GKP & DEF menettävät 1 p jokaista 2 päästettyä maalia kohden; GKP saa 1 p / 3 torjuntaa
    gc_penalty = 0.0
    saves_xp = 0.0
    if player.element_type in (1, 2):
        gc_penalty = min_share * _poisson_expected_gc_penalty(lam_opp)
    if player.element_type == 1:
        saves_xp = min_share * (saves_per_90 / 3.0)

    total_xp = max(0.0, appearance_xp + attack_xp + cs_xp + saves_xp - gc_penalty)
    return total_xp, attack_xp, cs_xp


def build_player_projections(
    players: dict[int, Player],
    teams: dict[int, Team],
    fixtures: Sequence[Fixture],
    start_gw: int,
    horizon: int = 5,
    weights: Sequence[float] = HORIZON_WEIGHTS,
) -> dict[int, PlayerProjection]:
    """Laskee kaikille pelaajille kierroskohtaiset xP-ennusteet seuraaville `horizon` kierrokselle.

    Huomioi automaattisesti:
    - BGW (tyhjä kierros): 0 ottelua -> 0.0 xP
    - DGW (tuplakierros): useampi ottelu samalla kierroksella -> otteluiden xP:t summataan
    """
    if len(weights) < horizon:
        raise ValueError(
            f"Horisontin painoja ({len(weights)}) on vähemmän kuin horizon ({horizon})."
        )

    horizon_gws = list(range(start_gw, start_gw + horizon))
    strengths, _league_avg_xg, league_avg_xgc = compute_team_strengths(
        players=players,
        teams=teams,
        fixtures=fixtures,
    )

    # Ryhmittele tulevat ottelut (team_id, gw) -> list[(opp_id, is_home)]
    team_gw_fixtures: dict[tuple[int, int], list[tuple[int, bool]]] = {}
    gw_set = set(horizon_gws)
    for fx in fixtures:
        if fx.event is None or fx.event not in gw_set:
            continue
        team_gw_fixtures.setdefault((fx.team_h, fx.event), []).append((fx.team_a, True))
        team_gw_fixtures.setdefault((fx.team_a, fx.event), []).append((fx.team_h, False))

    projections: dict[int, PlayerProjection] = {}
    for pid, player in players.items():
        team_str = strengths.get(player.team)
        gw_xp: dict[int, float] = {}
        gw_attack: dict[int, float] = {}
        gw_cs: dict[int, float] = {}
        gw_count: dict[int, int] = {}
        gw_labels: dict[int, list[str]] = {}

        weighted_sum = 0.0
        for idx, gw in enumerate(horizon_gws):
            fx_list = team_gw_fixtures.get((player.team, gw), [])
            gw_count[gw] = len(fx_list)

            total_gw_xp = 0.0
            total_gw_att = 0.0
            total_gw_cs = 0.0
            labels: list[str] = []

            if team_str is not None:
                for opp_id, is_home in fx_list:
                    opp_str = strengths.get(opp_id)
                    if opp_str is None:
                        continue
                    fx_xp, fx_att, fx_cs = project_fixture_xp(
                        player=player,
                        is_home=is_home,
                        team_strength=team_str,
                        opp_strength=opp_str,
                        league_avg_xgc=league_avg_xgc,
                    )
                    total_gw_xp += fx_xp
                    total_gw_att += fx_att
                    total_gw_cs += fx_cs
                    opp_short = teams[opp_id].short_name if opp_id in teams else str(opp_id)
                    labels.append(f"{opp_short} ({'H' if is_home else 'A'})")

            gw_xp[gw] = round(total_gw_xp, 4)
            gw_attack[gw] = round(total_gw_att, 4)
            gw_cs[gw] = round(total_gw_cs, 4)
            gw_labels[gw] = labels
            weighted_sum += weights[idx] * total_gw_xp

        projections[pid] = PlayerProjection(
            player_id=pid,
            gw_xp=gw_xp,
            gw_attack_xp=gw_attack,
            gw_cs_xp=gw_cs,
            gw_fixture_count=gw_count,
            gw_fixture_labels=gw_labels,
            weighted_xp_5gw=round(weighted_sum, 4),
        )

    return projections
