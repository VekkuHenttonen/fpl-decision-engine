"""Yksikkötestit FPL-päätöksentekomoottorille (optimointi, säännöt, xP-malli ja API-päättely)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path

import pytest

from src.api import (
    calculate_selling_price,
    infer_free_transfers,
    infer_squad_selling_prices,
    load_overrides,
)
from src.main import (
    format_brief_markdown,
    generate_gameweek_brief,
    is_gw_already_generated,
    should_run_for_deadline,
)
from src.models import (
    Fixture,
    Player,
    PlayerProjection,
    SquadPlayer,
    Team,
    TransferRecord,
)
from src.optimizer import (
    calculate_payback_gws,
    evaluate_1ft_transfers,
    evaluate_2_transfers,
    evaluate_captain_options,
    is_transfer_1ft_legal,
    is_transfer_2_legal,
    solve_starting_xi,
    validate_squad_rules,
)
from src.xp_model import HORIZON_WEIGHTS, build_player_projections


def _make_player(
    pid: int,
    pos: int,
    team: int,
    cost: int = 60,
    ownership: float = 15.0,
    status: str = "a",
    chance: int | None = 100,
    news: str = "",
    minutes: int = 900,
    xg: float = 2.0,
    xa: float = 1.5,
    xgc: float = 10.0,
    cost_change_start: int = 0,
) -> Player:
    return Player(
        id=pid,
        web_name=f"P{pid}",
        team=team,
        element_type=pos,
        now_cost=cost,
        cost_change_start=cost_change_start,
        selected_by_percent=ownership,
        status=status,
        chance_of_playing_next_round=chance,
        news=news,
        minutes=minutes,
        starts=minutes // 90,
        expected_goals=xg,
        expected_assists=xa,
        expected_goals_conceded=xgc,
        ep_next=4.0,
        saves=30 if pos == 1 else 0,
    )


def _make_projection(
    pid: int,
    gw_xps: list[float],
    start_gw: int = 10,
    attack_ratio: float = 0.5,
    cs_ratio: float = 0.2,
    fx_counts: list[int] | None = None,
) -> PlayerProjection:
    gw_xp = {start_gw + i: v for i, v in enumerate(gw_xps)}
    gw_att = {start_gw + i: v * attack_ratio for i, v in enumerate(gw_xps)}
    gw_cs = {start_gw + i: v * cs_ratio for i, v in enumerate(gw_xps)}
    counts = fx_counts if fx_counts is not None else [1] * len(gw_xps)
    gw_cnt = {start_gw + i: counts[i] for i, _ in enumerate(gw_xps)}
    gw_lbl = {start_gw + i: ["OPP (H)"] * counts[i] for i, _ in enumerate(gw_xps)}
    weighted = sum(HORIZON_WEIGHTS[i] * v for i, v in enumerate(gw_xps))
    return PlayerProjection(
        player_id=pid,
        gw_xp=gw_xp,
        gw_attack_xp=gw_att,
        gw_cs_xp=gw_cs,
        gw_fixture_count=gw_cnt,
        gw_fixture_labels=gw_lbl,
        weighted_xp_5gw=round(weighted, 4),
    )


def _make_valid_squad() -> list[SquadPlayer]:
    """Luo laillisen 15 pelaajan joukkueen (2 GKP, 5 DEF, 5 MID, 3 FWD, max 3/joukkue)."""
    specs = [
        # (id, pos, team, cost, selling_price, ownership)
        (1, 1, 1, 50, 50, 25.0),
        (2, 1, 2, 45, 45, 5.0),
        (3, 2, 1, 60, 58, 30.0),
        (4, 2, 2, 55, 55, 18.0),
        (5, 2, 3, 50, 50, 12.0),
        (6, 2, 4, 45, 45, 8.0),
        (7, 2, 5, 40, 40, 4.0),
        (8, 3, 1, 100, 98, 45.0),  # Team 1: 3 pelaajaa (1, 3, 8) -> täysi!
        (9, 3, 6, 95, 95, 35.0),
        (10, 3, 7, 75, 75, 14.0),
        (11, 3, 8, 65, 65, 9.0),
        (12, 3, 9, 50, 50, 3.0),
        (13, 4, 10, 140, 140, 60.0),
        (14, 4, 11, 80, 80, 15.0),
        (15, 4, 12, 55, 55, 6.0),
    ]
    squad: list[SquadPlayer] = []
    for idx, (pid, pos, team, cost, sp, own) in enumerate(specs, start=1):
        player = _make_player(pid=pid, pos=pos, team=team, cost=cost, ownership=own)
        squad.append(
            SquadPlayer(
                player=player,
                selling_price=sp,
                purchase_price=sp,
                position_index=idx,
            )
        )
    return squad


# ---------------------------------------------------------------------------
# 1. solve_starting_xi -testit
# ---------------------------------------------------------------------------


def test_solve_starting_xi_maximizes_xp_and_enforces_formation() -> None:
    """Varmistaa että avaus maksimoi xP:n ja kunnioittaa 1 GKP, >=3 DEF, >=1 FWD -sääntöjä."""
    squad = _make_valid_squad()
    # Aseta DEF 3-5 heikommiksi kuin MID/FWD, jotta pakollinen 3 DEF -minimi testautuu,
    # sekä 2. GKP erittäin korkeaksi varmistaen ettei 2 GKP:ta pääse avaukseen.
    xp_gw10 = {
        1: 4.5,   # GKP1 (avaus)
        2: 4.2,   # GKP2 (penkki vaikka hyvä)
        3: 5.0,   # DEF1 (avaus)
        4: 4.0,   # DEF2 (avaus)
        5: 1.5,   # DEF3 (pakollinen 3. DEF vaikka xP < MID5/FWD3)
        6: 1.0,   # DEF4 (penkki)
        7: 0.5,   # DEF5 (penkki)
        8: 8.0,   # MID1 (kapteeni)
        9: 7.2,   # MID2 (varakapteeni)
        10: 6.0,  # MID3
        11: 5.5,  # MID4
        12: 3.0,  # MID5 (penkki, koska 3-4-3 voittaa 3-5-2:n)
        13: 7.0,  # FWD1
        14: 6.5,  # FWD2
        15: 4.0,  # FWD3 (avaus -> 3-4-3)
    }
    projections = {pid: _make_projection(pid, [val] * 5, start_gw=10) for pid, val in xp_gw10.items()}

    lineup = solve_starting_xi(squad, gw=10, projections=projections)

    assert len(lineup.starters) == 11
    assert len(lineup.bench_order) == 4
    assert lineup.formation == "3-4-3"

    starter_ids = {p.id for p in lineup.starters}
    assert 1 in starter_ids and 2 not in starter_ids  # tasan 1 GKP
    assert {3, 4, 5}.issubset(starter_ids)            # vähintään 3 DEF
    assert {13, 14, 15}.issubset(starter_ids)         # 3 FWD valittu (3-4-3)
    assert 12 not in starter_ids                      # MID5 jää penkille

    # Kapteeni ja varakapteeni
    assert lineup.captain.id == 8
    assert lineup.vice_captain.id == 9
    expected_xi = 4.5 + 5.0 + 4.0 + 1.5 + 8.0 + 7.2 + 6.0 + 5.5 + 7.0 + 6.5 + 4.0
    assert math.isclose(lineup.xi_xp, expected_xi, rel_tol=1e-6)
    assert math.isclose(lineup.total_xp, expected_xi + 8.0, rel_tol=1e-6)

    # Penkkijärjestys: varamaalivahti (2) ensin, sitten kenttäpelaajat xP-järjestyksessä (12 > 6 > 7)
    assert [p.id for p in lineup.bench_order] == [2, 12, 6, 7]


def test_solve_starting_xi_forces_at_least_one_forward() -> None:
    """Varmistaa että vähintään 1 FWD valitaan avaukseen vaikka kaikki FWD:t olisivat 0 xP."""
    squad = _make_valid_squad()
    xp_gw10 = {
        1: 4.0, 2: 3.0,
        3: 6.0, 4: 5.5, 5: 5.0, 6: 4.5, 7: 4.0,
        8: 7.0, 9: 6.5, 10: 6.0, 11: 5.5, 12: 5.0,
        13: 0.2, 14: 0.0, 15: 0.0,
    }
    projections = {pid: _make_projection(pid, [val] * 5, start_gw=10) for pid, val in xp_gw10.items()}

    lineup = solve_starting_xi(squad, gw=10, projections=projections)

    fwd_starters = [p for p in lineup.starters if p.element_type == 4]
    assert len(fwd_starters) == 1
    assert fwd_starters[0].id == 13
    assert lineup.formation in {"4-5-1", "5-4-1"}


# ---------------------------------------------------------------------------
# 2. Budjetti- ja 3 pelaajan sääntötarkistukset
# ---------------------------------------------------------------------------


def test_validate_squad_rules_detects_team_limit_and_quotas() -> None:
    squad = _make_valid_squad()
    ok, _ = validate_squad_rules(squad)
    assert ok is True

    # Lisää 4. pelaaja joukkueesta 1 (korvaa pelaaja 4)
    illegal_team_squad = list(squad)
    illegal_team_squad[3] = SquadPlayer(
        player=_make_player(pid=99, pos=2, team=1, cost=50),
        selling_price=50,
        purchase_price=50,
        position_index=4,
    )
    ok_team, reason = validate_squad_rules(illegal_team_squad)
    assert ok_team is False
    assert "maksimi 3" in reason


def test_1ft_budget_and_max_3_per_team_rules() -> None:
    squad = _make_valid_squad()
    # Team 1:ssä on jo 3 pelaajaa (id 1, 3, 8).
    out_mid_other_team = next(s for s in squad if s.player.id == 10)  # selling_price=75, team=7
    out_mid_team1 = next(s for s in squad if s.player.id == 8)        # selling_price=98, team=1

    # 1) Budjetti riittää tasan: 75 + 10 = 85
    in_exact_budget = _make_player(pid=101, pos=3, team=15, cost=85)
    assert is_transfer_1ft_legal(squad, out_mid_other_team, in_exact_budget, bank=10) is True

    # 2) Budjetti £0.1m liian pieni: 75 + 9 = 84 < 85
    assert is_transfer_1ft_legal(squad, out_mid_other_team, in_exact_budget, bank=9) is False

    # 3) 4. pelaaja joukkueesta 1 kielletään
    in_fourth_team1 = _make_player(pid=102, pos=3, team=1, cost=70)
    assert is_transfer_1ft_legal(squad, out_mid_other_team, in_fourth_team1, bank=10) is False

    # 4) Joukkueen 1 sisäinen vaihto on laillinen (pysyy 3 pelaajassa)
    assert is_transfer_1ft_legal(squad, out_mid_team1, in_fourth_team1, bank=0) is True

    # 5) Väärä pelipaikka kielletään (FWD -> MID)
    in_wrong_pos = _make_player(pid=103, pos=4, team=15, cost=70)
    assert is_transfer_1ft_legal(squad, out_mid_other_team, in_wrong_pos, bank=10) is False


def test_2_transfer_allows_cross_position_budget_shift_and_enforces_team_cap() -> None:
    squad = _make_valid_squad()
    # Myydään kallis FWD (13, sp=140) + halpa MID (12, sp=50) => vapautuu 190 + bank 0 = 190
    out_fwd = next(s for s in squad if s.player.id == 13)
    out_mid = next(s for s in squad if s.player.id == 12)

    # Ostetaan halpa FWD (cost=60) + premium MID (cost=130) => yhteensä 190 (tasan budjetissa!)
    in_cheap_fwd = _make_player(pid=201, pos=4, team=15, cost=60)
    in_prem_mid = _make_player(pid=202, pos=3, team=16, cost=130)
    assert is_transfer_2_legal(squad, out_fwd, out_mid, in_cheap_fwd, in_prem_mid, bank=0) is True

    # £0.1m yli budjetin
    in_too_expensive = _make_player(pid=203, pos=3, team=16, cost=131)
    assert is_transfer_2_legal(squad, out_fwd, out_mid, in_cheap_fwd, in_too_expensive, bank=0) is False

    # Molemmat sisään joukkueesta 2, jossa on jo 2 pelaajaa (id 2 ja 4) => yhteensä 4 -> kielletty!
    in_t2_a = _make_player(pid=204, pos=4, team=2, cost=60)
    in_t2_b = _make_player(pid=205, pos=3, team=2, cost=100)
    assert is_transfer_2_legal(squad, out_fwd, out_mid, in_t2_a, in_t2_b, bank=0) is False


# ---------------------------------------------------------------------------
# 3. 1 FT roll-kynnys, -4-osuma ja payback_gws
# ---------------------------------------------------------------------------


def test_1ft_roll_threshold_and_2_transfer_hit_payback() -> None:
    squad = _make_valid_squad()
    all_players = {s.player.id: s.player for s in squad}
    # Lisää keskinkertainen MID (pieni parannus -> ROLL) ja huippu-MID + halpa FWD (-4 kannattaa)
    cand_mid_small = _make_player(pid=301, pos=3, team=15, cost=75)
    cand_mid_star = _make_player(pid=302, pos=3, team=16, cost=120)
    cand_fwd_cheap = _make_player(pid=303, pos=4, team=17, cost=65)
    for p in (cand_mid_small, cand_mid_star, cand_fwd_cheap):
        all_players[p.id] = p

    horizon = [10, 11, 12, 13, 14]
    projections = {
        s.player.id: _make_projection(s.player.id, [4.0] * 5, start_gw=10)
        for s in squad
    }
    # Pelaaja 8 on jo 6.0 xP kapteeni, jotta pienet 1 FT -parannukset eivät vaihda kapteenia
    projections[8] = _make_projection(8, [6.0] * 5, start_gw=10)
    projections[10] = _make_projection(10, [4.0] * 5, start_gw=10)
    projections[12] = _make_projection(12, [2.0] * 5, start_gw=10)
    projections[13] = _make_projection(13, [4.0] * 5, start_gw=10)

    # Pieni 1 FT -parannus: +0.2 / GW -> 5 GW painotettu = +0.90 < 1.2 => ROLL!
    projections[301] = _make_projection(301, [4.2] * 5, start_gw=10)
    # 2 siirron combo: 13 (14.0m, 4.0) + 12 (5.0m, 2.0) -> 303 (6.5m, 4.1) + 302 (12.0m, 8.0)
    # Kallis 302 (12.0m) ei mahdu 1 FT:llä (bank=0, max MID sp=9.8m)!
    projections[302] = _make_projection(302, [8.0] * 5, start_gw=10)
    projections[303] = _make_projection(303, [4.1] * 5, start_gw=10)

    top_1ft, roll = evaluate_1ft_transfers(
        squad=squad,
        bank=0,
        all_players=all_players,
        projections=projections,
        horizon_gws=horizon,
        roll_threshold=1.2,
    )
    assert roll is True
    assert top_1ft[0].in_player.id == 301
    assert top_1ft[0].net_ev_5gw < 1.2

    # 2 siirtoa 1 FT:llä (-4 osuma)
    top_hit_1ft = evaluate_2_transfers(
        squad=squad,
        bank=0,
        free_transfers=1,
        all_players=all_players,
        projections=projections,
        horizon_gws=horizon,
    )
    assert len(top_hit_1ft) > 0
    best_hit = top_hit_1ft[0]
    assert best_hit.hit_cost == 4.0
    assert best_hit.net_ev_5gw > 0.0
    assert best_hit.payback_gws is not None and best_hit.payback_gws < 1.0

    # Sama 2 FT:llä => hit_cost == 0.0, payback_gws == 0.0
    top_hit_2ft = evaluate_2_transfers(
        squad=squad,
        bank=0,
        free_transfers=2,
        all_players=all_players,
        projections=projections,
        horizon_gws=horizon,
    )
    assert top_hit_2ft[0].hit_cost == 0.0
    assert top_hit_2ft[0].payback_gws == 0.0
    assert math.isclose(top_hit_2ft[0].net_ev_5gw - best_hit.net_ev_5gw, 4.0, abs_tol=0.02)


def test_calculate_payback_gws_exact() -> None:
    assert calculate_payback_gws([2.5, 3.0, 2.0, 1.0, 1.0], hit_cost=4.0) == 1.5
    assert calculate_payback_gws([1.0, 0.5, 0.5, 0.5, 0.5], hit_cost=4.0) is None
    assert calculate_payback_gws([1.0, 1.0], hit_cost=0.0) == 0.0


# ---------------------------------------------------------------------------
# 4. Myyntihinnat, FT-päättely ja overrides
# ---------------------------------------------------------------------------


def test_selling_price_50_percent_rule_and_overrides(tmp_path: Path) -> None:
    assert calculate_selling_price(60, 63) == 61  # +0.3m -> +0.1m (lattia)
    assert calculate_selling_price(60, 64) == 62  # +0.4m -> +0.2m
    assert calculate_selling_price(60, 58) == 58  # hinnanlasku -> now_cost

    p1 = _make_player(pid=1, pos=3, team=1, cost=64, cost_change_start=4)
    p2 = _make_player(pid=2, pos=3, team=2, cost=85, cost_change_start=5)
    transfers = [
        TransferRecord(element_in=2, element_in_cost=80, element_out=99, element_out_cost=75, event=5, time="2026-10-01")
    ]
    prices = infer_squad_selling_prices(
        squad_ids=[1, 2],
        players={1: p1, 2: p2},
        transfers=transfers,
        override_selling_prices={2: 83},
    )
    assert prices[1] == (60, 62)  # GW1:stä asti mukana
    assert prices[2] == (80, 83)  # Ylikirjoitus voittaa

    cfg_file = tmp_path / "overrides.json"
    cfg_file.write_text(
        json.dumps({"team_id": 42, "free_transfers": 3, "selling_prices": {"1": 6.2, "2": 83}}),
        encoding="utf-8",
    )
    cfg = load_overrides(cfg_file)
    assert cfg.team_id == 42
    assert cfg.free_transfers == 3
    assert cfg.selling_prices == {1: 62, 2: 83}


def test_infer_free_transfers_banking_and_wildcard() -> None:
    # Ei siirtoja GW2..GW6 => pankki täyttyy 5:een (GW2:1->2, GW3:2->3, GW4:3->4, GW5:4->5, GW6:5->5)
    assert infer_free_transfers(transfers=[], current_gw=6) == 5

    # 1 siirto GW2:lla, 0 siirtoa GW3:lla, Wildcard GW4:llä => GW5:lle 2 FT
    transfers = [
        TransferRecord(element_in=10, element_in_cost=60, element_out=11, element_out_cost=60, event=2),
    ]
    ft = infer_free_transfers(
        transfers=transfers,
        current_gw=4,
        chips_by_gw={4: "wildcard"},
        event_transfers_by_gw={2: 1, 3: 0, 4: 8},
    )
    assert ft == 2


# ---------------------------------------------------------------------------
# 5. xP-malli (BGW, DGW, pelikunto) ja koko gameweek_brief.json -rakenne
# ---------------------------------------------------------------------------


def test_xp_model_bgw_dgw_and_injury() -> None:
    teams = {
        1: Team(id=1, name="Team A", short_name="TMA"),
        2: Team(id=2, name="Team B", short_name="TMB"),
    }
    healthy = _make_player(pid=1, pos=3, team=1, minutes=900, xg=5.0, xa=3.0, xgc=10.0)
    injured = _make_player(pid=2, pos=3, team=1, minutes=900, xg=5.0, xa=3.0, xgc=10.0, status="i", chance=0)
    opp_player = _make_player(pid=3, pos=2, team=2, minutes=900, xg=1.0, xa=1.0, xgc=14.0)
    players = {1: healthy, 2: injured, 3: opp_player}

    fixtures = [
        # Päättyneet ottelut ottelumäärän laskentaan
        *[Fixture(id=i, event=i, team_h=1, team_a=2, team_h_difficulty=3, team_a_difficulty=3, finished=True) for i in range(1, 11)],
        # GW11: SGW (1 ottelu), GW12: BGW (0 ottelua), GW13: DGW (2 ottelua), GW14-15: SGW
        Fixture(id=101, event=11, team_h=1, team_a=2, team_h_difficulty=3, team_a_difficulty=3, finished=False),
        Fixture(id=102, event=13, team_h=1, team_a=2, team_h_difficulty=3, team_a_difficulty=3, finished=False),
        Fixture(id=103, event=13, team_h=2, team_a=1, team_h_difficulty=3, team_a_difficulty=3, finished=False),
        Fixture(id=104, event=14, team_h=1, team_a=2, team_h_difficulty=3, team_a_difficulty=3, finished=False),
        Fixture(id=105, event=15, team_h=2, team_a=1, team_h_difficulty=3, team_a_difficulty=3, finished=False),
    ]

    proj = build_player_projections(players=players, teams=teams, fixtures=fixtures, start_gw=11, horizon=5)

    assert proj[1].gw_xp[11] > 0.0
    assert proj[1].gw_xp[12] == 0.0  # BGW
    assert proj[1].gw_fixture_count[12] == 0
    assert proj[1].gw_fixture_count[13] == 2  # DGW
    assert proj[1].gw_xp[13] > proj[1].gw_xp[11] * 1.5
    assert proj[2].weighted_xp_5gw == 0.0  # Loukkaantunut (chance=0)


def test_captain_tags_and_full_brief_schema() -> None:
    squad = _make_valid_squad()
    # Aseta yksi loukkaantumisflag joukkueeseen
    flagged_player = _make_player(
        pid=14, pos=4, team=11, cost=80, ownership=15.0,
        status="d", chance=75, news="Hamstring knock - 75% chance of playing",
    )
    squad[13] = SquadPlayer(player=flagged_player, selling_price=80, purchase_price=80, position_index=14)

    teams = {i: Team(id=i, name=f"Team {i}", short_name=f"T{i:02d}") for i in range(1, 21)}
    all_players = {s.player.id: s.player for s in squad}
    # Lisää muutamia ulkopuolisia siirtoehdokkaita
    all_players[50] = _make_player(pid=50, pos=3, team=15, cost=75, xg=7.0, xa=5.0, minutes=900)
    all_players[51] = _make_player(pid=51, pos=2, team=16, cost=50, xg=1.5, xa=2.5, xgc=7.0, minutes=900)

    fixtures = [
        *[
            Fixture(id=i, event=1, team_h=i, team_a=21 - i, team_h_difficulty=3, team_a_difficulty=3, finished=True)
            for i in range(1, 11)
        ],
        *[
            Fixture(id=100 + gw * 10 + i, event=gw, team_h=i, team_a=21 - i, team_h_difficulty=3, team_a_difficulty=3, finished=False)
            for gw in range(2, 7)
            for i in range(1, 11)
        ],
    ]

    brief = generate_gameweek_brief(
        squad=squad,
        bank=15,
        free_transfers=1,
        all_players=all_players,
        teams=teams,
        fixtures=fixtures,
        target_gw=2,
        horizon=5,
    )

    # Varmista JSON-serialisoitavuus ja kaikki vaaditut avaimet
    encoded = json.dumps(brief)
    decoded = json.loads(encoded)

    assert set(decoded.keys()) == {
        "meta",
        "current_xi",
        "flags",
        "top_transfers_1ft",
        "top_transfers_hit",
        "captain_options",
    }
    assert set(decoded["meta"].keys()) == {
        "gw",
        "horizon",
        "bank",
        "free_transfers",
        "roll_recommendation",
    }
    assert set(decoded["current_xi"].keys()) == {
        "total_xp_gw1",
        "starters",
        "captain",
        "vice_captain",
        "bench_order",
    }
    assert len(decoded["current_xi"]["starters"]) == 11
    assert len(decoded["current_xi"]["bench_order"]) == 4
    assert len(decoded["flags"]) == 1
    assert decoded["flags"][0]["chance"] == 75
    assert len(decoded["captain_options"]) == 4
    tags = [c["tag"] for c in decoded["captain_options"]]
    assert "safe_ev" in tags
    assert "differential" in tags

    md = format_brief_markdown(decoded)
    assert "## FPL GW2 Brief" in md
    assert "### Kapteenivaihtoehdot" in md


def test_deadline_window_and_skip_existing_gw(tmp_path: Path) -> None:
    deadline = "2026-12-26T11:00:00Z"

    # 23 tuntia ennen deadlinea -> ajetaan (<= 25 h)
    now_inside = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)
    should_run, hours = should_run_for_deadline(deadline, max_hours=25.0, now_utc=now_inside)
    assert should_run is True
    assert hours is not None and math.isclose(hours, 23.0, abs_tol=1e-6)

    # 47 tuntia ennen deadlinea -> ohitetaan (> 25 h)
    now_too_early = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)
    should_run_early, hours_early = should_run_for_deadline(deadline, max_hours=25.0, now_utc=now_too_early)
    assert should_run_early is False
    assert hours_early is not None and math.isclose(hours_early, 47.0, abs_tol=1e-6)

    # 1 tunti deadlinen jälkeen -> ohitetaan (<= 0 h)
    now_after = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)
    should_run_after, _ = should_run_for_deadline(deadline, max_hours=25.0, now_utc=now_after)
    assert should_run_after is False

    # Duplikaattitarkistus (is_gw_already_generated)
    brief_path = tmp_path / "gameweek_brief.json"
    assert is_gw_already_generated(brief_path, target_gw=17) is False
    brief_path.write_text(json.dumps({"meta": {"gw": 17}}), encoding="utf-8")
    assert is_gw_already_generated(brief_path, target_gw=17) is True
    assert is_gw_already_generated(brief_path, target_gw=18) is False

