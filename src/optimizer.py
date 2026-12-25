"""Deterministinen kokoonpano-, siirto- ja kapteenioptimoija FPL:ään."""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from typing import Optional, Sequence, Union

from src.models import (
    CaptainOption,
    LineupResult,
    Player,
    PlayerProjection,
    SquadPlayer,
    TransferOption1FT,
    TransferOption2,
)
from src.xp_model import HORIZON_WEIGHTS

MAX_PLAYERS_PER_TEAM: int = 3
REQUIRED_SQUAD_QUOTAS: dict[int, int] = {
    1: 2,  # GKP
    2: 5,  # DEF
    3: 5,  # MID
    4: 3,  # FWD
}

# Kaikki lailliset FPL-kenttäpelaajamuodostelmat (DEF, MID, FWD), summa = 10
VALID_OUTFIELD_FORMATIONS: tuple[tuple[int, int, int], ...] = (
    (3, 5, 2),
    (3, 4, 3),
    (4, 5, 1),
    (4, 4, 2),
    (4, 3, 3),
    (5, 4, 1),
    (5, 3, 2),
    (5, 2, 3),
)

DEFAULT_ROLL_THRESHOLD: float = 1.2
DIFFERENTIAL_OWNERSHIP_LIMIT: float = 20.0


SquadInput = Union[Sequence[Player], Sequence[SquadPlayer]]


def _extract_players(squad: SquadInput) -> list[Player]:
    """Palauttaa `Player`-listan riippumatta siitä, annettiinko `Player` vai `SquadPlayer`."""
    players: list[Player] = []
    for item in squad:
        if isinstance(item, SquadPlayer):
            players.append(item.player)
        else:
            players.append(item)
    return players


def _player_gw_xp(
    player_id: int,
    gw: int,
    projections: dict[int, PlayerProjection],
) -> float:
    proj = projections.get(player_id)
    if proj is None:
        return 0.0
    return proj.gw_xp.get(gw, 0.0)


def _player_5gw_xp(
    player_id: int,
    projections: dict[int, PlayerProjection],
) -> float:
    proj = projections.get(player_id)
    if proj is None:
        return 0.0
    return proj.weighted_xp_5gw


def validate_squad_rules(
    squad: SquadInput,
    max_per_team: int = MAX_PLAYERS_PER_TEAM,
) -> tuple[bool, str]:
    """Tarkistaa FPL:n 15 pelaajan joukkuesäännöt (pelipaikkakiintiöt, uniikkius, max 3/joukkue)."""
    players = _extract_players(squad)
    if len(players) != 15:
        return False, f"Joukkueessa täytyy olla 15 pelaajaa, saatiin {len(players)}."

    ids = [p.id for p in players]
    if len(set(ids)) != 15:
        return False, "Joukkueessa on duplikaattipelaajia."

    pos_counts = Counter(p.element_type for p in players)
    for pos, required in REQUIRED_SQUAD_QUOTAS.items():
        if pos_counts.get(pos, 0) != required:
            return (
                False,
                f"Pelipaikan {pos} kiintiö rikki: vaaditaan {required}, saatiin {pos_counts.get(pos, 0)}.",
            )

    team_counts = Counter(p.team for p in players)
    for team_id, count in team_counts.items():
        if count > max_per_team:
            return (
                False,
                f"Joukkueesta {team_id} on {count} pelaajaa (maksimi {max_per_team}).",
            )

    return True, "OK"


def solve_starting_xi(
    squad_15: SquadInput,
    gw: int,
    projections: dict[int, PlayerProjection],
) -> LineupResult:
    """Valitsee 15 pelaajasta laillisen avauksen (1 GKP, 3-5 DEF, 2-5 MID, 1-3 FWD),
    joka maksimoi kierroksen `gw` xP:n, ja järjestää penkin (varamaalivahti + kenttäpelaajat xP-järjestyksessä).
    """
    players = _extract_players(squad_15)
    if len(players) != 15:
        raise ValueError(
            f"solve_starting_xi vaatii 15 pelaajaa, annettiin {len(players)}."
        )

    def sort_key(p: Player) -> tuple[float, float, int]:
        return (
            -_player_gw_xp(p.id, gw, projections),
            -_player_5gw_xp(p.id, projections),
            p.id,
        )

    by_pos: dict[int, list[Player]] = {1: [], 2: [], 3: [], 4: []}
    for p in players:
        if p.element_type not in by_pos:
            raise ValueError(f"Tuntematon pelipaikka {p.element_type} pelaajalla {p.id}")
        by_pos[p.element_type].append(p)

    for pos in by_pos:
        by_pos[pos].sort(key=sort_key)

    if len(by_pos[1]) < 1 or len(by_pos[2]) < 3 or len(by_pos[3]) < 2 or len(by_pos[4]) < 1:
        raise ValueError("Joukkueesta ei voida muodostaa laillista FPL-avauskokoonpanoa.")

    starter_gk = by_pos[1][0]
    bench_gks = by_pos[1][1:]

    best_score: tuple[float, float] = (-1.0, -1.0)
    best_starters: list[Player] = []
    best_formation: str = ""

    for n_def, n_mid, n_fwd in VALID_OUTFIELD_FORMATIONS:
        if (
            len(by_pos[2]) < n_def
            or len(by_pos[3]) < n_mid
            or len(by_pos[4]) < n_fwd
        ):
            continue

        starters = (
            [starter_gk]
            + by_pos[2][:n_def]
            + by_pos[3][:n_mid]
            + by_pos[4][:n_fwd]
        )
        starter_xps = [_player_gw_xp(p.id, gw, projections) for p in starters]
        xi_xp = sum(starter_xps)
        cap_xp = max(starter_xps)
        score = (xi_xp + cap_xp, xi_xp)

        if score > best_score:
            best_score = score
            best_starters = starters
            best_formation = f"{n_def}-{n_mid}-{n_fwd}"

    starter_ids = {p.id for p in best_starters}
    outfield_bench = [
        p for p in players if p.id not in starter_ids and p.element_type != 1
    ]
    outfield_bench.sort(key=sort_key)
    bench_order = bench_gks + outfield_bench

    # Kapteeni ja varakapteeni avauskokoonpanon parhaat kierroksen xP:n mukaan
    ranked_starters = sorted(best_starters, key=sort_key)
    captain = ranked_starters[0]
    vice_captain = ranked_starters[1]

    xi_xp_final = sum(_player_gw_xp(p.id, gw, projections) for p in best_starters)
    cap_xp_final = _player_gw_xp(captain.id, gw, projections)

    return LineupResult(
        gw=gw,
        starters=best_starters,
        bench_order=bench_order,
        captain=captain,
        vice_captain=vice_captain,
        xi_xp=round(xi_xp_final, 4),
        total_xp=round(xi_xp_final + cap_xp_final, 4),
        formation=best_formation,
    )


def _fast_xi_total_xp(
    players: Sequence[Player],
    gw: int,
    xp_lookup: dict[int, float],
) -> float:
    """Nopea versio parhaan avauskokoonpanon (+ kapteeni) xP:n laskentaan siirtohakua varten."""
    gks: list[float] = []
    defs: list[float] = []
    mids: list[float] = []
    fwds: list[float] = []

    for p in players:
        val = xp_lookup.get(p.id, 0.0)
        et = p.element_type
        if et == 1:
            gks.append(val)
        elif et == 2:
            defs.append(val)
        elif et == 3:
            mids.append(val)
        else:
            fwds.append(val)

    gk_max = max(gks) if gks else 0.0
    defs.sort(reverse=True)
    mids.sort(reverse=True)
    fwds.sort(reverse=True)

    # Prefix-summat nopeuttavat kaikkien 8 muodostelman arviointia
    def_ps = [0.0]
    for v in defs:
        def_ps.append(def_ps[-1] + v)
    mid_ps = [0.0]
    for v in mids:
        mid_ps.append(mid_ps[-1] + v)
    fwd_ps = [0.0]
    for v in fwds:
        fwd_ps.append(fwd_ps[-1] + v)

    best_total = -1.0
    for n_def, n_mid, n_fwd in VALID_OUTFIELD_FORMATIONS:
        if len(defs) < n_def or len(mids) < n_mid or len(fwds) < n_fwd:
            continue
        xi_sum = gk_max + def_ps[n_def] + mid_ps[n_mid] + fwd_ps[n_fwd]
        cap_xp = max(gk_max, defs[0], mids[0], fwds[0])
        total = xi_sum + cap_xp
        if total > best_total:
            best_total = total
    return best_total


def evaluate_squad_horizon(
    squad: SquadInput,
    horizon_gws: Sequence[int],
    projections: dict[int, PlayerProjection],
    weights: Sequence[float] = HORIZON_WEIGHTS,
) -> tuple[float, list[float]]:
    """Laskee 15 pelaajan joukkueen optimaalisen XI (+ kapteeni) xP:n koko horisontille.

    Returns:
        (painotettu_5gw_summa, kierroskohtaiset_xi_pisteet)
    """
    players = _extract_players(squad)
    per_gw_totals: list[float] = []
    weighted_total = 0.0

    for idx, gw in enumerate(horizon_gws):
        xp_lookup = {p.id: _player_gw_xp(p.id, gw, projections) for p in players}
        gw_total = _fast_xi_total_xp(players, gw, xp_lookup)
        per_gw_totals.append(gw_total)
        weighted_total += weights[idx] * gw_total

    return weighted_total, per_gw_totals


def is_transfer_1ft_legal(
    squad: Sequence[SquadPlayer],
    out_slot: SquadPlayer,
    in_player: Player,
    bank: int,
    max_per_team: int = MAX_PLAYERS_PER_TEAM,
) -> bool:
    """Tarkistaa yhden siirron laillisuuden (pelipaikka, uniikkius, budjetti, max 3/joukkue)."""
    if in_player.element_type != out_slot.player.element_type:
        return False

    current_ids = {s.player.id for s in squad}
    if out_slot.player.id not in current_ids or in_player.id in current_ids:
        return False

    if out_slot.selling_price + bank < in_player.now_cost:
        return False

    # Max 3 pelaajaa samasta joukkueesta siirron jälkeen
    team_count = sum(
        1
        for s in squad
        if s.player.id != out_slot.player.id and s.player.team == in_player.team
    )
    return (team_count + 1) <= max_per_team


def is_transfer_2_legal(
    squad: Sequence[SquadPlayer],
    out1: SquadPlayer,
    out2: SquadPlayer,
    in1: Player,
    in2: Player,
    bank: int,
    max_per_team: int = MAX_PLAYERS_PER_TEAM,
) -> bool:
    """Tarkistaa kahden siirron yhdistelmän laillisuuden.

    Sallii budjetin siirtämisen pelipaikkojen välillä, kunhan pelipaikkakiintiöt,
    yhdistetty budjetti ja max 3 pelaajaa / joukkue -sääntö täyttyvät.
    """
    if out1.player.id == out2.player.id or in1.id == in2.id:
        return False

    out_ids = {out1.player.id, out2.player.id}
    remaining_ids = {s.player.id for s in squad if s.player.id not in out_ids}
    if len(remaining_ids) != len(squad) - 2:
        return False
    if in1.id in remaining_ids or in2.id in remaining_ids:
        return False

    # Pelipaikkakiintiöiden täytyy säilyä muuttumattomina
    if sorted((out1.player.element_type, out2.player.element_type)) != sorted(
        (in1.element_type, in2.element_type)
    ):
        return False

    # Yhdistetty budjettitarkistus
    available_budget = out1.selling_price + out2.selling_price + bank
    required_cost = in1.now_cost + in2.now_cost
    if available_budget < required_cost:
        return False

    # Max 3 pelaajaa samasta joukkueesta
    team_counts = Counter(
        s.player.team for s in squad if s.player.id not in out_ids
    )
    team_counts[in1.team] += 1
    team_counts[in2.team] += 1
    return (
        team_counts[in1.team] <= max_per_team
        and team_counts[in2.team] <= max_per_team
    )


def prefilter_candidates(
    all_players: dict[int, Player],
    projections: dict[int, PlayerProjection],
    exclude_ids: set[int],
    gw1: int,
    top_n_per_pos: int = 15,
) -> dict[int, list[Player]]:
    """Esisuodattaa siirtoehdokkaat (top N pelaajaa per pelipaikka 5 kierroksen xP:n mukaan)."""
    by_pos: dict[int, list[Player]] = {1: [], 2: [], 3: [], 4: []}
    for player in all_players.values():
        if player.id in exclude_ids:
            continue
        if player.element_type not in by_pos:
            continue
        by_pos[player.element_type].append(player)

    filtered: dict[int, list[Player]] = {}
    for pos, plist in by_pos.items():
        plist.sort(
            key=lambda p: (
                -_player_5gw_xp(p.id, projections),
                -_player_gw_xp(p.id, gw1, projections),
                p.now_cost,
                p.id,
            )
        )
        filtered[pos] = plist[:top_n_per_pos]
    return filtered


def evaluate_1ft_transfers(
    squad: Sequence[SquadPlayer],
    bank: int,
    all_players: dict[int, Player],
    projections: dict[int, PlayerProjection],
    horizon_gws: Sequence[int],
    weights: Sequence[float] = HORIZON_WEIGHTS,
    top_n_per_pos: int = 15,
    top_k: int = 5,
    roll_threshold: float = DEFAULT_ROLL_THRESHOLD,
) -> tuple[list[TransferOption1FT], bool]:
    """Vertailee lailliset 1 FT -siirrot koko avauskokoonpanon 5 kierroksen xP-muutoksen kautta.

    Returns:
        (top_k_siirrot, roll_recommendation)
    """
    gw1 = horizon_gws[0]
    squad_players = [s.player for s in squad]
    squad_ids = {p.id for p in squad_players}

    baseline_5gw, baseline_per_gw = evaluate_squad_horizon(
        squad=squad_players,
        horizon_gws=horizon_gws,
        projections=projections,
        weights=weights,
    )

    candidates_by_pos = prefilter_candidates(
        all_players=all_players,
        projections=projections,
        exclude_ids=squad_ids,
        gw1=gw1,
        top_n_per_pos=top_n_per_pos,
    )

    # Esilaske kierroskohtaiset xP-sanakirjat nopeaa arviointia varten
    relevant_ids = squad_ids | {
        p.id for plist in candidates_by_pos.values() for p in plist
    }
    gw_xp_maps = [
        {pid: _player_gw_xp(pid, gw, projections) for pid in relevant_ids}
        for gw in horizon_gws
    ]

    options: list[TransferOption1FT] = []
    for idx_out, out_slot in enumerate(squad):
        pos = out_slot.player.element_type
        for in_player in candidates_by_pos.get(pos, []):
            if not is_transfer_1ft_legal(squad, out_slot, in_player, bank):
                continue

            new_players = list(squad_players)
            new_players[idx_out] = in_player

            new_5gw = 0.0
            new_gw1 = 0.0
            for gw_idx, xp_map in enumerate(gw_xp_maps):
                gw_total = _fast_xi_total_xp(new_players, horizon_gws[gw_idx], xp_map)
                if gw_idx == 0:
                    new_gw1 = gw_total
                new_5gw += weights[gw_idx] * gw_total

            net_ev = round(new_5gw - baseline_5gw, 2)
            gw1_delta = round(new_gw1 - baseline_per_gw[0], 2)
            cost_diff = round((in_player.now_cost - out_slot.selling_price) / 10.0, 1)

            options.append(
                TransferOption1FT(
                    out_player=out_slot.player,
                    in_player=in_player,
                    selling_price=out_slot.selling_price,
                    buy_price=in_player.now_cost,
                    cost_diff=cost_diff,
                    net_ev_5gw=net_ev,
                    gw1_delta=gw1_delta,
                )
            )

    options.sort(
        key=lambda o: (
            -o.net_ev_5gw,
            -o.gw1_delta,
            o.cost_diff,
            o.in_player.id,
            o.out_player.id,
        )
    )

    best_ev = options[0].net_ev_5gw if options else 0.0
    roll_recommendation = (len(options) == 0) or (best_ev < roll_threshold)
    return options[:top_k], roll_recommendation


def calculate_payback_gws(
    per_gw_deltas: Sequence[float],
    hit_cost: float,
) -> Optional[float]:
    """Laskee -4-osuman takaisinmaksuajan kierroksina.

    - Jos `hit_cost <= 0`, palauttaa `0.0`.
    - Jos kumulatiivinen hyöty saavuttaa osuman hinnan horisontin sisällä,
      palauttaa tarkan (lineaarisesti interpoloidun) kierrosmäärän.
    - Jos osuma ei maksa itseään takaisin horisontin aikana, palauttaa `None`.
    """
    if hit_cost <= 0.0:
        return 0.0

    cumulative = 0.0
    for idx, delta in enumerate(per_gw_deltas):
        next_cum = cumulative + delta
        if next_cum >= hit_cost and delta > 0.0:
            needed = max(0.0, hit_cost - cumulative)
            fraction = needed / delta
            return round(idx + fraction, 2)
        cumulative = next_cum
    return None


def evaluate_2_transfers(
    squad: Sequence[SquadPlayer],
    bank: int,
    free_transfers: int,
    all_players: dict[int, Player],
    projections: dict[int, PlayerProjection],
    horizon_gws: Sequence[int],
    weights: Sequence[float] = HORIZON_WEIGHTS,
    top_n_per_pos: int = 12,
    top_k: int = 5,
) -> list[TransferOption2]:
    """Etsii parhaat 2 pelaajan siirtoyhdistelmät (-4-osuma huomioiden).

    Sallii budjetin siirtämisen pelipaikkojen välillä (esim. kallis FWD + halpa MID ->
    halpa FWD + kallis MID), kunhan pelipaikkakiintiöt ja 3 pelaajaa/joukkue -sääntö säilyvät.
    """
    gw1 = horizon_gws[0]
    squad_players = [s.player for s in squad]
    squad_ids = {p.id for p in squad_players}

    hit_cost = float(max(0, 2 - free_transfers) * 4)

    baseline_5gw, baseline_per_gw = evaluate_squad_horizon(
        squad=squad_players,
        horizon_gws=horizon_gws,
        projections=projections,
        weights=weights,
    )

    candidates_by_pos = prefilter_candidates(
        all_players=all_players,
        projections=projections,
        exclude_ids=squad_ids,
        gw1=gw1,
        top_n_per_pos=top_n_per_pos,
    )

    relevant_ids = squad_ids | {
        p.id for plist in candidates_by_pos.values() for p in plist
    }
    gw_xp_maps = [
        {pid: _player_gw_xp(pid, gw, projections) for pid in relevant_ids}
        for gw in horizon_gws
    ]

    options: list[TransferOption2] = []
    indexed_squad = list(enumerate(squad))

    for (idx1, out1), (idx2, out2) in combinations(indexed_squad, 2):
        pos1 = out1.player.element_type
        pos2 = out2.player.element_type
        available_budget = out1.selling_price + out2.selling_price + bank

        # Rakenna ehdokasparit ilman turhia duplikaatteja
        if pos1 == pos2:
            cands = candidates_by_pos.get(pos1, [])
            cand_pairs = list(combinations(cands, 2))
        else:
            cands1 = candidates_by_pos.get(pos1, [])
            cands2 = candidates_by_pos.get(pos2, [])
            cand_pairs = [(c1, c2) for c1 in cands1 for c2 in cands2]

        # Joukkuekohtaiset laskurit jäljelle jääville 13 pelaajalle
        out_ids = {out1.player.id, out2.player.id}
        rem_team_counts = Counter(
            s.player.team for s in squad if s.player.id not in out_ids
        )

        for in1, in2 in cand_pairs:
            # Nopea budjettitarkistus ennen joukkue- ja XI-laskentaa
            if in1.now_cost + in2.now_cost > available_budget:
                continue

            # Nopea max 3 / joukkue -tarkistus
            if in1.team == in2.team:
                if rem_team_counts[in1.team] + 2 > MAX_PLAYERS_PER_TEAM:
                    continue
            else:
                if (
                    rem_team_counts[in1.team] + 1 > MAX_PLAYERS_PER_TEAM
                    or rem_team_counts[in2.team] + 1 > MAX_PLAYERS_PER_TEAM
                ):
                    continue

            new_players = list(squad_players)
            new_players[idx1] = in1
            new_players[idx2] = in2

            new_5gw = 0.0
            per_gw_deltas: list[float] = []
            for gw_idx, xp_map in enumerate(gw_xp_maps):
                gw_total = _fast_xi_total_xp(new_players, horizon_gws[gw_idx], xp_map)
                new_5gw += weights[gw_idx] * gw_total
                per_gw_deltas.append(gw_total - baseline_per_gw[gw_idx])

            net_ev = round((new_5gw - baseline_5gw) - hit_cost, 2)
            payback = calculate_payback_gws(per_gw_deltas, hit_cost)
            cost_diff = round(
                ((in1.now_cost + in2.now_cost) - (out1.selling_price + out2.selling_price))
                / 10.0,
                1,
            )

            options.append(
                TransferOption2(
                    out_players=(out1.player, out2.player),
                    in_players=(in1, in2),
                    hit_cost=hit_cost,
                    net_ev_5gw=net_ev,
                    payback_gws=payback,
                    cost_diff=cost_diff,
                )
            )

    options.sort(
        key=lambda o: (
            -o.net_ev_5gw,
            o.payback_gws if o.payback_gws is not None else 999.0,
            o.cost_diff,
            o.in_players[0].id,
            o.in_players[1].id,
        )
    )
    return options[:top_k]


def evaluate_captain_options(
    squad: SquadInput,
    gw1: int,
    projections: dict[int, PlayerProjection],
    top_k: int = 4,
    differential_ownership_limit: float = DIFFERENTIAL_OWNERSHIP_LIMIT,
) -> list[CaptainOption]:
    """Laskee seuraavan kierroksen kapteeniehdokkaat (`safe_ev` ja `differential`).

    - `ceiling_score` kuvaa karkeaa kattopotentiaalia: painottaa hyökkäys-xP:tä
      (maalit/syötöt ja tuplakierroksen ottelumäärä) nollapelipisteitä enemmän.
    - Merkitsee matemaattisen ykkösen tagilla `safe_ev` ja parhaan matalamman
      omistajuuden vaihtoehdon tagilla `differential`.
    """
    players = _extract_players(squad)
    scored: list[tuple[Player, float, float, float]] = []

    for p in players:
        proj = projections.get(p.id)
        xp1 = proj.gw_xp.get(gw1, 0.0) if proj else 0.0
        att1 = proj.gw_attack_xp.get(gw1, 0.0) if proj else 0.0
        cs1 = proj.gw_cs_xp.get(gw1, 0.0) if proj else 0.0
        fx_cnt = proj.gw_fixture_count.get(gw1, 0) if proj else 0

        dgw_bonus = 1.5 * max(0, fx_cnt - 1)
        ceiling = xp1 + 0.85 * att1 + 0.25 * cs1 + dgw_bonus
        scored.append(
            (
                p,
                round(xp1, 2),
                round(ceiling, 2),
                round(p.selected_by_percent, 1),
            )
        )

    scored.sort(key=lambda row: (-row[1], -row[2], row[0].id))
    if not scored:
        return []

    safe_row = scored[0]
    remaining = scored[1:]

    # Etsi paras differential-ehdokas (omistajuus < 20 %, tarvittaessa matalin omistajuus kärjestä)
    diff_candidates = [r for r in remaining if r[3] < differential_ownership_limit]
    if diff_candidates:
        diff_row = diff_candidates[0]
    elif remaining:
        # Jos kaikki kärkipelaajat ovat >20 % omistettuja, valitse matalimman omistajuuden top-ehdokas
        diff_row = min(remaining[:6], key=lambda r: (r[3], -r[1], r[0].id))
    else:
        diff_row = None

    selected_rows: list[tuple[Player, float, float, float]] = [safe_row]
    selected_ids = {safe_row[0].id}

    if diff_row is not None and diff_row[0].id not in selected_ids:
        selected_rows.append(diff_row)
        selected_ids.add(diff_row[0].id)

    for row in remaining:
        if len(selected_rows) >= top_k:
            break
        if row[0].id not in selected_ids:
            selected_rows.append(row)
            selected_ids.add(row[0].id)

    # Järjestä lopulliset ehdokkaat xP:n mukaan, mutta säilytä tagit
    diff_id = diff_row[0].id if diff_row is not None else None
    safe_id = safe_row[0].id

    # Etsi korkeimman ceiling_scoren untagged-ehdokas mahdolliselle 'high_ceiling'-tagille
    untagged = [r for r in selected_rows if r[0].id not in {safe_id, diff_id}]
    best_ceiling_id = (
        max(untagged, key=lambda r: (r[2], r[1], -r[0].id))[0].id
        if untagged
        else None
    )

    selected_rows.sort(key=lambda r: (-r[1], -r[2], r[0].id))
    result: list[CaptainOption] = []
    for player, xp1, ceiling, ownership in selected_rows:
        if player.id == safe_id:
            tag = "safe_ev"
        elif player.id == diff_id:
            tag = "differential"
        elif player.id == best_ceiling_id and ceiling >= safe_row[2] * 0.9:
            tag = "high_ceiling"
        else:
            tag = "contender"

        result.append(
            CaptainOption(
                player=player,
                xp_gw1=xp1,
                ceiling_score=ceiling,
                ownership=ownership,
                tag=tag,
            )
        )
    return result
