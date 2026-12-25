"""Komentorivikäyttöliittymä (CLI) ja `gameweek_brief.json`-tiivistelmän generointi.

Ajettavuus:
    python -m src.main --team-id <TEAM_ID>
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from src.api import (
    FPLApiClient,
    build_squad,
    infer_free_transfers,
    load_overrides,
)
from src.models import Fixture, Player, PlayerProjection, SquadPlayer, Team
from src.optimizer import (
    DEFAULT_ROLL_THRESHOLD,
    evaluate_1ft_transfers,
    evaluate_2_transfers,
    evaluate_captain_options,
    solve_starting_xi,
)
from src.xp_model import HORIZON_WEIGHTS, build_player_projections

DEFAULT_TEAM_ID = 2818541
DEFAULT_OVERRIDES_PATH = Path("config/my_team_overrides.json")
DEFAULT_OUTPUT_PATH = Path("output/gameweek_brief.json")
DEFAULT_HORIZON = 5


def _format_player_label(player: Player, teams: dict[int, Team], with_pos: bool = False) -> str:
    """Muotoilee pelaajan tiiviiksi, AI-analyysiin sopivaksi nimeksi."""
    team_short = teams[player.team].short_name if player.team in teams else str(player.team)
    if with_pos:
        return f"{player.web_name} ({team_short}, {player.position_short})"
    return f"{player.web_name} ({team_short})"


def _serialize_lineup_player(
    player: Player,
    gw1: int,
    teams: dict[int, Team],
    projections: dict[int, PlayerProjection],
) -> dict[str, Any]:
    proj = projections.get(player.id)
    xp_gw1 = round(proj.gw_xp.get(gw1, 0.0), 2) if proj else 0.0
    xp_5gw = round(proj.weighted_xp_5gw, 2) if proj else 0.0
    fixtures_gw1 = proj.gw_fixture_labels.get(gw1, []) if proj else []
    team_short = teams[player.team].short_name if player.team in teams else str(player.team)

    return {
        "id": player.id,
        "player": player.web_name,
        "team": team_short,
        "position": player.position_short,
        "xp_gw1": xp_gw1,
        "xp_5gw": xp_5gw,
        "fixtures_gw1": fixtures_gw1 if fixtures_gw1 else ["BGW"],
    }


def collect_squad_flags(
    squad: Sequence[SquadPlayer],
    teams: dict[int, Team],
) -> list[dict[str, Any]]:
    """Kerää oman joukkueen loukkaantumis-, pelikielto- ja pelikuntohuomiot."""
    flags: list[dict[str, Any]] = []
    for slot in squad:
        p = slot.player
        is_flagged = (
            p.status != "a"
            or (
                p.chance_of_playing_next_round is not None
                and p.chance_of_playing_next_round < 100
            )
            or bool(p.news.strip())
        )
        if not is_flagged:
            continue
        flags.append(
            {
                "player": _format_player_label(p, teams),
                "status": p.status,
                "chance": (
                    p.chance_of_playing_next_round
                    if p.chance_of_playing_next_round is not None
                    else (100 if p.status == "a" else 0)
                ),
                "news": p.news,
            }
        )
    return flags


def generate_gameweek_brief(
    squad: Sequence[SquadPlayer],
    bank: int,
    free_transfers: int,
    all_players: dict[int, Player],
    teams: dict[int, Team],
    fixtures: Sequence[Fixture],
    target_gw: int,
    horizon: int = DEFAULT_HORIZON,
    roll_threshold: float = DEFAULT_ROLL_THRESHOLD,
) -> dict[str, Any]:
    """Suorittaa koko laskentaputken ja palauttaa `gameweek_brief.json`-rakenteen."""
    horizon_gws = list(range(target_gw, target_gw + horizon))
    weights = HORIZON_WEIGHTS[:horizon]

    projections = build_player_projections(
        players=all_players,
        teams=teams,
        fixtures=fixtures,
        start_gw=target_gw,
        horizon=horizon,
        weights=weights,
    )

    current_xi = solve_starting_xi(
        squad_15=squad,
        gw=target_gw,
        projections=projections,
    )

    flags = collect_squad_flags(squad=squad, teams=teams)

    top_1ft, roll_recommendation = evaluate_1ft_transfers(
        squad=squad,
        bank=bank,
        all_players=all_players,
        projections=projections,
        horizon_gws=horizon_gws,
        weights=weights,
        top_n_per_pos=15,
        top_k=5,
        roll_threshold=roll_threshold,
    )

    top_hit = evaluate_2_transfers(
        squad=squad,
        bank=bank,
        free_transfers=free_transfers,
        all_players=all_players,
        projections=projections,
        horizon_gws=horizon_gws,
        weights=weights,
        top_n_per_pos=12,
        top_k=5,
    )

    captain_options = evaluate_captain_options(
        squad=squad,
        gw1=target_gw,
        projections=projections,
        top_k=4,
    )

    brief: dict[str, Any] = {
        "meta": {
            "gw": target_gw,
            "horizon": horizon,
            "bank": round(bank / 10.0, 1),
            "free_transfers": free_transfers,
            "roll_recommendation": roll_recommendation,
        },
        "current_xi": {
            "total_xp_gw1": round(current_xi.total_xp, 2),
            "starters": [
                _serialize_lineup_player(p, target_gw, teams, projections)
                for p in current_xi.starters
            ],
            "captain": _format_player_label(current_xi.captain, teams),
            "vice_captain": _format_player_label(current_xi.vice_captain, teams),
            "bench_order": [
                _serialize_lineup_player(p, target_gw, teams, projections)
                for p in current_xi.bench_order
            ],
        },
        "flags": flags,
        "top_transfers_1ft": [
            {
                "out": _format_player_label(opt.out_player, teams, with_pos=True),
                "in": _format_player_label(opt.in_player, teams, with_pos=True),
                "cost_diff": opt.cost_diff,
                "net_ev_5gw": opt.net_ev_5gw,
                "gw1_delta": opt.gw1_delta,
            }
            for opt in top_1ft
        ],
        "top_transfers_hit": [
            {
                "out": [
                    _format_player_label(p, teams, with_pos=True)
                    for p in opt.out_players
                ],
                "in": [
                    _format_player_label(p, teams, with_pos=True)
                    for p in opt.in_players
                ],
                "hit_cost": opt.hit_cost,
                "net_ev_5gw": opt.net_ev_5gw,
                "payback_gws": opt.payback_gws,
            }
            for opt in top_hit
        ],
        "captain_options": [
            {
                "player": _format_player_label(opt.player, teams),
                "xp_gw1": opt.xp_gw1,
                "ceiling_score": opt.ceiling_score,
                "ownership": opt.ownership,
                "tag": opt.tag,
            }
            for opt in captain_options
        ],
    }
    return brief


def hours_until_deadline(
    deadline_time: str,
    now_utc: Optional[datetime] = None,
) -> Optional[float]:
    """Laskee kuinka monta tuntia on jäljellä FPL-kierroksen deadlineen."""
    if not deadline_time or not deadline_time.strip():
        return None
    try:
        normalized = deadline_time.strip().replace("Z", "+00:00")
        deadline_dt = datetime.fromisoformat(normalized)
        if deadline_dt.tzinfo is None:
            deadline_dt = deadline_dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None

    now = now_utc if now_utc is not None else datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return (deadline_dt - now).total_seconds() / 3600.0


def should_run_for_deadline(
    deadline_time: str,
    max_hours: float,
    now_utc: Optional[datetime] = None,
) -> tuple[bool, Optional[float]]:
    """Tarkistaa ollaanko `0 < tuntia_deadlineen <= max_hours` -ikkunassa."""
    hours = hours_until_deadline(deadline_time=deadline_time, now_utc=now_utc)
    if hours is None:
        return True, None
    return (0.0 < hours <= max_hours), hours


def is_gw_already_generated(output_path: Path, target_gw: int) -> bool:
    """Palauttaa True, jos `output_path` sisältää jo saman kierroksen (`target_gw`) tiivistelmän."""
    if not output_path.exists():
        return False
    try:
        with output_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return isinstance(data, dict) and data.get("meta", {}).get("gw") == target_gw
    except (OSError, json.JSONDecodeError):
        return False


def format_brief_markdown(brief: dict[str, Any], team_label: str = "") -> str:
    """Muotoilee tiiviin Markdown-yhteenvedon GitHub Actions Step Summarya varten."""
    meta = brief["meta"]
    xi = brief["current_xi"]
    flags = brief["flags"]
    t1 = brief["top_transfers_1ft"]
    t2 = brief["top_transfers_hit"]
    caps = brief["captain_options"]

    rec = "ROLL" if meta["roll_recommendation"] else "SIIRTO"
    heading = f"## FPL GW{meta['gw']} Brief" + (f" – {team_label}" if team_label else "")
    lines = [
        heading,
        "",
        f"- **XI xP (GW{meta['gw']}):** `{xi['total_xp_gw1']}` | **Kapteeni:** `{xi['captain']}` (VC: `{xi['vice_captain']}`)",
        f"- **Pankki:** `£{meta['bank']}m` | **Vapaat siirrot:** `{meta['free_transfers']}` | **Suositus:** **{rec}**",
        "",
    ]

    if flags:
        lines.append("### Pelikuntohuomiot")
        for f in flags:
            lines.append(f"- **{f['player']}** (`{f['status']}`, {f['chance']}%): {f['news'] or 'Ei lisätietoa'}")
        lines.append("")

    if t1:
        lines.append("### Top 1 FT -siirrot")
        lines.append("| Ulos | Sisään | Hintaero | 5 GW EV | GW1 Δ |")
        lines.append("| --- | --- | ---: | ---: | ---: |")
        for opt in t1[:5]:
            lines.append(
                f"| {opt['out']} | {opt['in']} | {opt['cost_diff']:+.1f}m | {opt['net_ev_5gw']:+.2f} | {opt['gw1_delta']:+.2f} |"
            )
        lines.append("")

    if t2:
        lines.append("### Top 2 siirtoa / -4")
        lines.append("| Ulos | Sisään | Osuma | 5 GW EV | Takaisinmaksu (GW) |")
        lines.append("| --- | --- | ---: | ---: | ---: |")
        for opt in t2[:5]:
            pb = f"{opt['payback_gws']:.2f}" if opt["payback_gws"] is not None else "—"
            lines.append(
                f"| {', '.join(opt['out'])} | {', '.join(opt['in'])} | -{opt['hit_cost']:.0f} | {opt['net_ev_5gw']:+.2f} | {pb} |"
            )
        lines.append("")

    if caps:
        lines.append("### Kapteenivaihtoehdot")
        lines.append("| Pelaaja | GW1 xP | Ceiling | Omistajuus | Tag |")
        lines.append("| --- | ---: | ---: | ---: | --- |")
        for c in caps:
            lines.append(
                f"| {c['player']} | {c['xp_gw1']:.2f} | {c['ceiling_score']:.2f} | {c['ownership']:.1f}% | `{c['tag']}` |"
            )
        lines.append("")

    return "\n".join(lines)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Jäsentää komentoriviargumentit."""
    parser = argparse.ArgumentParser(
        description="FPL-päätöksentekomoottori (Vaihe 1: MVP) – generoi gameweek_brief.json-tiivistelmän."
    )
    parser.add_argument(
        "--team-id",
        type=int,
        default=None,
        help=(
            "FPL-joukkueen ID (ylikirjoittaa my_team_overrides.json-tiedoston "
            f"team_id:n; oletus: {DEFAULT_TEAM_ID})."
        ),
    )
    parser.add_argument(
        "--overrides",
        type=Path,
        default=DEFAULT_OVERRIDES_PATH,
        help=f"Polku ylikirjoitustiedostoon (oletus: {DEFAULT_OVERRIDES_PATH}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Polku tulostettavaan JSON-tiedostoon (oletus: {DEFAULT_OUTPUT_PATH}).",
    )
    parser.add_argument(
        "--roll-threshold",
        type=float,
        default=DEFAULT_ROLL_THRESHOLD,
        help=f"1 FT -rollauksen xP-kynnysarvo (oletus: {DEFAULT_ROLL_THRESHOLD}).",
    )
    parser.add_argument(
        "--free-transfers",
        type=int,
        default=None,
        help="Ylikirjoita tulevan kierroksen vapaat siirrot (1–5).",
    )
    parser.add_argument(
        "--only-before-deadline-hours",
        type=float,
        default=None,
        help=(
            "Aja laskenta vain, jos tulevan kierroksen deadlineen on enintään N tuntia "
            "(esim. 25.0 älykästä päivittäistä ajastusta varten)."
        ),
    )
    parser.add_argument(
        "--skip-existing-gw",
        action="store_true",
        help="Ohita ajo, jos tulostiedosto sisältää jo tulevan kierroksen tiivistelmän.",
    )
    parser.add_argument(
        "--summary-md",
        type=Path,
        default=None,
        help="Valinnainen polku Markdown-yhteenvedolle (esim. $GITHUB_STEP_SUMMARY).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Sovelluksen pääfunktio."""
    args = parse_args(argv)
    overrides = load_overrides(args.overrides)

    team_id = (
        args.team_id
        if args.team_id is not None
        else (overrides.team_id if overrides.team_id is not None else DEFAULT_TEAM_ID)
    )

    client = FPLApiClient()
    bootstrap = client.fetch_bootstrap_static()

    # Älykäs deadline-ikkunan ja duplikaattiajon tarkistus (ajastettuja ajoja varten)
    next_event = next((e for e in bootstrap.events if e.id == bootstrap.next_gw), None)
    if args.only_before_deadline_hours is not None and next_event is not None:
        in_window, hours_left = should_run_for_deadline(
            deadline_time=next_event.deadline_time,
            max_hours=args.only_before_deadline_hours,
        )
        if not in_window:
            hours_str = f"{hours_left:.1f} h" if hours_left is not None else "tuntematon"
            print(
                f"Ohitetaan ajo: GW{bootstrap.next_gw} deadlineen on {hours_str} "
                f"(raja <= {args.only_before_deadline_hours:.1f} h)."
            )
            return 0

    output_path: Path = args.output
    if args.skip_existing_gw and is_gw_already_generated(output_path, bootstrap.next_gw):
        print(
            f"Ohitetaan ajo: GW{bootstrap.next_gw} tiivistelmä löytyy jo tiedostosta {output_path}."
        )
        return 0

    fixtures = client.fetch_fixtures()
    picks_data = client.fetch_entry_picks(team_id=team_id, gw=bootstrap.current_gw)
    if (picks_data.active_chip or "").lower() == "freehit" and bootstrap.current_gw > 1:
        # Free Hit -kierroksen jälkeen pysyvä joukkue palautuu edelliseltä kierrokselta
        picks_data = client.fetch_entry_picks(team_id=team_id, gw=bootstrap.current_gw - 1)
    transfers = client.fetch_entry_transfers(team_id=team_id)
    team_name, manager_name = client.fetch_entry_summary_optional(team_id)
    team_label = (
        f"{team_name} ({manager_name}, #{team_id})"
        if team_name and manager_name
        else (f"{team_name} (#{team_id})" if team_name else f"#{team_id}")
    )

    # Päättele vapaat siirrot, ellei niitä ole ylikirjoitettu
    if args.free_transfers is not None:
        free_transfers = max(1, min(5, args.free_transfers))
    elif overrides.free_transfers is not None:
        free_transfers = overrides.free_transfers
    else:
        chips_by_gw, event_transfers_by_gw = client.fetch_entry_history_optional(team_id)
        free_transfers = infer_free_transfers(
            transfers=transfers,
            current_gw=bootstrap.current_gw,
            chips_by_gw=chips_by_gw or None,
            event_transfers_by_gw=event_transfers_by_gw or None,
        )

    squad = build_squad(
        picks_data=picks_data,
        players=bootstrap.players,
        transfers=transfers,
        override_selling_prices=overrides.selling_prices,
    )

    brief = generate_gameweek_brief(
        squad=squad,
        bank=picks_data.bank,
        free_transfers=free_transfers,
        all_players=bootstrap.players,
        teams=bootstrap.teams,
        fixtures=fixtures,
        target_gw=bootstrap.next_gw,
        horizon=DEFAULT_HORIZON,
        roll_threshold=args.roll_threshold,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(brief, fh, ensure_ascii=False, indent=2)

    if args.summary_md is not None:
        args.summary_md.parent.mkdir(parents=True, exist_ok=True)
        with args.summary_md.open("a", encoding="utf-8") as fh:
            fh.write(format_brief_markdown(brief, team_label=team_label) + "\n")

    meta = brief["meta"]
    xi = brief["current_xi"]
    print(
        f"[{team_label}] GW{meta['gw']} tiivistelmä kirjoitettu -> {output_path} | "
        f"XI xP: {xi['total_xp_gw1']} | C: {xi['captain']} | "
        f"Bank: £{meta['bank']}m | FT: {meta['free_transfers']} | "
        f"Suositus: {'ROLL' if meta['roll_recommendation'] else 'SIIRTO'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
