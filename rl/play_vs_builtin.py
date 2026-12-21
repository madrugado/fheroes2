"""Whole games: our agent playing one color against the built-in AI on the other colors.

For every seed the engine plays one CONTROL game (every player on the built-in AI, both agent
channels open and answered with the built-in choice) and, for every requested color, one
TREATMENT game where that color is played by our agent: strategic decisions by --strategy
(builtin = the built-in choice) and its battle units by --battle (mcts: search in the synced
replica, optionally with a trained network). The opponents' battle units move by the built-in
battle AI (taken from the replica's "suggest" so the replica stays in sync; see
battle_agent.BattleAgentRunner._builtin_move). FHEROES2_AUTO_PLAYTEST_SEED makes the pair
comparable; the verdict per (seed, color) is strategy_bench's (outcome, castles, army strength).

Games run one after another (a treatment game runs two engines: the game and the replica).

Usage:
    rl/.venv/bin/python rl/play_vs_builtin.py --map 2kings.mp2 --days 30 --seeds 1-3 \\
        --battle mcts --model rl/models/az_battle_expert_v3.pt --sims 32
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

sys.path.insert( 0, os.path.dirname( os.path.abspath( __file__ ) ) )

from game_agent import GameAgent  # noqa: E402
from harvest_battles import parse_seeds  # noqa: E402
from strategy_bench import compare, player_stats, summarize  # noqa: E402
from strategy_policies import DEFAULT_MODEL, NOTHING, STRATEGY_POLICIES, ForColor, PerColor, builtin_policy, make_strategy_policy  # noqa: E402


def play_game( args, seed: int, color: str | None, model ) -> tuple[dict, dict]:
    """One seeded game; color None = control. Returns (game_end, battle statistics of our color).
    With --opponent-model every other color (and every color of the control game) is played by that
    strategic net instead of the built-in AI."""
    spec = args.rule if args.strategy == "rule" else args.strategy_model
    ours = None
    if color is not None:
        if getattr( args, "search_critic", None ):
            from strategy_search import SearchPolicy

            ours = SearchPolicy( args, seed, color )
        else:
            ours = make_strategy_policy( args.strategy, random.Random( seed ), spec, args.strategy_margin, args.threads, args.bf16, args.strategy_view )
    if ours is not None and args.strategy == "net":
        ours.builtin_kinds = frozenset( k for k in args.strategy_builtin_kinds.split( "," ) if k )
        ours.trace = [] if args.strategy_trace or getattr( args, "castle_trace", False ) else None
    policy = ours
    if args.opponent_model:
        opponent = make_strategy_policy( "net", random.Random( seed ), args.opponent_model, threads=args.threads, bf16=args.bf16 )
        strategy = PerColor( {color: ours} if ours is not None else {}, default=opponent )
    else:
        strategy = builtin_policy if ours is None else ForColor( ours, color )
    battle = "planner" if color is None else args.battle

    from castle_position import CastleTrace

    traces = {}
    turns = {}

    def observe( ctx ):
        player = ctx["p"]
        if color is not None and player != color:
            return
        if ctx.get( "ev" ) == "turn_context":
            turns[player] = ctx
        if player not in traces:
            traces[player] = CastleTrace()
        traces[player].observe( {**turns.get( player, {} ), **ctx} )

    agent = GameAgent(
        on_position=observe if getattr( args, "castle_trace", False ) else None,
        strategy_policy=strategy,
        extra_env={"FHEROES2_AUTO_PLAYTEST_SEED": str( seed ),
                   # A whole-game plan of the AI for our color only (src/fheroes2/ai/ai_plan.h).
                   **( {"FHEROES2_PLAN": f"color={color},{args.plan}"} if args.plan and color is not None else {} )},
        binary=args.binary,
        map_name=args.map,
        days=args.days,
        playthroughs=1,
        policy=battle,
        model=model,
        sims=args.sims,
        seed=seed,
        battle_color=color,
    )
    records: list[dict] = []
    try:
        summaries = agent.run( on_record=records.append )
    finally:
        agent.close()
    if not summaries:
        raise RuntimeError( f"seed {seed}, color {color}: no game_end" )

    if args.strategy_trace and getattr( policy, "trace", None ) is not None:
        with open( args.strategy_trace, "a" ) as out:
            for entry in policy.trace:
                out.write( json.dumps( {"seed": seed, "color": color, **entry}, separators=( ",", ":" ) ) + "\n" )
    ours = [r for r in records if "cur" in r and r.get( "own" )]
    stats = {
        "battle_decisions": len( ours ),
        "desynced": sum( 1 for r in ours if r.get( "replica_synced" ) is False ),
    }
    if getattr( args, "castle_trace", False ):
        final = player_stats( summaries[-1] )
        stats["castles"] = {c: trace.summary( final[c]["k"] ) for c, trace in traces.items() if c in final}
        stats["decisions"] = {}
        for entry in getattr( policy, "trace", None ) or []:
            if entry["bi"] is None or entry["forced"]:
                continue
            row = stats["decisions"].setdefault( entry["kind"], {"n": 0, "matches": 0, "skips": 0, "builtin_skips": 0} )
            row["n"] += 1
            row["matches"] += int( entry["pick"] == entry["bi"] )
            row["skips"] += int( entry["po"] == NOTHING )
            row["builtin_skips"] += int( entry["bo"] == NOTHING )
    if hasattr( policy, "searches" ):
        stats["searches"] = policy.searches
        if getattr( args, "search_labels", None ):
            with open( args.search_labels, "a" ) as out:
                for label in policy.labels:
                    out.write( json.dumps( label, separators=( ",", ":" ) ) + "\n" )
    return summaries[-1], stats


def main() -> None:
    parser = argparse.ArgumentParser( description="Our agent vs the built-in AI in whole games (paired by seed)" )
    parser.add_argument( "--binary", type=str, default="./fheroes2" )
    parser.add_argument( "--map", type=str, default="2kings.mp2" )
    parser.add_argument( "--days", type=int, default=30 )
    parser.add_argument( "--seeds", type=str, default="1-3" )
    parser.add_argument( "--colors", type=str, default="", help="comma-separated colors (default: every player)" )
    parser.add_argument( "--opponent-model", type=str, default=None,
                         help="strategic net checkpoint playing every other color (and the control game) instead of the built-in AI" )
    parser.add_argument( "--strategy", choices=list( STRATEGY_POLICIES ), default="builtin" )
    parser.add_argument( "--strategy-model", type=str, default=DEFAULT_MODEL )
    parser.add_argument( "--plan", type=str, default="",
                         help="engine-side plan for our color, e.g. champion=1,secondary_min=1 (FHEROES2_PLAN, ai_plan.h)" )
    parser.add_argument( "--rule", type=str, default="", help="--strategy rule: the plan, e.g. hire_after=10,army=50 (RulePolicy)" )
    parser.add_argument( "--strategy-margin", type=float, default=0.0,
                         help="--strategy net: leave the built-in answer only when the pick beats it by more than this probability" )
    parser.add_argument( "--strategy-view", choices=["full", "teacher", "student"], default="full",
                         help="--strategy net: what the net is shown (strategy_net.VIEWS; JOLT's student plays without the built-in AI)" )
    parser.add_argument( "--strategy-builtin-kinds", type=str, default="",
                         help="--strategy net: comma-separated query kinds answered with the built-in AI's option (diagnostic)" )
    parser.add_argument( "--castle-trace", action="store_true", help="include observed castle changes for both sides of each pair" )
    parser.add_argument( "--strategy-trace", type=str, default="",
                         help="--strategy net: append one JSON line per answered query (seed, color, kind, pick, built-in option, probabilities)" )
    parser.add_argument( "--battle", choices=["planner", "policy", "mcts"], default="mcts" )
    parser.add_argument( "--sims", type=int, default=32 )
    parser.add_argument( "--model", type=str, default=None, help="battle network checkpoint" )
    parser.add_argument( "--arch", choices=["resnet", "transformer"], default="resnet" )
    parser.add_argument( "--device", type=str, default="cpu" )
    parser.add_argument( "--threads", type=int, default=2, help="torch threads of the networks (1 per process when many run side by side)" )
    parser.add_argument( "--bf16", action="store_true", help="the strategic net in bf16 autocast (CPU with avx512_bf16; ~4x faster at 1 thread)" )
    parser.add_argument( "--out", type=str, default="rl/data" )
    parser.add_argument( "--tag", type=str, default="" )
    parser.add_argument( "--duel", action="store_true",
                         help="also score the end of the game like the strategic label (strategy_games.final_label: "
                              "won/lost, else the final duel with the handicap search): treatment minus control" )
    parser.add_argument( "--hero", action="store_true",
                         help="also the continuous hero label (with --duel): how much less army our strongest hero needs to win half of "
                              "the duels against ONE reference — the strongest rival hero of the CONTROL game — treatment minus control "
                              "in log2 units (strategy_games.equivalent_of; positive = stronger); not saturated where the duel is" )
    parser.add_argument( "--search-critic", help="frozen strategic value checkpoint for target lookahead" )
    parser.add_argument( "--search-days", type=int, default=2 )
    parser.add_argument( "--search-width", type=int, default=3 )
    parser.add_argument( "--search-limit", type=int, default=1, help="maximum target searches per game" )
    parser.add_argument( "--search-build-limit", type=int, default=0 )
    parser.add_argument( "--search-hire-limit", type=int, default=0 )
    parser.add_argument( "--search-labels", help="append searched decisions with exact pre-decision history for student SFT" )
    args = parser.parse_args()
    limits = ( args.search_limit, args.search_build_limit, args.search_hire_limit )
    if args.search_labels or args.search_build_limit or args.search_hire_limit:
        if not args.search_critic or args.strategy_view != "student":
            parser.error( "economic search and distillation require --search-critic and --strategy-view student" )
    if args.search_critic:
        if args.strategy != "net" or args.battle != "planner" or args.opponent_model or args.duel or args.bf16 or args.strategy_margin:
            parser.error( "search requires --strategy net --battle planner, built-in opponents, FP32, no duel or margin" )
        if args.search_width < 2 or args.search_days < 1 or min( limits ) < 0 or max( limits ) < 1:
            parser.error( "search requires width >= 2, days >= 1 and nonnegative limits with at least one active kind" )

    model = None
    if args.model:
        import torch

        from selfplay import load_policy_value

        torch.set_num_threads( args.threads )

        model = load_policy_value( args.model, args.arch, args.device )

    duel_env = None
    if args.duel:
        from engine_bridge import BattleEnv

        duel_env = BattleEnv( binary=args.binary, map_name=args.map )

    def final_duel( game_end: dict, color: str, seed: int ) -> float:
        # The strategic label's rule at the end of the game (strategy_games.final_label).
        from strategy_games import final_label

        results = {r["c"]: r for r in game_end.get( "results" ) or []}
        return final_label( duel_env, results, color, seed )

    def hero_difference( game_end: dict, control: dict, color: str, seed: int ) -> float:
        from strategy_games import equivalent_of, strongest_rival_hero

        treated = {r["c"]: r for r in game_end.get( "results" ) or []}
        base = {r["c"]: r for r in control.get( "results" ) or []}
        reference = strongest_rival_hero( base, color )
        return equivalent_of( duel_env, base, color, reference, seed ) - equivalent_of( duel_env, treated, color, reference, seed )

    pairs = []
    t0 = time.time()
    for seed in parse_seeds( args.seeds ):
        control, control_details = play_game( args, seed, None, model )
        control_stats = player_stats( control )
        colors = [c for c in args.colors.split( "," ) if c] or sorted( control_stats )
        print( f"seed {seed} control: day {control.get( 'day' )} "
               + ", ".join( f"{c} k{s['k']} str{s['str']}" for c, s in sorted( control_stats.items() ) ), flush=True )
        if not set( colors ).issubset( control_stats ):
            parser.error( f"{args.map} has colors {sorted( control_stats )}, requested {colors}" )
        for color in colors:
            game_end, stats = play_game( args, seed, color, model )
            pair = compare( control_stats[color], player_stats( game_end )[color] )
            if args.castle_trace:
                pair["control_stats"] = control_stats[color]
                pair["castles_control"] = control_details["castles"][color]
                pair["castles_agent"] = stats.pop( "castles" )[color]
            pair.update( seed=seed, color=color, changed=True, **stats )
            # Absolute results too (wins count, user 2026-10-26): ours and the control game's, 1 won / -1 lost / 0 open.
            pair["won"] = player_stats( game_end )[color]["outcome"]
            pair["control_won"] = control_stats[color]["outcome"]
            if duel_env is not None:
                ours_duel, control_duel = final_duel( game_end, color, seed ), final_duel( control, color, seed )
                pair["duel"] = ours_duel - control_duel
                pair["duel_ours"], pair["duel_control"] = ours_duel, control_duel  # > 0: our strongest hero wins the final duel
                if args.hero:
                    pair["hero"] = hero_difference( game_end, control, color, seed )
            pairs.append( pair )
            ours = player_stats( game_end )[color]
            print( f"seed {seed} {color}: {pair['verdict']} (outcome {pair['outcome']:+d}, castles {pair['k']:+d}, "
                   f"army {pair['str']:+.0f}, gold {pair['g']:+.0f}; ours k{ours['k']} str{ours['str']}; "
                   f"{stats['battle_decisions']} battle decisions, {stats['desynced']} desynced)", flush=True )

    if duel_env is not None:
        duel_env.close()

    summary = summarize( pairs )
    if duel_env is not None:
        from strategy_bench import bootstrap_ci

        duels = [p["duel"] for p in pairs]
        summary.update( mean_d_duel=round( sum( duels ) / len( duels ), 3 ), ci95_d_duel=bootstrap_ci( duels ),
                        duel_better=sum( 1 for d in duels if d > 0.05 ), duel_worse=sum( 1 for d in duels if d < -0.05 ) )
    summary.update( map=args.map, days=args.days, strategy=args.strategy, battle=args.battle, sims=args.sims,
                    model=args.model, seconds=round( time.time() - t0 ) )
    print( json.dumps( summary ) )

    os.makedirs( args.out, exist_ok=True )
    name = f"vs_builtin_{os.path.splitext( args.map )[0]}_{args.strategy}_{args.battle}{args.tag}.json"
    with open( os.path.join( args.out, name ), "w" ) as out:
        json.dump( {"summary": summary, "pairs": pairs}, out, indent=1 )


if __name__ == "__main__":
    main()
