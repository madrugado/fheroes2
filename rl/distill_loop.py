"""Resumable champion/challenger distillation. Run from the engine directory."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import statistics

from distill_critic import refresh
from strategy_bench import bootstrap_ci
from strategy_distill import collect, game, run_step
from strategy_experiment import compare_pairs, read_pairs, STAGES


def record( root, event, **fields ):
    row = dict( utc=datetime.now( timezone.utc ).isoformat(), event=event, **fields )
    with ( root / "registry.jsonl" ).open( "a" ) as out:
        out.write( json.dumps( row, default=str ) + "\n" )
        out.flush()
        os.fsync( out.fileno() )
    print( row["utc"], event, fields.get( "round", "" ), fields.get( "best", "" ), flush=True )


def summary( rows ):
    return dict( games=len( rows ), wins=sum( r["won"] == 1 for r in rows ),
                 losses=sum( r["won"] == -1 for r in rows ), builtin_wins=sum( r["control_won"] == 1 for r in rows ) )


def history( cfg, root, source, events ):
    """Import completed reports once, including series predating the loop."""
    for name in ( *STAGES, "search-5", "search-10", "search-7d", "student", "economic-search" ):
        folder = Path( cfg["out"] ) if name in STAGES else Path( "search_budget" ) if name.startswith( "search-" ) else source
        folder /= name
        if any( e.get( "experiment" ) == name and e["event"] == "imported" for e in events ):
            continue
        try:
            maps = {m: read_pairs( folder, m ) for m in cfg["maps"]}
        except FileNotFoundError:
            if name == "economic-search" and folder.exists():
                record( root, "in_progress", experiment=name, reports=folder, seeds=cfg["seeds"],
                        completed_map_seeds=len( list( folder.glob( "*/eval_*.done" ) ) ) )
            continue
        record( root, "imported", experiment=name, reports=folder, seeds=cfg["seeds"], days=cfg["days"],
                by_map={m: summary( rows ) for m, rows in maps.items()},
                **summary( sum( maps.values(), [] ) ) )


def battle( model, setups, count, seed ):
    import torch
    from gate import paired_gate
    from transformer_model import load_checkpoint

    torch.set_num_threads( 2 )
    with torch.no_grad():
        net = load_checkpoint( str( model ), "cpu" )
        net.eval()
        result = paired_gate( [setups], count, 0, net, seed, default_map="Battlefi.mp2" )
    if result["pairs"] != 2 * count:
        raise ValueError( "incomplete battle gate" )
    return result


def decide( old, new, gates, seeds ):
    stats = {m: compare_pairs( new[m], old[m] ) for m in old}
    a, b = gates
    if a["pairs"] != b["pairs"] or a["builtin_wins"] != b["builtin_wins"]:
        raise ValueError( "battle control mismatch" )
    # Resample whole seeds, keeping all maps and colors together.
    def score( maps, seed ):
        return statistics.fmean( statistics.fmean( r["won"] for r in rows if r["seed"] == seed )
                                 for rows in maps.values() )

    delta = [score( new, s ) - score( old, s ) for s in seeds]
    ci = bootstrap_ci( delta )
    parent, candidate = [summary( sum( maps.values(), [] ) ) for maps in ( old, new )]
    checks = dict( outcome=ci[0] > 0, wins=candidate["wins"] >= parent["wins"], battles=b["wins"] >= a["wins"] )
    return dict( promote=all( checks.values() ), checks=checks, delta=statistics.fmean( delta ), ci95=ci,
                 parent=parent, candidate=candidate, by_map=stats, battles=gates )


def apply_duel_gate( result, direct ):
    """Require a non-losing series. Allow a clear paired win within fixed regression limits."""
    if direct["games"] != 32:
        raise ValueError( "incomplete duel series" )
    old, new = result["battles"]
    strong = ( direct["wins"] > direct["losses"] and direct["better_pairs"] > direct["worse_pairs"]
               and direct["sign_p"] < 0.05 )
    safe = ( result["ci95"][1] >= 0 and result["delta"] >= -0.02
             and result["candidate"]["wins"] >= result["parent"]["wins"] - 2
             and round( new["wins"] * new["pairs"] ) >= round( old["wins"] * old["pairs"] ) - 1 )
    standard = all( result["checks"].values() ) and direct["wins"] >= direct["losses"]
    result.update( duels=direct, strong_duel=strong, within_limits=safe, promote=standard or ( strong and safe ),
                   route="standard" if standard else "duel" if strong and safe else "reject" )


TRIALS = ( "H2", "H4", "H6" )


def next_trial( decisions, patience ):
    """After a plateau try each remaining change once, continuing from the winning recipe."""
    active = [d["trial"] for d in decisions if d.get( "trial" ) and d["promote"]]
    attempted = [d["trial"] for d in decisions if d.get( "trial" )]
    if not patience or streak( decisions ) < patience:
        return active, None
    return active, next( ( t for t in TRIALS if t not in attempted ), "pause" )


def recipe( cfg, source, changes ):
    settings = dict( teacher_days=4 if "H6" in changes else 2, temperature=0.02 if "H4" in changes else 0 )
    if "H2" in changes:
        colors = {m: sorted( {r["color"] for r in read_pairs( source / "student", m )} ) for m in cfg["maps"]}
        if len( colors ) != 3 or any( len( c ) != 4 for c in colors.values() ):
            raise ValueError( "expected three maps with four colors each" )
        settings["teacher_schedule"] = [( m, colors[m][i] ) for i in range( 4 ) for m in colors]
    return settings


def cycle( cfg, root, n, best, setups ):
    dest = root / f"round-{n:05d}"
    dest.mkdir( exist_ok=True )
    start = 300000 + 100 * n
    train, test = list( range( start, start + 48 ) ), list( range( start + 48, start + 60 ) )
    candidate = dest / "student.pt"
    stage = "start"
    parent_critic = Path( cfg.get( "parent_critic", Path( cfg["out"] ) / "spatial/critic.pt" ) )
    critic = parent_critic

    def log( event, **kwargs ):
        record( root, event, round=n, stage=stage, **kwargs )

    try:
        log( "started", trial=cfg.get( "trial" ), recipe=cfg.get( "recipe" ), parent=best, parent_critic=parent_critic, candidate=candidate, train=train, test=test, gate_seed=start, setups=20,
             search=dict( target=10, build=5, hire=5, width=3, days=cfg.get( "teacher_days", 2 ) ), lr=5e-6, epochs=1, batch=4, training_seed=7 )
        if shutil.disk_usage( root ).free < 5 * 1024**3:
            raise RuntimeError( "less than 5 GiB free" )
        gates, games = [], []
        for role, model in ( ( "parent", best ), ( "candidate", candidate ) ):
            if role == "candidate":
                if cfg.get( "critic_colors" ):
                    stage = "critic"
                    log( "started_stage" )
                    critic = refresh( cfg, dest / "value", best, parent_critic, start + 60, cfg["critic_colors"], log )
                    log( "completed_stage", critic=critic )
                stage = "collect"
                log( "started_stage" )
                spatial = dest / "spatial"
                spatial.mkdir( exist_ok=True )
                for file, path in ( ( "actor.pt", best ), ( "critic.pt", critic ) ):
                    link = spatial / file
                    if not link.is_symlink():
                        link.symlink_to( path.resolve( strict=True ) )
                    if not link.samefile( path ):
                        raise ValueError( "teacher changed" )
                collect( dict( cfg, out=str( dest ) ), dest, train )
                with ( dest / "teacher.jsonl" ).open() as data:
                    log( "completed_stage", examples=sum( 1 for _ in data ) )
                data = dest / "teacher.jsonl"
                archive_values = None
                if cfg.get( "archive_opponents" ):
                    from research_archive import collect as collect_archive
                    from research_confirm import confirm_file
                    stage = "archive"
                    def archive_log( event, **fields ):
                        log( event, **fields )
                    extra, archive_values = collect_archive( best, cfg["archive_opponents"],
                        range( 700000 + 100*n, 700000 + 100*n + 8 ), 60, dest / "archive", archive_log )
                if cfg.get( "confirm" ):
                    from research_confirm import confirm_file
                    stage = "confirm"
                    confirmed = dest / "confirmed.jsonl"
                    confirm_file( data, confirmed, best, log, plan=cfg.get( "plan", "" ) )
                    data = confirmed
                if cfg.get( "replay_paths" ):
                    from research_variants import prepare
                    stage = "replay"
                    counts = prepare( [data], cfg["replay_paths"], dest / "mixed.jsonl", cfg.get( "min_margin", 0. ),
                                      cfg.get( "replay_fraction", .25 ) )
                    log( "completed_stage", **counts )
                    data = dest / "mixed.jsonl"
                stage = "train"
                log( "started_stage" )
                joint = []
                if cfg.get( "joint_value" ):
                    labels = dest / "value/train.jsonl"
                    if not labels.is_file():
                        raise ValueError( "joint training requires critic training trajectories" )
                    joint = ["--value-data", labels, "--value-label", "hero", "--value-scale", 10,
                             "--value-weight", cfg.get( "joint_weight", .1 )]
                if archive_values:
                    if joint:
                        raise ValueError( "combine archive and critic trajectories before joint training" )
                    joint = ["--value-data", archive_values, "--value-label", "hero", "--value-scale", 10,
                             "--value-weight", .1]
                    if extra.stat().st_size:
                        joint += ["--sft-data", extra, "--sft-weight", .1]
                run_step( dest, "distill", ["rl/train_strategy_net.py", "sft", "--data", data, *joint,
                                            "--model", best, "--search-temperature", cfg.get( "temperature", 0 ), "--batch", 4, "--epochs", 1, "--training-seed", cfg.get( "training_seed", 7 ),
                                            "--threads", 2, "--lr", cfg.get( "lr", 5e-6 ), "--out", candidate] )
                log( "completed_stage", bytes=candidate.stat().st_size )
            stage = role + "_battle"
            log( "started_stage", model=model )
            gates.append( battle( model, setups, 20, start ) )
            log( "completed_stage", **gates[-1] )
            stage = role + "_games"
            log( "started_stage", model=model )
            maps = {}
            for name in cfg["maps"]:
                rows = []
                for seed in test:
                    batch = game( cfg, dest / role / str( seed ), name, seed, student=model )
                    if len( batch ) != 4:
                        raise ValueError( "expected four player colors" )
                    rows.extend( batch )
                maps[name] = rows
                log( "map_completed", map=name, **summary( rows ) )
            games.append( maps )
            log( "completed_stage", **summary( sum( maps.values(), [] ) ) )
        stage = "decision"
        result = decide( *games, gates, test )
        if cfg.get( "duels" ):
            stage = "duel"
            apply_duel_gate( result, duel( root, n, best, candidate ) )
            stage = "decision"
        winner = candidate if result["promote"] else best
        result.update( teacher_critic=str( critic ), best_critic=str( critic if result["promote"] else parent_critic ) )
        ( dest / "report.json" ).write_text( json.dumps( result, indent=2 ) )
        log( "decision", trial=cfg.get( "trial" ), recipe=cfg.get( "recipe" ), best=winner, **result )
        return winner, Path( result["best_critic"] )
    except BaseException as exc:
        log( "failed", error=repr( exc ), best=best )
        raise


def streak( decisions ):
    count = 0
    for event in reversed( decisions ):
        if event["promote"]:
            break
        count += 1
    return count


def duel( root, n, parent, candidate ):
    from unified_duel import benchmark

    def log( event, **fields ):
        record( root, event, round=n, stage="duel", **fields )

    start = 300000 + 100 * n + 80
    seeds = list( range( start, start + 16 ) )
    folder = root / f"round-{n:05d}" / "duels"
    log( "duel_started", parent=parent, candidate=candidate, seeds=seeds, days=60, map="2kings.mp2" )
    try:
        result = benchmark( folder, parent, candidate, seeds, 60, log )
        ( folder / "report.json" ).write_text( json.dumps( result, indent=2 ) )
        log( "duel_completed", **result )
        return result
    except BaseException as exc:
        log( "failed", error=repr( exc ) )
        raise


def update_duels( root, initial, decisions, events, review ):
    """Extend past series without rewriting ancestry. Only the last pre-upgrade round can change."""
    done = {e["round"]: e for e in events if e["event"] == "duel_completed" and e["games"] == 32}
    reviewed = {e["round"]: e for e in events if e["event"] == "duel_review"}
    for i in reversed( range( len( decisions ) ) ):
        n = i + 1
        if n in reviewed:
            decisions[i] = reviewed[n]
            continue
        parent = Path( decisions[i-1]["best"] ) if i else initial
        candidate = root / f"round-{n:05d}" / "student.pt"
        direct = done.get( n ) or duel( root, n, parent, candidate )
        if n != review or n != len( decisions ) or "duels" in decisions[i]:
            continue
        result = {k: v for k, v in decisions[i].items() if k not in ( "event", "utc" )}
        apply_duel_gate( result, direct )
        result["best"] = str( candidate if result["promote"] else parent )
        result["best_critic"] = result["teacher_critic"] if result["promote"] else decisions[i-1]["best_critic"] if i else next(
            e["parent_critic"] for e in events if e["event"] == "started" and e["round"] == n )
        ( candidate.parent / "review.json" ).write_text( json.dumps( result, indent=2 ) )
        record( root, "duel_review", **result )
        decisions[i] = result


def main():
    parser = argparse.ArgumentParser( description=__doc__ )
    parser.add_argument( "config", type=Path )
    parser.add_argument( "--source", type=Path, default=Path( "run" ) )
    parser.add_argument( "--out", type=Path, default=Path( "iterations" ) )
    parser.add_argument( "--setups", type=Path, required=True )
    parser.add_argument( "--rounds", type=int, default=0, help="total rounds, zero runs until STOP" )
    parser.add_argument( "--patience", type=int, default=3, help="pause after this many consecutive rejections, zero disables" )
    parser.add_argument( "--plan-critic", action="store_true", help="enable periodic critic refresh in this registry" )
    parser.add_argument( "--duels", action="store_true", help="enable mirrored whole-game checks including earlier rounds" )
    parser.add_argument( "--register-only", action="store_true" )
    parser.add_argument( "--plan-fallbacks", action="store_true", help="register H2, H4, H6 for future plateaus" )
    args = parser.parse_args()
    if args.rounds < 0 or args.patience < 0:
        parser.error( "rounds and patience must be nonnegative" )
    os.environ.update( FHEROES2_CASTLE_FEATURES="1", FHEROES2_SPATIAL_FEATURES="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2" )
    cfg = json.loads( args.config.read_text() )
    root = args.out
    root.mkdir( parents=True, exist_ok=True )
    with ( root / "lock" ).open( "a" ) as lock:
        fcntl.flock( lock, fcntl.LOCK_EX | fcntl.LOCK_NB )
        registry = root / "registry.jsonl"
        events = [json.loads( line ) for line in registry.read_text().splitlines()] if registry.exists() else []
        best = args.source / "student.pt"
        inputs = [best, args.setups, Path( cfg["out"] ) / "spatial/critic.pt", Path( "fheroes2" )]
        manifest = dict( config=cfg, inputs={str( p ): p.stat().st_mtime_ns for p in inputs} )
        if not events:
            record( root, "configured", **manifest )
            previous = args.source / "manifest.json"
            if previous.exists():
                with ( args.source / "teacher.jsonl" ).open() as data:
                    record( root, "imported", experiment="economic-distillation", model=best,
                            seeds=json.loads( previous.read_text() )["seeds"], examples=sum( 1 for _ in data ) )
        elif any( events[0][key] != value for key, value in manifest.items() ):
            parser.error( "inputs changed, use a fresh output directory" )
        history( cfg, root, args.source, events )
        updates = [e for e in events if e["event"] == "critic_plan"]
        if args.plan_critic:
            if not updates:
                colors = {m: sorted( {r["color"] for r in read_pairs( args.source / "student", m )} ) for m in cfg["maps"]}
                if len( colors ) != 3 or any( len( c ) != 4 for c in colors.values() ):
                    parser.error( "expected three maps with four colors each" )
                record( root, "critic_plan", colors=colors, train_games=24, held_games=12, frequency=1,
                        criterion="lower held-out MSE and policy promotion" )
            return
        if args.plan_fallbacks:
            if not any( e["event"] == "fallback_plan" for e in events ):
                record( root, "fallback_plan", patience=args.patience,
                        trials={t: recipe( cfg, args.source, [t] ) for t in TRIALS} )
            return
        if args.register_only:
            record( root, "queued", prerequisite=args.source / "complete" )
            return
        if not ( args.source / "complete" ).exists():
            record( root, "blocked", reason="previous evaluation incomplete" )
            parser.error( "previous evaluation incomplete" )
        decisions = [e for e in events if e["event"] == "decision"]
        plans = [e for e in events if e["event"] == "duel_plan"]
        enabled = args.duels or bool( plans )
        if enabled and ( not plans or plans[-1]["games"] != 32 ):
            plan = dict( games=32, days=60, map="2kings.mp2", promotion_gate=True,
                         review=len( decisions ) if plans else 0 )
            record( root, "duel_plan", **plan )
            plans.append( plan )
        if enabled and not ( root / "STOP" ).exists():
            update_duels( root, best, decisions, events, plans[-1].get( "review", 0 ) )
        if decisions:
            best = Path( decisions[-1]["best"] )
        critic = Path( cfg["out"] ) / "spatial/critic.pt"
        if decisions:
            critic = Path( decisions[-1].get( "best_critic", critic ) )
        n = len( decisions ) + 1
        trials = any( e["event"] == "fallback_plan" for e in events )
        while not args.rounds or n <= args.rounds:
            active, trial = next_trial( decisions, args.patience )
            if trial == "pause" or ( trial and not trials ):
                record( root, "paused", reason="no promotion", rejected=streak( decisions ), best=best )
                break
            if ( root / "STOP" ).exists():
                record( root, "stopped", best=best )
                break
            settings = recipe( cfg, args.source, active + ( [trial] if trial else [] ) )
            run_cfg = dict( cfg, trial=trial, recipe=settings, **settings )
            run_cfg["parent_critic"] = critic
            run_cfg["duels"] = enabled
            if updates:
                run_cfg["critic_colors"] = updates[-1]["colors"]
            winner, critic = cycle( run_cfg, root, n, best, args.setups )
            decisions.append( dict( trial=trial, promote=winner != best ) )
            best = winner
            n += 1


if __name__ == "__main__":
    main()
