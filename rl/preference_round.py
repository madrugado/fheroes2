"""H16: confirmed preferences, fixed-state battle comparison and matched games."""
import argparse
import json
import os
from pathlib import Path

from distill_loop import record, battle, decide, apply_duel_gate
from strategy_distill import run_step, game
from unified_duel import benchmark


def pairs( sources ):
    unique = {}
    for path in sources:
        with path.open() as stream:
            for line in stream:
                row = json.loads( line )
                check = row["confirmation"]
                search = row["search"]
                if ( check["horizons"] != [30, 60] or len( check["gains"] ) != 2 or
                     not all( g > 0 for g in check["gains"] ) or row["view"] != "student"
                     or search["pick"] != row["target"] or search["pick"] == search["greedy"] ):
                    raise ValueError( "invalid preference" )
                key = ( row["map"], row["seed"], row["event"]["p"], row["n"] )
                pair = {k: row[k] for k in ("map","seed","kind","event","history","context","view","n")}
                pair.update( chosen=search["pick"], rejected=search["greedy"] )
                if key in unique and unique[key] != pair:
                    raise ValueError( f"conflicting preference {key}" )
                unique[key] = pair
    return list( unique.values() )


class Probe:
    def __init__( self, old, new ):
        self.old, self.new = old, new
        self.n = self.changed = 0
        self.distance = self.maximum = 0.

    def evaluate( self, state ):
        a, value = self.old.evaluate( state )
        b, _ = self.new.evaluate( state )
        options = range( len( state["legal"] ) )
        if len( options ) > 1:
            self.n += 1
            self.changed += max( options, key=lambda i: a.get(i,0) ) != max( options, key=lambda i: b.get(i,0) )
            tv = sum( abs( a.get(i,0) - b.get(i,0) ) for i in options ) / 2
            self.distance += tv
            self.maximum = max( self.maximum, tv )
        return a, value


def probe( parent, candidate, setups, log ):
    import torch
    from gate import paired_gate
    from transformer_model import load_checkpoint
    torch.set_num_threads( 2 )
    with torch.no_grad():
        observer = Probe( load_checkpoint( str(parent), "cpu" ).eval(), load_checkpoint( str(candidate), "cpu" ).eval() )
        result = paired_gate( [setups], 40, 0, observer, 960001, default_map="Battlefi.mp2" )
        if result["pairs"] != 80 or not observer.n:
            raise ValueError( "incomplete probe" )
        log( "battle_probe", states=observer.n, changed=observer.changed, mean_tv=observer.distance / observer.n,
             max_tv=observer.maximum, parent=result )
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument( "--parent", required=True )
    parser.add_argument( "--setups", required=True )
    parser.add_argument( "--out", type=Path, required=True )
    parser.add_argument( "--data", type=Path, nargs="+", required=True )
    parser.add_argument( "--sweep", action="store_true", help="Run H16b through H16d sequentially" )
    args = parser.parse_args()
    args.out.mkdir( exist_ok=True )
    if not args.sweep:
        run_variant( args, args.out, 5e-6, 1 )
        return
    for name, lr, epochs in ( ("H16b", 2.5e-5, 3), ("H16c", 5e-5, 3), ("H16d", 1e-4, 2) ):
        root = args.out / name
        record( args.out, "variant_started", variant=name, lr=lr, epochs=epochs )
        try:
            result = run_variant( args, root, lr, epochs )
        except BaseException as exc:
            record( args.out, "variant_failed", variant=name, error=repr(exc) )
            raise
        record( args.out, "variant_completed", variant=name, result=result )


def run_variant( args, root, lr, epochs ):
    root.mkdir( exist_ok=True )
    os.environ.update( FHEROES2_CASTLE_FEATURES="1", FHEROES2_SPATIAL_FEATURES="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2" )
    cfg = json.loads( Path("experiment.json").read_text() )
    data = root / "pairs.jsonl"
    candidate = root / "candidate.pt"
    def log( event, **fields ):
        record( root, event, **fields )
    try:
        rows = pairs( args.data )
        inputs = {str(p): Path(p).stat().st_mtime_ns for p in [*args.data,args.parent,args.setups,"fheroes2","experiment.json"]}
        if args.sweep:
            inputs.update( lr=lr, epochs=epochs )
        manifest = root / "inputs.json"
        if manifest.exists() and json.loads( manifest.read_text() ) != inputs:
            raise ValueError( "changed inputs" )
        report = root / "report.json"
        if args.sweep and report.exists() and manifest.exists():
            return json.loads( report.read_text() )
        manifest.write_text( json.dumps( inputs ) )
        data.write_text( "".join( json.dumps(r)+"\n" for r in rows ) )
        log( "H16_started", inputs=inputs, pairs=len(rows), seeds=len({r["seed"] for r in rows}), lr=lr,
             beta=.1, epochs=epochs, batch=4, training_seed=7 )
        run_step( root, "train", ["rl/train_strategy_net.py","dpo","--model",args.parent,"--data",data,
                                  "--epochs",epochs,"--batch",4,"--beta",.1,"--lr",lr,"--training-seed",7,
                                  "--threads",2,"--out",candidate] )
        log( "trained", model=candidate )
        gates = [probe( args.parent, candidate, args.setups, log ), battle( candidate, args.setups, 40, 960001 )]
        log( "battle_check", candidate=gates[1] )
        seeds = list( range(960101,960113) )
        games = []
        for role, model in ( ("parent",args.parent), ("candidate",candidate) ):
            maps = {}
            for name in cfg["maps"]:
                maps[name] = []
                for seed in seeds:
                    batch = game( cfg, root / role / str(seed), name, seed, student=model )
                    if len(batch) != 4:
                        raise ValueError( "incomplete strategic game" )
                    maps[name].extend(batch)
                log( "map_completed", role=role, map=name, games=len(maps[name]) )
            games.append(maps)
        result = decide( *games, gates, seeds )
        direct = benchmark( root/"duels", args.parent, candidate, list(range(960201,960217)), 90, log )
        apply_duel_gate( result, direct )
        temporary = report.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, indent=2))
        temporary.replace(report)
        log( "H16_completed", **result )
        return result
    except BaseException as exc:
        log( "failed", error=repr(exc) )
        raise


if __name__ == "__main__":
    main()
