import json
from pathlib import Path
import sys

import pytest

sys.path.insert( 0, str( Path( __file__ ).resolve().parents[1] ) )
import distill_loop as loop


def games( win ):
    return {"map": [dict( seed=i, color="Blue", won=win, control_won=0, outcome=win, k=0, str=0, g=0,
                           castles_agent=dict( gains=0, losses=0 ), castles_control=dict( gains=0, losses=0 ) )
                    for i in range( 12 )]}


def test_promotion_requires_both_gates():
    gate = dict( pairs=40, wins=.5, builtin_wins=.5 )
    def result( win, **changes ):
        return loop.decide( games( 0 ), games( win ), [gate, dict( gate, **changes )], range( 12 ) )

    assert result( 1 )["promote"]
    assert not result( 0 )["promote"]
    assert not result( 1, wins=.475 )["promote"]
    with pytest.raises( ValueError, match="control mismatch" ):
        result( 1, builtin_wins=.6 )


def test_restart_uses_only_committed_decisions( tmp_path, monkeypatch ):
    monkeypatch.chdir( tmp_path )
    for file in ( "run/student.pt", "run/complete", "setups", "data/spatial/critic.pt", "fheroes2" ):
        path = Path( file )
        path.parent.mkdir( parents=True, exist_ok=True )
        path.touch()
    Path( "config" ).write_text( json.dumps( dict( out="data", maps=["a"] ) ) )
    monkeypatch.setattr( sys, "argv", ["loop", "config", "--setups", "setups", "--rounds", "2"] )
    def fail( *args ):
        raise RuntimeError( "no engine" )
    monkeypatch.setattr( loop, "battle", fail )
    with pytest.raises( RuntimeError ):
        loop.main()
    root = Path( "iterations" )
    assert json.loads( ( root / "registry.jsonl" ).read_text().splitlines()[-1] )["event"] == "failed"
    loop.record( root, "decision", round=1, best="winner.pt", promote=True )
    calls = []
    monkeypatch.setattr( loop, "cycle", lambda cfg, root, n, best, setups: ( calls.append( ( n, best ) ) or best, cfg["parent_critic"] ) )
    loop.main()
    assert calls == [( 2, Path( "winner.pt" ) )]
    ( root / "STOP" ).touch()
    loop.main()
    assert len( calls ) == 1
    ( root / "STOP" ).unlink()
    for n in range( 2, 5 ):
        loop.record( root, "decision", round=n, best="winner.pt", promote=False )
    sys.argv[-1] = "0"
    loop.main()
    assert len( calls ) == 1
    assert json.loads( ( root / "registry.jsonl" ).read_text().splitlines()[-1] )["event"] == "paused"


def test_promotion_resets_patience():
    assert loop.streak( [dict( promote=x ) for x in ( False, False, True, False )] ) == 1


def test_plateau_experiments():
    rows = [dict( promote=False )] * 3
    assert loop.next_trial( rows, 3 ) == ( [], "H2" )
    rows.append( dict( trial="H2", promote=False ) )
    assert loop.next_trial( rows, 3 ) == ( [], "H4" )
    rows.append( dict( trial="H4", promote=True ) )
    assert loop.next_trial( rows, 3 ) == ( ["H4"], None )
    rows.extend( [dict( promote=False )] * 3 )
    assert loop.next_trial( rows, 3 ) == ( ["H4"], "H6" )
    rows.append( dict( trial="H6", promote=False ) )
    assert loop.next_trial( rows, 3 ) == ( ["H4"], "pause" )


def test_schedule( monkeypatch ):
    monkeypatch.setattr( loop, "read_pairs", lambda folder, m: [dict( color=c ) for c in "abcd"] )
    cfg = dict( maps=["A", "B", "C"] )
    settings = loop.recipe( cfg, Path( "." ), ["H2", "H6"] )
    assert settings["teacher_days"] == 4 and settings["temperature"] == 0
    assert len( set( settings["teacher_schedule"] ) ) == 12


def test_search_soft_targets():
    import torch
    from train_strategy_net import search_nll
    logits = torch.zeros( 1, 4, requires_grad=True )
    records = [{"search": {"scores": {"2": 1., "0": 0.}}}]
    loss = search_nll( logits.log_softmax( 1 ), records, 1. )
    loss.backward()
    assert logits.grad[0, 2] < 0 < logits.grad[0, 0]
    assert torch.allclose( logits.grad[0, [1, 3]], torch.zeros( 2 ), atol=1e-7 )
    with pytest.raises( ValueError ):
        search_nll( torch.tensor( [[0., 0., -1e9]] ), records, 1. )


@pytest.mark.parametrize( "promote", [False, True] )
def test_joint_promotion( tmp_path, monkeypatch, promote ):
    actor, old, new = [tmp_path / name for name in ( "actor", "old", "new" )]
    for path in ( actor, old, new ):
        path.touch()
    cfg = dict( out=str( tmp_path ), maps=["a"], parent_critic=old, critic_colors={"a": ["Red"]} )
    monkeypatch.setattr( loop, "battle", lambda *args: {} )
    monkeypatch.setattr( loop, "game", lambda *args, **kwargs: [dict( won=0, control_won=0 )] * 4 )
    monkeypatch.setattr( loop, "refresh", lambda *args: new )
    def collect( cfg, dest, seeds ):
        assert ( dest / "spatial/critic.pt" ).samefile( new )
        ( dest / "teacher.jsonl" ).touch()
    monkeypatch.setattr( loop, "collect", collect )
    monkeypatch.setattr( loop, "run_step", lambda folder, name, args: args[-1].touch() )
    monkeypatch.setattr( loop, "decide", lambda *args: dict( promote=promote ) )
    winner, critic = loop.cycle( cfg, tmp_path, 1, actor, None )
    assert critic == ( new if promote else old )
    assert ( winner != actor ) == promote
    assert json.loads( ( tmp_path / "registry.jsonl" ).read_text().splitlines()[-1] )["best_critic"] == str( critic )


def test_critic_split_keeps_whole_seeds( tmp_path ):
    from distill_critic import split_labels
    rows = [dict( seed=i, map="a", color="Red", view="student", hero=2, days=[{}] ) for i in [1, 2, 1, 2]]
    expected = {i: ( "a", "Red", i == 2 ) for i in [1, 2]}
    labels = tmp_path / "labels.jsonl"
    labels.write_text( "".join( json.dumps( r ) + "\n" for r in rows ) )
    assert [r["seed"] for r in split_labels( tmp_path, expected )] == [2, 2]
    assert [json.loads( l )["seed"] for l in ( tmp_path / "train.jsonl" ).read_text().splitlines()] == [1, 1]
    labels.write_text( labels.read_text().splitlines()[0] )
    with pytest.raises( ValueError ):
        split_labels( tmp_path, expected )
