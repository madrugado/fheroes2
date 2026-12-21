import os
import sys

import pytest

sys.path.insert( 0, os.path.join( os.path.dirname( os.path.abspath( __file__ ) ), ".." ) )

from castle_position import CastleTrace, position_features
from strategy_game_grpo import group_records, read_new_values
from strategy_net import context_token_features, day_token
from train_strategy_net import student_skips


def test_observed_castles_and_shared_context( monkeypatch ):
    ctx = {"t": 1, "w": 10, "heroes": [{"i": 44}], "rivals": [{"i": 11}], "castles": [{"i": 0, "army": []}]}
    trace = CastleTrace()
    trace.observe( ctx )
    trace.observe( dict( ctx, castles=ctx["castles"] + [{"i": 22}] ) )
    trace.observe( dict( ctx, t=3, castles=[] ) )
    result = trace.summary( 1 )
    assert ( result["first_gain"], result["gains"], result["losses"], result["unobserved_net"] ) == ( 1, 1, 2, 1 )
    assert result["events"][1]["previous"] == {"ally": 4, "enemy": 1, "garrison": 0}
    assert [e["held_days"] for e in result["events"][1:]] == [None, 2]
    monkeypatch.delenv( "FHEROES2_CASTLE_FEATURES", raising=False )
    old = day_token( ctx )
    prefix = context_token_features( ctx, ctx )
    monkeypatch.setenv( "FHEROES2_CASTLE_FEATURES", "1" )
    assert context_token_features( ctx, ctx ) == prefix + position_features( ctx )
    assert len( old ) == len( day_token( ctx ) ) and old != day_token( ctx )
    assert position_features( ctx )[-2:] == [1, 1]


def test_castle_credit_stops_after_the_predicted_gain():
    days = [{"t": 1}, {"t": 2}]
    answers = [{"kind": "army", "event": day, "ctx": i, "answer": 0} for i, day in enumerate( days )]
    game = {"reward": 0, "days": days, "answers": answers, "castles": 3}
    group = {"seed": 1, "map": "m", "games": [game, dict( game, castles=0 )]}
    for lam in ( 0, 0.5, 1 ):
        rows = group_records( group, eps=0, values=[[1, 2], [1, 0]], lam=lam, castles_k=1, castle_critic=True )
        assert [r["adv"][0] for r in rows] == [1, 0, -1, 0]


def test_critic_metadata( tmp_path ):
    path = tmp_path / "values"
    path.write_text( '{"key":["m",1,"Blue"],"values":[[0]],"reward_castles":1}\n' )
    with pytest.raises( ValueError, match="castle weight" ):
        read_new_values( [path], {}, {} )
    assert read_new_values( [path], {}, {}, 1 ) == 1


def test_only_student_choices_with_defaults_count():
    build = {"kind": "build", "view": "student", "event": {"bi": 3, "cands": [{"b": 3}]}}
    hire = {"kind": "hire", "view": "student", "event": {"bi": -1, "cands": [{}]}}
    assert student_skips( [build, hire, dict( build, view="full" )], [1, 0, 0] ) == {
        "build": {"n": 1, "student": 1, "builtin": 0}, "hire": {"n": 1, "student": 0, "builtin": 1}}


def test_signal_uses_student_build_indexes():
    from game_grpo_signal import game_features
    answer = {"kind": "build", "event": {"bi": 2, "cands": [{"b": 1}, {"b": 2}]}, "answer": 1}
    game = {"answers": [answer]}
    assert game_features( game, "student" )["dev_build"] == 0
    assert game_features( game, "full" )["dev_build"] == 1
