"""strategy_value.py: states of a trajectory, the value head, the exploring policy in a real game."""

import os
import random
import sys

import pytest

sys.path.insert( 0, os.path.join( os.path.dirname( os.path.abspath( __file__ ) ), ".." ) )

torch = pytest.importorskip( "torch" )
pytest.importorskip( "transformers" )

import strategy_value  # noqa: E402
from strategy_net import value_tokens  # noqa: E402
from transformer_model import AzBattleTransformer, strategic_value  # noqa: E402

REPO_ROOT = os.path.dirname( os.path.dirname( os.path.dirname( os.path.abspath( __file__ ) ) ) )
BINARY = os.path.join( REPO_ROOT, "fheroes2" )

CONTEXT = {"ev": "turn_context", "p": "Blue", "res": [5, 0, 5, 0, 0, 0, 3000], "castles": [{"i": 100}],
           "heroes": [{"id": 7, "mp": 900, "mmp": 1200, "str": 400.0}]}
ARMY = {"ev": "army", "p": "Blue", "castle": 100, "reason": "visit", "garrison": 50.0, "hero": 400.0,
        "offer": [{"mon": 1, "avail": 10, "n": 10, "str": 11.0}]}


def trajectory():
    days = [dict( CONTEXT, t=day ) for day in ( 1, 2, 3 )]
    decisions = [{"kind": "army", "event": dict( ARMY, t=day ), "ctx": day - 1, "answer": 1} for day in ( 1, 1, 2, 3 )]
    return {"seed": 1, "map": "m", "color": "Blue", "final": 1.5, "days": days, "decisions": decisions}


def test_a_state_sees_only_the_previous_days_and_their_answers():
    context, history = strategy_value.state_history( trajectory(), 2 )
    assert context["t"] == 3
    assert [d["t"] for d in history["days"]] == [1, 2]
    assert [d["event"]["t"] for d in history["decisions"]] == [1, 1, 2]  # not today's
    assert history["decisions"][0]["context"]["t"] == 1
    assert len( strategy_value.states_of( trajectory() ) ) == 3


def test_value_head_is_bounded_and_independent_of_padding():
    model = AzBattleTransformer().eval()
    short = value_tokens( dict( CONTEXT, t=1 ), [] )
    context, history = strategy_value.state_history( trajectory(), 2 )
    long = value_tokens( context, [], history )
    with torch.no_grad():
        alone = strategic_value( model, [short] )
        batch = strategic_value( model, [long, short] )
    assert batch.shape == ( 2, ) and bool( ( batch.abs() <= 2.0 ).all() )
    assert torch.allclose( batch[1], alone[0], atol=1e-5 )


@pytest.mark.skipif( not os.path.exists( BINARY ), reason="fheroes2 binary not built" )
def test_exploring_policy_records_both_players_and_replays_the_builtin_game_at_epsilon_zero():
    from strategy_env import StrategyEnv

    def run( epsilon ):
        policy = strategy_value.ExploringPolicy( epsilon, random.Random( 3 ) )
        env = StrategyEnv( binary=BINARY, map_name="2kings.mp2", days=6, playthroughs=1, seed=11 )
        try:
            end = env.run( policy )[-1]
        finally:
            env.close()
        return policy, end

    class Silent:
        def __call__( self, ev ):
            return None

    env = StrategyEnv( binary=BINARY, map_name="2kings.mp2", days=6, playthroughs=1, seed=11 )
    try:
        builtin_end = env.run( Silent() )[-1]
    finally:
        env.close()
    greedy, greedy_end = run( 0.0 )
    assert greedy_end["results"] == builtin_end["results"]
    assert set( greedy.days ) == {"Blue", "Green"} and all( len( d ) == 6 for d in greedy.days.values() )
    assert all( 0 <= d["ctx"] < 6 for decisions in greedy.decisions.values() for d in decisions )
    explored, _ = run( 1.0 )
    assert sum( len( d ) for d in explored.decisions.values() ) > 0


def test_sft_records_come_from_the_games_without_exploration( tmp_path ):
    import json
    from types import SimpleNamespace

    army = {"kind": "army", "event": {"ev": "army", "p": "Blue"}, "ctx": 0, "answer": 2}
    build = {"kind": "target", "event": {"ev": "decision", "p": "Blue", "cands": []}, "ctx": 5, "answer": 0}  # no choice: skipped
    games = [{"seed": 1, "map": "m", "epsilon": 0, "days": [{"t": 1}], "decisions": [army, build]},
             {"seed": 2, "map": "m", "epsilon": 0.15, "days": [{"t": 1}], "decisions": [army]}]
    data = tmp_path / "traj.jsonl"
    data.write_text( "".join( json.dumps( g ) + "\n" for g in games ) )
    out = tmp_path / "sft.jsonl"
    strategy_value.sft_from_trajectories( SimpleNamespace( data=[str( data )], out=str( out ) ) )
    records = [json.loads( line ) for line in out.read_text().splitlines()]
    assert records == [{"kind": "army", "event": army["event"], "context": {"t": 1}, "target": 2, "seed": 1, "map": "m", "n": 0}]


def test_lazy_trajectories_give_the_same_states_and_values():
    import json

    trajectory = {"seed": 3, "map": "m", "color": "Blue", "final": 0.5, "days": [{"t": 1}, {"t": 2}],
                  "decisions": [{"kind": "army", "event": {"p": "Blue"}, "ctx": 0, "answer": 1}]}
    lazy = strategy_value.LazyTrajectory( json.dumps( trajectory ) )
    assert lazy["final"] == 0.5 and lazy["seed"] == 3 and lazy.n_days == 2
    lazy["final"] = 0.25
    assert lazy["final"] == 0.25 and strategy_value.materialized( lazy )["final"] == 0.25
    assert [i for _, i in strategy_value.states_of( lazy )] == [i for _, i in strategy_value.states_of( trajectory )]
    assert strategy_value.state_history( strategy_value.materialized( lazy ), 1 ) == strategy_value.state_history( trajectory, 1 )


def test_value_tokens_decode_history_answers_in_the_trajectory_view():
    """A student-view build answer (index into the student options, no BUILTIN first) decodes to the same option
    features the student saw; the old full-view decode (before 2026-11-21) shifted build answers by one."""
    from strategy_net import decision_token

    event = {"ev": "build", "p": "Blue", "t": 3, "cands": [{"b": 12}, {"b": 34}], "bi": 34}
    obj_vocab = [0] * 8
    decision = {"kind": "build", "event": event, "context": None, "answer": 0}  # student: cands[0] = b12
    history = {"days": [], "decisions": [decision]}
    student, _ = value_tokens( {"t": 4}, obj_vocab, history, view="student" )
    full, _ = value_tokens( {"t": 4}, obj_vocab, history, view="full" )
    assert student[0] == decision_token( decision, obj_vocab, "student" )
    assert student[0] != full[0]  # the full view answers 0 with BUILTIN, not b12
    # the trajectory's own "view" drives strategy_value.values through the same path
    trajectory = {"days": [{"t": 3}, {"t": 4}], "view": "student", "decisions": [dict( decision, ctx=0 )]}
    context, hist = strategy_value.state_history( trajectory, 1 )
    assert hist["decisions"][0]["answer"] == 0 and context == {"t": 4}


def test_constant_day_bucket_keeps_mse( monkeypatch ):
    monkeypatch.setattr( strategy_value, "values", lambda model, chunk, vocab: torch.arange( len( chunk ) ).float() )
    states = [( {"days": [{"t": day}], "final": target}, 0 ) for day, target in [(1, 0), (2, 0), (3, 0), (26, 1)] ]
    report = strategy_value.evaluate( torch.nn.Identity(), states, [], 4, 0 )
    assert report["corr"] > 0
    assert report["days 1-10"]["corr"] is None
    assert report["days 1-10"]["mse"] == 1.6667
    assert strategy_value.evaluate( torch.nn.Identity(), states[:3], [], 4, 0 )["corr"] is None
