import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert( 0, os.path.join( os.path.dirname( os.path.abspath( __file__ ) ), ".." ) )

from castle_position import route_features, sector_features  # noqa: E402
from strategy_experiment import compare_pairs, stage_commands  # noqa: E402
from strategy_net import query_tokens, value_tokens  # noqa: E402
from strategy_search import ReplayMismatch, SearchPolicy  # noqa: E402


def test_spatial_features_share_context_and_use_known_move_cost( monkeypatch ):
    hero = {"i": 0, "id": 1, "mp": 200, "mmp": 1000}
    ctx = {"w": 36, "heroes": [hero], "visible": [81] * 16, "income": [0] * 6 + [1000], "rcastles": [{"i": 5}]}
    option = {"i": 5, "d": 1300, "v": 1}
    event = {"h": 1, "from": 0, "cands": [option]}
    features = route_features( event, option, ctx )
    assert features[:3] == [0, 0, 1]
    assert features[6:8] == [1, 5 / 36]
    assert sector_features( ctx )[:16] == [1] * 16
    assert sector_features( {} ) == [0] * 25
    monkeypatch.setenv( "FHEROES2_CASTLE_FEATURES", "1" )
    monkeypatch.setenv( "FHEROES2_SPATIAL_FEATURES", "1" )
    _, context, targets = query_tokens( "target", event, ctx, list( range( 16 ) ), view="student" )
    assert context[:64] == value_tokens( ctx, [] )[1][:64]
    assert len( targets[0] ) == len( context )


def test_replay_rejects_diverged_decisions():
    policy = SearchPolicy.__new__( SearchPolicy )
    policy.leaf = None
    policy.cursor = 0
    policy.replay = [( {"h": 1}, 2 )]
    with pytest.raises( ReplayMismatch ):
        policy.decide( "target", {"h": 2} )
    assert policy.decide( "target", {"h": 1} ) == 2


def test_search_uses_critic_and_preserves_greedy_ties():
    policy = SearchPolicy.__new__( SearchPolicy )
    policy.args = SimpleNamespace( search_days=2, search_width=2, days=8, search_limit=2 )
    policy.replay = None
    policy.searches = []
    policy.prefix = []
    policy.view = "student"
    policy.probabilities = lambda *_: [0.2, 0.7, 0.1]
    policy.branch_score = lambda event, index, until: 1 - index
    event = {"t": 1, "h": 7, "cands": [{}, {}, {}]}
    assert policy.decide( "target", event ) == 0
    policy.branch_score = lambda *_: 1
    assert policy.decide( "target", event ) == 1
    assert policy.prefix == [( event, 0 ), ( event, 1 )]


def test_pairs_are_matched_then_resampled_by_seed():
    trace = {"gains": 0, "losses": 0}
    a = {"seed": 1, "color": "Blue", "k": 0, "str": 0, "outcome": 0, "g": 0, "won": 0, "control_won": 0,
         "castles_agent": trace, "castles_control": trace}
    rows = [a, dict( a, color="Red" ), dict( a, seed=2, k=2 )]
    assert compare_pairs( rows )["k"]["mean"] == 1
    assert compare_pairs( rows, rows[::-1] )["k"]["ci95"] == ( 0, 0 )
    assert compare_pairs( rows[:2] )["k"]["ci95"] is None
    with pytest.raises( ValueError ):
        compare_pairs( rows, rows[:2] )
    with pytest.raises( ValueError ):
        compare_pairs( [a, a] )


def test_experiment_keeps_actor_start_fixed_and_search_reuses_spatial( tmp_path ):
    config = {"maps": ["test.mp2"], "seeds": "10", "days": 7, "model": "base.pt", "sft": ["sft"], "groups": ["games"]}
    legacy = dict( stage_commands( config, tmp_path, "legacy" ) )
    daily = dict( stage_commands( config, tmp_path, "daily" ) )
    assert "--game-grpo-castle-critic" not in legacy["actor"]
    assert "--game-grpo-castle-critic" in daily["actor"]
    for variant in ( legacy, daily ):
        assert variant["actor"][3] == "base.pt"
    search = dict( stage_commands( config, tmp_path, "search" ) )
    assert list( search ) == ["eval_test"]
    assert tmp_path / "spatial" / "critic.pt" in search["eval_test"]
    assert tmp_path / "spatial" / "actor.pt" in search["eval_test"]


def test_validation_rejects_leakage_and_duplicate_groups( tmp_path ):
    import json
    from strategy_experiment import validate

    path = tmp_path / "groups"
    sft = tmp_path / "sft"
    sft.write_text( '{"seed":12}\n' )
    config = {"maps": ["test.mp2"], "seeds": "10", "groups": [path], "sft": [sft]}
    group = {"map": "test.mp2", "seed": 1, "view": "student", "color": "Blue",
             "games": [{"reward": 0, "answers": [{}], "castles": k} for k in ( 0, 1 )]}
    path.write_text( json.dumps( group ) + "\n" + json.dumps( dict( group, seed=2 ) ) )
    validate( config )
    with pytest.raises( ValueError, match="overlap" ):
        validate( dict( config, seeds="12" ) )
    with pytest.raises( ValueError, match="overlap" ):
        validate( dict( config, seeds="2" ) )
    with pytest.raises( ValueError, match="duplicate" ):
        validate( dict( config, groups=[path, path] ) )


def test_different_colors_by_map( tmp_path ):
    config = {"maps": ["a.mp2", "b.mp2"], "colors": {"a.mp2": "Blue", "b.mp2": "Red"}, "model": "m", "days": 7, "seeds": "1"}
    commands = dict( stage_commands( config, tmp_path, "base" ) )
    assert "Blue" in commands["eval_a"] and "Red" in commands["eval_b"]
