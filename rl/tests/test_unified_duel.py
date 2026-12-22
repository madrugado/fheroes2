import sys
from pathlib import Path

sys.path.insert( 0, str( Path( __file__ ).resolve().parents[1] ) )
import unified_duel as duel
from collections import Counter


def test_battle_owner_switches_and_neutrals_use_planner():
    agent = duel.DuelAgent.__new__( duel.DuelAgent )
    agent.players = {1: "blue", 2: "green"}
    agent.moves, agent.delegated = Counter(), Counter()
    agent.max_battle_turns, agent.policy_name, agent.battle_color = 30, "policy", None
    agent._setup = {"att": {"c": 1}, "def": {"c": 2}}
    agent._policy_argmax = lambda state: agent.model
    state = {"cur": 1, "units": [{"u": 1, "side": "att"}, {"u": 2, "side": "def"}]}
    assert agent.decide( state ) == "blue"
    state["cur"] = 2
    assert agent.decide( state ) == "green"
    assert agent.decide( dict( state, turn=31 ) ) is None
    agent._setup["def"]["c"] = 0
    assert agent.decide( state ) is None
    assert agent.moves == {1: 1, 2: 1} and agent.delegated == {2: 1}


def test_mirrored_duel_and_resume( monkeypatch, tmp_path ):
    calls = []
    monkeypatch.setattr( duel, "NetStrategyPolicy", lambda path, view: path )
    def play( players, seed, days ):
        calls.append( ( seed, players["Blue"] ) )
        return {"Blue": {"outcome": 1}, "Green": {"outcome": -1}}
    monkeypatch.setattr( duel, "play", play )
    for _ in range( 2 ):
        result = duel.benchmark( tmp_path, "old", "new", [101], 60, lambda *a, **k: None )
        assert result == dict( games=2, wins=1, losses=1, ties=0, better_pairs=0, worse_pairs=0, sign_p=1.0 )
    assert calls == [( 101, "new" ), ( 101, "old" )]


def test_promotion_paths():
    import distill_loop as loop
    result = dict( checks={"outcome": True}, parent={"wins": 12}, candidate={"wins": 10}, delta=-.014,
                   ci95=[-.09, .062], battles=[dict( wins=.5, pairs=40 ), dict( wins=.475, pairs=40 )] )
    loop.apply_duel_gate( result, duel.summarize_duels( [-1] + [0] * 31 ) )
    assert not result["promote"]
    loop.apply_duel_gate( result, duel.summarize_duels( [0] * 32 ) )
    assert result["route"] == "standard"
    result["checks"]["outcome"] = False
    loop.apply_duel_gate( result, duel.summarize_duels( [1, 1] * 5 + [0] * 22 ) )
    assert not result["promote"]
    strong = duel.summarize_duels( [1, 0] * 6 + [0] * 20 )
    loop.apply_duel_gate( result, strong )
    assert result["route"] == "duel"
    result["delta"] = -.03
    loop.apply_duel_gate( result, strong )
    assert not result["promote"]


def test_upgrade_only_reviews_latest_and_resumes( tmp_path, monkeypatch ):
    import distill_loop as loop
    rows = [dict( round=1, best="one", best_critic="old" ),
            dict( round=2, best="two", teacher_critic="new", best_critic="new", checks={"ok": True},
                  parent={"wins": 12}, candidate={"wins": 14}, delta=.1, ci95=[.01, .2],
                  battles=[dict( wins=.5, pairs=40 )] * 2 )]
    ( tmp_path / "round-00002" ).mkdir()
    calls = []
    def play( root, n, parent, candidate ):
        calls.append( ( n, str( parent ) ) )
        return duel.summarize_duels( [-1] * 32 )
    monkeypatch.setattr( loop, "duel", play )
    decisions = rows.copy()
    loop.update_duels( tmp_path, Path( "base" ), decisions, [], 2 )
    assert calls == [( 2, "one" ), ( 1, "base" )]
    assert decisions[1]["best"] == "one" and decisions[1]["best_critic"] == "old"
    events = [dict( decisions[1], event="duel_review" ), dict( event="duel_completed", round=1, games=32 )]
    loop.update_duels( tmp_path, Path( "base" ), rows, events, 2 )
    assert len( calls ) == 2 and rows[1]["best"] == "one"
