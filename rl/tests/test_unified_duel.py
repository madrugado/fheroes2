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
        assert result == dict( games=2, wins=1, losses=1, ties=0 )
    assert calls == [( 101, "new" ), ( 101, "old" )]
