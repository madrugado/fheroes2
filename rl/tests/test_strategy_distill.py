import json
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert( 0, os.path.join( os.path.dirname( os.path.abspath( __file__ ) ), ".." ) )

from strategy_distill import chosen_label
from strategy_search import SearchPolicy


def test_independent_economic_search_and_causal_labels():
    policy = SearchPolicy.__new__( SearchPolicy )
    policy.args = SimpleNamespace( search_days=2, search_width=2, days=8, search_limit=0,
                                   search_build_limit=1, search_hire_limit=1, search_labels=True, map="m" )
    policy.seed, policy.color, policy.view = 1, "Blue", "student"
    policy.replay = None
    policy.min_margin = 0.0
    policy.searches, policy.prefix, policy.labels = [], [], []
    policy.reset()
    policy.observe_turn( {"t": 1, "p": "Blue"} )
    policy.probabilities = lambda *_: [0.6, 0.3, 0.1]
    policy.branch_score = lambda event, index, until: index
    event = {"t": 1, "p": "Blue", "cands": [{"b": 1}, {"b": 2}]}
    for kind, expected in ( ( "build", 2 ), ( "build", 0 ), ( "hire", 2 ) ):
        answer = policy.decide( kind, event )
        assert answer == expected
        policy.record( kind, event, answer )
    assert [s["kind"] for s in policy.searches] == ["build", "hire"]
    first, last = policy.labels
    assert first["history"]["decisions"] == []
    assert [d["answer"] for d in last["history"]["decisions"]] == [2, 0]
    assert set( first["search"]["scores"] ) == {0, 2}
    assert chosen_label( json.loads( json.dumps( first ) ) )


def test_reject_ties_and_malformed_targets():
    row = {"target": 0, "view": "student", "search": {"scores": {"0": 0.5, "1": 0.5}, "pick": 0}}
    assert not chosen_label( row )
    row["search"]["scores"]["1"] = 1
    with pytest.raises( ValueError ):
        chosen_label( row )
