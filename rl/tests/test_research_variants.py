import json
from pathlib import Path
import sys

import pytest

sys.path.insert( 0, str( Path( __file__ ).resolve().parents[1] ) )
from research_variants import choose, margin, prepare


def test_filter_and_replay( tmp_path ):
    row = dict( search=dict( scores={"0": 0., "1": .1}, pick=1, greedy=0 ) )
    flat = dict( search=dict( scores={"0": 0., "1": .1}, pick=0, greedy=0 ) )
    source, out = tmp_path / "source", tmp_path / "out"
    source.write_text( "\n".join( map( json.dumps, [row, flat] ) ) )
    assert margin( row ) == .1
    assert prepare( [source], [source], out, replay_fraction=1 ) == dict( fresh=1, replay=1, total=2 )
    with pytest.raises( ValueError ):
        prepare( [source], [], out, min_margin=1 )


def test_rank():
    a, b = dict( ci95=[-.1, .2], delta=.1 ), dict( ci95=[0, .1], delta=.05 )
    assert choose( [a, b] ) == b


def test_variants_are_independent():
    from research_variants import continuations, variants
    base = dict( days=30 )
    configs = variants( base, ["old.jsonl"] )
    assert base == dict( days=30 )
    assert configs["H10"]["joint_value"]
    assert configs["H11"]["reward_castles"] == 2
    assert len({c["training_seed"] for c in continuations()}) == 3
