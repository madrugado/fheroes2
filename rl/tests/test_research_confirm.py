import sys
from pathlib import Path

import pytest

sys.path.insert( 0, str( Path( __file__ ).resolve().parents[1] ) )
from research_confirm import utility, verify


def test_reject_unverified():
    row = dict( search=dict( pick=1, greedy=0 ), event=dict( p="Blue", t=1 ) )
    assert verify( row, "unused" ) is None
    row["prefix"] = []
    row["search"]["pick"] = 0
    assert verify( row, "unused" ) is None
    assert utility( dict( outcome=1, k=1, str=0 ) ) > utility( dict( outcome=0, k=1, str=99999 ) )


def test_confirm_both_horizons( monkeypatch ):
    import research_confirm as c
    class Policy:
        def __init__( self, model, prefix, event, answer ):
            self.answer = answer
            self.cursor = 2
            self.expected = list( range( 2 ) )
    class Env:
        def __init__( self, **kwargs ): pass
        def run( self, policy ):
            return [dict( results=[dict( c="Blue", s=str( 0 if policy.policy.answer else 2 ), k=1 )] )]
        def close( self ): pass
    monkeypatch.setattr( c, "ForcedPolicy", Policy )
    monkeypatch.setattr( c, "StrategyEnv", Env )
    monkeypatch.setattr( c, "ForColor", lambda p, color: type( "Wrapper", (), dict( policy=p ) )() )
    row = dict( search=dict( pick=1, greedy=0 ), prefix=[], event=dict( p="Blue", t=1 ), seed=1 )
    result = c.verify( row, "unused" )
    assert result["confirmation"]["gains"] == [100, 100]
