"""Bounded strategic lookahead by deterministic replay, with one sequential replica."""
from copy import copy
import math

from strategy_bench import player_stats
from strategy_env import StrategyEnv
from strategy_net import NetStrategyPolicy, builtin_option, query_options


class ReplayMismatch( RuntimeError ):
    pass


class SearchPolicy( NetStrategyPolicy ):
    """Search target, construction and recruitment options with independent budgets."""

    def __init__( self, args, seed, color ):
        super().__init__( args.strategy_model, threads=args.threads, view=args.strategy_view, min_margin=args.strategy_margin )
        from transformer_model import load_checkpoint

        self.critic = load_checkpoint( args.search_critic ).eval()
        self.args, self.seed, self.color = args, seed, color
        self.prefix = []
        self.searches = []
        self.labels = []
        self.replay = None

    def observe_turn( self, context ):
        if self.replay is not None and self.leaf is not None:
            return
        super().observe_turn( context )
        if self.replay is not None and context["t"] >= self.until:
            self.leaf = context

    def record( self, kind, event, index ):
        if self.replay is None or self.leaf is None:
            super().record( kind, event, index )

    def decide( self, kind, event ):
        if self.replay is not None:
            if self.leaf is not None:
                return None
            if self.cursor < len( self.replay ):
                expected, answer = self.replay[self.cursor]
                if event != expected:
                    raise ReplayMismatch( f"query {self.cursor} diverged at day {event.get('t')}" )
                self.cursor += 1
                return answer
            return super().decide( kind, event )

        options = query_options( kind, event, self.view )
        until = event["t"] + self.args.search_days
        limit = self.args.search_limit if kind == "target" else getattr( self.args, f"search_{kind}_limit", 0 )
        used = sum( s["kind"] == kind for s in self.searches )
        if len( options ) < 2 or until > self.args.days or used >= limit or kind in self.builtin_kinds:
            pick = super().decide( kind, event )
        else:
            probs = self.probabilities( kind, event )
            top = sorted( range( len( probs ) ), key=probs.__getitem__, reverse=True )[:self.args.search_width]
            # In student view the final build/hire option is always explicit abstention.
            if kind in ( "build", "hire" ) and len( options ) - 1 not in top:
                top[-1] = len( options ) - 1
            scores = {i: self.branch_score( event, i, until ) for i in top}
            if not all( math.isfinite( x ) for x in scores.values() ):
                raise ValueError( "non-finite branch score" )
            pick = max( top, key=scores.__getitem__ )
            info = {"kind": kind, "day": event["t"], "hero": event.get( "h" ), "castle": event.get( "castle" ),
                    "greedy": top[0], "pick": pick, "scores": scores}
            self.searches.append( info )
            self._trace( kind, event, pick, builtin_option( kind, options, event ), probs )
            if getattr( self.args, "search_labels", None ):
                history = self.history( self.color )
                self.labels.append( {"map": self.args.map, "seed": self.seed, "n": len( self.prefix ), "kind": kind,
                                     "event": event, "context": self._contexts.get( self.color ), "view": self.view,
                                     "history": {key: list( items ) for key, items in history.items()},
                                     "target": pick, "search": info, "prefix": list( self.prefix )} )
        self.prefix.append( ( event, pick ) )
        return pick

    def branch_score( self, event, index, until ):
        import torch
        from strategy_policies import ForColor, PerColor
        from strategy_value import values

        # Share only models and content-addressed inference caches. The replay has its own history.
        shadow = copy( self )
        shadow.reset()
        shadow.trace = None
        shadow.replay = self.prefix + [( event, index )]
        shadow.cursor, shadow.until, shadow.leaf = 0, until, None
        plan = f"color={self.color},{self.args.plan}" if self.args.plan else None
        env = StrategyEnv( binary=self.args.binary, map_name=self.args.map, seed=self.seed, days=until, plan=plan )
        try:
            opponent = getattr( self.args, "opponent_model", None )
            if opponent:
                from strategy_net import NetStrategyPolicy
                from battle_agent import COLOR_VALUES
                other = next( c for c in COLOR_VALUES if c != self.color and c in ("Blue", "Green") )
                rival = NetStrategyPolicy( opponent, view="student" )
                policy = PerColor( {self.color: shadow, other: rival} )
            else:
                policy = ForColor( shadow, self.color )
            games = env.run( policy )
        finally:
            env.close()
        if not games or shadow.cursor != len( shadow.replay ):
            raise ReplayMismatch( f"seed {self.seed}: branch did not reach the branching query" )
        if shadow.leaf is None:
            outcome = player_stats( games[-1] )[self.color]["outcome"]
            if not outcome:
                raise ReplayMismatch( f"seed {self.seed}: no leaf at day {until}" )
            return float( 2 * outcome )
        history = shadow.history( self.color )
        days = history["days"] + [shadow.leaf]
        day_index = {d["t"]: i for i, d in enumerate( days )}
        decisions = [dict( d, ctx=day_index[d["event"]["t"]] ) for d in history["decisions"]]
        trajectory = {"days": days, "decisions": decisions, "view": self.view}
        with torch.no_grad():
            return float( values( self.critic, [( trajectory, len( days ) - 1 )], self.critic.config.get( "obj_vocab", [] ) )[0] )
