# AGENTS.md

Working notes for AI coding agents (and humans) in this fork of **fheroes2** — an open-source
reimplementation of the Heroes of Might and Magic II engine (GPLv2+).

This fork carries a research workstream on top of upstream: **AI-vs-AI self-play and an
AlphaZero-style battle engine**. Keep upstream conventions; keep local work in its own commits.

## Build (macOS, Apple Silicon)

```sh
# Dependencies: cmake >= 3.24, sdl2, sdl2_mixer (brew install cmake sdl2_mixer sdl2)
cmake -B build-release -DCMAKE_BUILD_TYPE=Release -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=ON   # LTO; autonomous runs / experiments
cmake --build build-release -j8
cmake -B build -DCMAKE_BUILD_TYPE=Debug             # Debug enables WITH_DEBUG (asserts + DEBUG_LOG)

# The CMake post-build step copies the binary to the repo root.
# ALWAYS run the game as ./fheroes2 from the repo root: the engine resolves game data
# relative to the executable location, so running build-release/fheroes2 directly fails
# with "No AGG data files found".
```

Game data: original HoMM2 assets are NOT in the repo. `bash script/demo/download_demo_version.sh`
installs the free demo (DATA/ + one .mp2 map). The demo lacks Price-of-Loyalty assets.

## Running AI-vs-AI games

Autonomous playtest mode (no UI, exits when done):

```sh
FHEROES2_AI_LOG=/tmp/fh2_ai.jsonl \
FHEROES2_AUTO_PLAYTEST=1 \
FHEROES2_AUTO_PLAYTEST_DAYS=7 \
FHEROES2_AUTO_PLAYTEST_MAP="Arena.mp2" \
./fheroes2
```

- `FHEROES2_AUTO_PLAYTEST` — value = number of playthroughs (all players become AI-controlled).
- `FHEROES2_AUTO_PLAYTEST_DAYS` — day limit per playthrough (default 365).
- `FHEROES2_AUTO_PLAYTEST_MAP` — file name from `maps/` (case-insensitive); default: first
  `.fh2m`/`.mp2` in alphabetical order. Both original `.mp2` and Resurrection `.fh2m` maps are
  supported in this fork.
- `FHEROES2_AUTO_PLAYTEST_SEED` — re-seeds the engine RNG (`Rand::SeedCurrentThread`) with
  `seed + playthrough id` before every playthrough: equal seeds (+ equal agent choices) replay
  byte-identical games (verified on the AI log). Unset = random games, as upstream.
- `FHEROES2_RNG_STREAMS=1` (with `FHEROES2_AUTO_PLAYTEST_SEED`; off by default = upstream behavior):
  separate random streams per turn — the game's generator is re-seeded from (game seed, day, player
  color, `FHEROES2_RESEED` salt from its day on) before every new day and every player's turn
  (`AIDecision::beginRandomStream`, called in `game_startgame.cpp`). A different strategic answer then
  changes the dice only until the next turn boundary, not for the rest of the game. Python:
  `StrategyEnv(rng_streams=True)`, `--rng-streams` in strategy_games/strategy_loop/label_noise/
  oracle_headroom. Battles were already seeded separately (map seed + armies); with the switch the
  battle seed leaves the troop COUNTS out (`computeBattleSeed`, `AIDecision::randomStreamsActive`): one
  peasant more used to give a battle entirely other dice. First noise check (per-turn streams only,
  seeds 301-330, hero label): luck sd -10%, clear differences 10 -> 14 / 90 — small.
- `FHEROES2_AI_LOG` — JSON-lines event log of the AI (see `AI_LLM_PROTOCOL.md`), written by
  `AILog` (`src/fheroes2/ai/ai_log.*`). Unset = disabled, zero cost.

Notes:
- Speed: the autonomous mode sets `AIMoveSpeed(0)` like upstream's interactive playtest does.
  Before 2026-09-27 it did not, and `AI::HeroesMove` slept in movement-animation delays ~95% of
  the time: a 7-day 2kings game took ~63 s, now 1.6 s (identical game log). If playtests get
  slow again, `sample <pid>` the engine and look for `SDL_Delay` under `HeroesMove`.
- Headless video (2026-10-21): with a real window `StatusPanel::drawAITurnProgress` waits for vsync in
  `CAMetalLayer nextDrawable` (~75% of the main thread). `SDL_VIDEODRIVER=dummy SDL_VIDEO_DRIVER=dummy`: 30-day
  Battlefi 6.6-10.8 s -> 3.9-4.1 s, AI log byte-identical. Every engine spawned from `rl/` gets it
  (`engine_bridge.headless_env`, a value set by the caller wins). A dummy AUDIO driver makes the engine exit.
- What is left (dummy driver): ~87% `getPriorityTargetImpl`, ~60% full-map `AIWorldPathfinder::processWorldMap`
  (Thechaos 30d: 8.5 of 13 s), battles ~7%. A multi-slot pathfinder cache does NOT help (measured, LRU up to 32
  slots, 3 maps x 2 seeds): `world.resetPathfinder()` runs ~10x per recompute (`Tile::setMainObjectType` on every
  hero step, `Tile::ClearFog` per revealed tile), 0 hits under today's invalidation, and even with no invalidation
  at all ~60% of the would-be hits differ from the fresh result. Faster means a faster `processWorldMap` itself
  (inner loop: `isMovementAllowedForColor`, `getMovementPenalty`, `isPassableFrom`), not caching it.
- Faster pathfinder pass (2026-10-21, AI logs byte-identical on Battlefi/Thechaos/2kings x seeds 7, 8; Debug
  without asserts): (1) `WorldPathfinder::_allowedDirections` — per `processWorldMap` run, a tile's 8-direction
  movement mask is computed on its first expansion and reused: the pass is a FIFO relaxation (SPFA), a tile is
  expanded 1.5-2.3x; (2) `AIWorldPathfinder::getObjectsOnTheWay` without its per-call `std::set` (~20% of the AI's
  map time on Thechaos went to its allocations); (3) LTO in `build-release` (inlines the tiny cross-file tile and
  direction helpers; full build ~70 s). Cycles per 30-day game: Battlefi 9.2G -> 7.6G, Thechaos 39.3G -> 24.9-26.3G.
  A real Dijkstra would cut more but changes games: the step cost depends on the remaining move points and the
  predecessor ("last move", boats), and equal-cost ties are decided by the processing order. Measure engine speed
  with `/usr/bin/time -l` (instructions retired / cycles elapsed), wall time on the laptop is too noisy.
- Maps that work well for multi-player benchmarks: `Battlefi.mp2` (6 players), `Thechaos.mp2`
  (5), `2kings.mp2` (2, small), `Arena.mp2` (4, tiny). Some maps (e.g. Crystalemania,
  Champions Charge) produce no events at all in the autonomous mode — probe before using.
- Use **Release** for playtests: `.fh2m` maps may reference Price-of-Loyalty artifacts, which
  trigger an `assert(0)` in Debug builds (`maps_tiles_helper.cpp`) but are skipped in Release.
- Maps live in `maps/` (untracked data: `*.mp2`, `*.mx2` are git-ignored; `*.fh2m` from upstream
  are tracked). Do not commit map packs.

## Workstream layout

- Branch `feature/az-battle-engine` — AlphaZero-style battle engine research (all commits below
  are on top of upstream `master`, commit `96cf68495`):
  - `858f1fad2` AILog event stream + autonomous playtest mode + AGENTS.md
  - `5479006f` headless battle server + `rl/` prototype skeleton
  - `5558e14d` strategic decision protocol (`AIDecision`)
  - `d27c37d6` batched replay op + 60s protocol watchdogs
  - `d12cfd475` transformer body GPT2 → Qwen3 + test-coverage pass (63 tests)
  - `48f2a26cd` battle-state snapshot/restore + `suggest` op + `rl/gate.py` (see "Gate runner" below)
  - battle-agent channel for real battles + `rl/battle_agent.py` (see "Battle-agent channel")
  - unified game agent + `tempo` strategic policy + channel-fallback fixes (see "Unified game agent")
  - C++ hardening: legal moves == engine validation, illegal commands answered with an error,
    `wseed` reset, robust stack parsing, SIGPIPE-safe agent channels (+ integration tests)
  - hero battles in the MCTS replica: commanders replicated via save-game serialization (see
    "Battle-agent channel"); then full replication (sieges, towns, hero spells)
  - expert data v3 from real battles + wide-unit tail strikes + 1460-slot encoding + transformer
    sizes (see "Expert data v3 and retraining")
- `rl/` — Python side of the research (renamed from `az/` on 2026-09-28; the venv moved with it:
  `rl/.venv/bin/python`, data in `rl/data/`, checkpoints in `rl/models/`):
  - `engine_bridge.py` — battle environment client (`BattleEnv`), with 60s read watchdogs
  - `mcts.py` — PUCT search; node states materialize via battle-server snapshots when the
    engine supports them (fallback: batched replay on top of the main line)
  - `selfplay.py` — battle self-play runner, records `rl/data/games.jsonl`
    (state, legal moves, MCTS visit counts, outcome) and verifies determinism per game
  - `gate.py` — win-rate runner: our MCTS (optional trained net) vs the built-in BattlePlanner
    (via `suggest`), sides alternate, determinism-checked per battle
  - `battle_agent.py` — external agent for real battles (random|planner|policy|mcts)
  - `game_agent.py` — one agent for both channels; `strategy_policies.py` — strategic policies
  - strategic layer = hero targets + building + hiring (see "Strategic protocol");
    `strategy_bench.py` — paired benchmark; `strategy_rollout.py` + `strategy_model.py` —
    counterfactual labels and the learned strategic policy (all four query kinds)
  - `harvest_battles.py` — real battle setups from seeded built-in games (gen_expert/gate input)
  - `strategy_env.py` / `strategy_run.py` — full-game strategic layer: policies
    `greedy|random|builtin`, records `rl/data/strategy_<policy>.jsonl`
- C++ side:
  - `src/fheroes2/battle/battle_server.*` — headless battle server
  - `src/fheroes2/battle/battle_arena.*` — snapshot capture/apply + mid-round resume
  - `src/fheroes2/ai/ai_log.*` — JSONL event log
  - `src/fheroes2/ai/ai_decision.*` — strategic decision protocol
  - `src/fheroes2/battle/battle_agent.*` — battle-agent channel for real battles
  - `Arena::Turns()/UnitTurn()` action-provider overloads — the seam for external drivers
- `AI_LLM_PROTOCOL.md` — event-log schema (the observation infra is reused for training data).

## Battle-agent channel (real battles, committed 2026-09-27)

`FHEROES2_BATTLE_AGENT=1` (with `FHEROES2_AUTO_PLAYTEST`) — at every AI unit activation
`Arena::UnitTurn` asks an external agent for the action (hook in the AI branch; `battle_action`
log events carry `src:"agent"|"planner"`). Runner: `rl/battle_agent.py --policy
random|planner|policy|mcts` (full wire format in `rl/README.md`, "Real-battle integration").

- C++: `battle_agent.{h,cpp}`; `Battle::Loader` sends `battle_start` (seed, tile, wseed,
  `searchable` (always 1 now), per side: stacks as `[slot,mon,count]`, spread formation, color
  `c`, for a hero-led side `hid` + `hero`, `garrison:1` when the defenders are the castle's
  garrison; on a castle/town tile the castle's serialization `castle`) and `battle_end`. Agent gone =>
  permanent built-in fallback; an illegal action falls back for that decision only and reports
  `battle_fallback`. Agent replies: `action` / `planner` / `skip`.
- C++: `battle_server.{h,cpp}` — shared `SerializeArenaState`/`EnumerateLegalMoves`; the `new`
  op accepts army slots (`"0:13x30,2:21x25"`), formation flags `sat`/`sdf`, `wseed`
  (0 = keep the pinned default), colors `acol`/`dcol`, commanders `ahid`/`ahero`,
  `dhid`/`dhero`, the castle `castle` and `dgar` (garrison defends).
- Hero battles (2026-09-27): the commander travels as the hero's **save-game serialization**
  (`Battle::EncodeCommander` = `operator<<(Heroes)`, hex, ~700 chars) instead of a hand-picked
  stat list — primary/secondary skills, artifacts, spell book, spell points, visited objects
  (morale/luck sources) and the army are all exact. The replica restores it into the world's
  hero with the same id (same map loaded) at EVERY arena rebuild (the hero state goes back to the
  battle start) and fights with the hero's army. Two more things had to match: (1) army colors
  (real neutral armies are color 0, the replica used RED/BLUE); (2) player control — the
  battle server now makes every player of the map AI-controlled like the autonomous playtest:
  the bad-morale roll draws an extra random number for AI units, so a human slot in the replica
  shifted the RNG stream (found by diffing the arena RNG state per mirrored move).
  Result: 0 desyncs over ~30k decisions (Battlefi/Thechaos 30 days, 2kings, Arena); before: 269
  of 642 decisions of a 7-day Battlefi game degraded.
- Full replication (2026-09-27): EVERY real battle is searchable — sieges, town battles and hero
  spells included.
  - Castles travel like heroes: `Battle::EncodeCastle` = `operator<<(Castle)` (buildings incl.
    towers/moat/fortifications/captain's quarters, the captain, garrison, owner), restored into
    the replica world's castle on the battle tile before the heroes (their castle modifiers look
    it up); `dgar` makes the castle's army the defenders.
  - Hero lookups by position: `Castle::GetHero()`/`Heroes::inCastle()` search heroes by map
    position and `world.getCastleEntrance()` checks the tile's object type, which for a tile
    with a hero comes from THAT hero's `_objectTypeUnderHero`. The battle server therefore clears
    all heroes from the map tiles once after loading (`clearHeroesFromTiles`) and parks every
    hero at (-1,-1) before each battle (`parkAllHeroes`); only the restored commanders stand on
    the map. Found as a "bad battle setup": a map-placed starting hero on a castle entrance,
    restored by an earlier battle with its real-game state, made the castle vanish.
  - Snapshots capture sieges and commanders (`ArenaSnapshot`): towers (unit state + destroyed
    flag), bridge (destroyed/down), the per-round catapult/tower flags (now `Arena` members
    `_catapultActedThisRound`/`_towersActedThisRound`, reset by `Turns()`, kept by
    `resumeRound()` — they used to be locals of `runRound()`, a resumed round would re-fire the
    catapult), and per side the commander's spell points + `SPELLCASTED`. Walls are board cells.
  - Hero spells are legal moves: `EnumerateSpellCasts` (appended after SKIP) mirrors the battle
    interface's rules — combat spell, `CanCastSpell`, not `isDisableCastSpell` (one spell per
    round, Sphere of Negation, elemental rules), a valid target: no target (mass/summon/
    Armageddon/Earthquake: `[-1, spell]` on the wire), every live unit's head cell that
    `AllowApplySpell` accepts (Mirror Image too), graveyard cells for resurrection, all 99 cells
    for area spells, and unit x passable empty cell for Teleport (`[dst, src, spell]`).
    `isAcceptableCommand` accepts a SPELLCAST iff the enumeration contains it. After a cast the
    same unit gets another decision (the unit's turn is not over), now without spells.
  - State replies carry `"heroes":[{side,sp,cast}]` (commander sides only) and, in sieges,
    `"siege":{"cells":[[idx,obj]...],"towers":[l,c,r],"bridge":0|1|2}`; both are in the
    replica sync check (`STATE_SYNC_FIELDS`).
  Verified: 0 desyncs over ~58k decisions (6 games, 32 castle/town battles incl. sieges, 38
  agent spells; Debug too); the built-in AI's spells (`suggest`) are always in the legal list.
- MCTS mode searches in a headless replica rebuilt from `battle_start`; every agent move is
  mirrored and the state diffed (`turn/cur/units/obstacles/heroes/siege`) — first mismatch
  degrades the rest of the battle to policy/planner.
- Gotchas: decision queries arrive as `"ev":"state"` WITH a `"bid"` field (don't wait for a
  `battle_state` event); the reader must be a byte-level line assembler (states exceed the pipe
  buffer, buffered readline + select() starve); the replica must load the same map
  (`BattleEnv(map_name=...)`) or obstacles mismatch at the root. `BattleEnv` strips
  `FHEROES2_AI_LOG`/`FHEROES2_BATTLE_AGENT`/`FHEROES2_STRATEGY_SERVER` from the child env
  (`CHILD_ENV_BLOCKLIST`): before that the replica appended its own `battle_start`/
  `battle_action` events (`t:0`, colliding battle ids) to the real game's AI log.
- Verified: `random` — full 7-day playtest, 466 decisions; `mcts --sims 4` — ~300 ms per
  searched decision, replica synced in every searchable battle. Release build, zero warnings.
- Agent death: with a channel enabled the engine ignores SIGPIPE (`prepareChannel`/
  `prepareDecisionChannel`), so an agent process that exits no longer kills the game (was exit
  code -13); the next read hits EOF, the channel breaks, the built-in AI finishes the game.
- Round limit: engine battles have no round limit, so `BattleAgentRunner` hands a battle to the
  built-in AI once `state["turn"] > max_battle_turns` (default 30, `DEFAULT_MAX_BATTLE_TURNS`,
  `--max-battle-turns` in both `battle_agent.py` and `game_agent.py`). Without it two MCTS sides
  without a network never engaged (131 165 moves in one battle).
- Known limitations (documented, not fixed): retreat/surrender are not agent actions (the
  built-in AI never gets to decide them while the agent answers); a battle the agent hands to
  the built-in AI (round limit, `planner` replies) is not mirrored, so the replica is not used
  after that; `clang-format` is not installed in this sandbox (style matched by hand).

## Unified game agent (committed 2026-09-27)

- `rl/game_agent.py` — ONE process serves both channels (`AIDecision` hero targets +
  `BattleAgent`): `GameAgent` subclasses `BattleAgentRunner` and consumes strategic events in
  the `_handle_event` hook; `extra_env` adds `FHEROES2_STRATEGY_SERVER=1`. The battle-only runner
  pops a stray `FHEROES2_STRATEGY_SERVER` from the env (else the engine blocks on decisions
  nobody answers).
- `rl/strategy_policies.py` — `greedy|random|builtin|tempo` (shared with `strategy_run.py`);
  context-aware policies implement `observe_turn(turn_context)` (both runners call it).
  `tempo` = gamma^(extra travel turns) x claim penalty for tiles another hero took this kingdom
  turn. Honest status: on 2kings week 1 all candidates are within one turn, `tempo` == `greedy`
  (0/25 deviations) — needs longer games / bigger maps to evaluate.
- C++ fixes found on the way: (1) in both `ai_decision.cpp` and `battle_agent.cpp`,
  `markChannelBroken()` and `isChannelBroken()` used DIFFERENT function-local statics, so the
  "permanent fallback" never engaged (every later query was still written to a dead agent) —
  now one shared `channelBroken` flag; (2) `game_end` was emitted only with the strategic
  channel — now also with the battle agent alone (`sendGameOver` no longer self-gates; the
  caller in `game_auto_playtest.cpp` checks both channels). Also `battleBegins` now checks the
  broken flag (it used to write `battle_start` to a dead agent).
- Verified: 2kings 7 days tempo+random — 87 strategic + 76 battle decisions, ~60 s, outcome on
  all records; battle-only runner now receives `game_end`.

## Strategic benchmark (committed 2026-09-27)

- `rl/strategy_bench.py` — paired head-to-head: per seed one control game (all built-in) + one
  game per color where only that color uses the policy (`strategy_policies.ForColor`); verdict
  per (seed, color) by (outcome, castles, army strength) from `game_end`; exact sign test +
  bootstrap CI in the summary. Sanity: `--policy greedy` gives 100% `equal` with 0 overrides.
- Engine support: `FHEROES2_AUTO_PLAYTEST_SEED`; `"p":"<Color>"` in `turn_context`/`decision`;
  `game_end` results carry `k`/`h`/`str`/`g` (castles, heroes, army strength, gold).
  `ai_planner_hero.cpp` accepted agent picks only for `chosen > 0` — tile 0 was silently
  ignored; now `>= 0`.
- Result — `tempo` is NOT better than the built-in AI (kept only as a cheap baseline):
  2kings 14d: 1 better / 13 equal / 2 worse (p=1.0); Battlefi 30d: 16/29/15 (p=1.0, mean
  d_str +273, CI [-32, +638]); Thechaos 30d: 8/31/11 (p=0.65, CI [-145, +2314]). The built-in
  value already accounts for distance; tempo overrides rarely (reports in `rl/data/bench_*.json`).
- `StrategyEnv` had the select()+buffered readline() deadlock (turn_context + decision in one
  chunk -> the decision sits in Python's buffer, the engine waits for the reply; shows up under
  load as a 60 s TimeoutError). It now uses `rl/line_reader.py` (`LineReader`, shared with
  battle_agent.py). NEVER read engine pipes with select() + readline().

## Learned strategic policy (all four query kinds, 2026-09-27)

- **Machine load rule (user request, repeated 2026-09-28):** ONE heavy job at a time — a
  training, a generation/benchmark run, a full build or the test suite, never two together; check
  `ps` for leftovers (engines, replicas, trainings) before starting one. Overlapping a 50m
  training with builds and test runs filled the 16 GB laptop and it had to be restarted.
- Earlier form of the rule: the user's laptop must stay usable — at most **2**
  parallel engines (`--jobs 2`, the default now), engines run under `nice -n 10`
  (`StrategyEnv(niceness=10)`), torch limited to 2 threads, and never train while a
  generation/benchmark run is going. 8 jobs + training overloaded it (and a starved engine
  tripped the 60 s read timeout).
- `rl/strategy_rollout.py` — counterfactual labels for EVERY strategic query kind (hero
  `target`, `build`, `hire`, `army` budget): the base seeded game enumerates queries; for a
  sampled query n (day t, color p) the baseline branch replays to day t+H with built-in answers,
  each alternative branch replays identically but answers option j at n. Label = p's stat delta
  at t+H vs the built-in answer (label 0). The built-in answer is known for every kind (target:
  top candidate, build: the base game's `build_result`, hire: `bi`, army: 100%). Valid because
  the day limit only cuts the game (prefix identical, verified) and every branch re-checks query
  n (`Branch.expected`; a branch answers only its expected query). Failed/stuck branches are
  skipped with a log line instead of killing the run. Data:
  `rl/data/strategy_rollouts_all_<map>_h<H>.jsonl`; old target-only files
  (`strategy_rollouts_<map>_h<H>.jsonl`) are converted on load (`convert_legacy`).
- `rl/strategy_model.py` — ONE advantage model per kind (ridge / tiny MLP, saved as JSON,
  model format `version: 2`, fixed feature width per kind) over option + context features;
  label = d_str + 2000*d_castles + 10000*d_outcome; leave-seeds-out CV measured by the realized
  gain of the argmax policy, stored in the model file. Enable rule per kind: `--rule all`
  (default: every kind answered), `--rule ci` (95% bootstrap lower bound of the CV gain > 0 —
  the setting for quality work), `--rule mean` (mean > 0; proved misleading). A disabled kind
  keeps the built-in choice (`skip`).
- `strategy_policies.LearnedPolicy` (`--policy learned --model rl/models/strategy_model.json`,
  `game_agent.py --strategy learned --strategy-model ...`) answers all four kinds and still
  reads the first, target-only model format.
- First round, target-only model — results (Battlefi, 17 seeds 101-117, 425 decisions, H=7): alternatives vs built-in 209 better /
  335 equal / 183 worse; label std 1524 vs mean 130 — dominated by chaos (a different pick
  reshuffles the RNG stream). CV gain +97/decision, 95% CI [-35, +232] (not significant).
  Bench (seeds 1-10, 30 days): army strength **+1066, CI [+352, +1873]** (significant), but
  castles -0.15 and one extra loss -> verdict 23 better / 5 equal / 32 worse (p=0.28). The model
  trades castles for army; not an improvement by the benchmark's (outcome, castles, strength)
  order. Model file is out of git (`rl/models/`); retrain with the command in the module doc.
- Ideas for the next round: shorter horizons (1-3 days) to cut chaos, several horizons per
  decision, a much larger castle weight (or a castle-only classifier as a veto), more seeds
  (generate overnight with `--jobs 2`), a placebo branch to measure the pure-chaos spread.

## Model-driven game, end to end (2026-09-27)

One process plays whole games with every decision from models/search:
`rl/.venv/bin/python rl/game_agent.py --strategy learned --battle mcts --sims 4 --map Battlefi.mp2 --days 7`
(strategy: `rl/models/strategy_model.json` via `--strategy-model`). Verified: 7-day Battlefi game in
~6 s, 568 strategic queries (the model answered all four kinds; 21/21 agent builds applied) +
1216 battle decisions (1076 by MCTS, replica synced for 1110). Quality is NOT the goal yet (user
decision): the default model file is trained with `--rule all` (every kind answered); the
strict `--rule ci` enabled no kind (CV 95% CIs: target [-13, +214], build [-24, +275], hire
[-5, +617], army [-158, +165]); the all-kinds "mean" model was clearly worse in the paired bench
(10 better / 50 worse, -0.5 castles, -1593 army strength, +5703 unspent gold — it hoards: the
7-day label horizon makes not spending look free). Fix the labels before tuning models.

Two things this uncovered (both fixed, both tested):
- **Endless battles.** Engine battles have no round limit; two sides driven by MCTS without a
  network danced forever (131 165 moves in one battle, no attack). `BattleAgentRunner` hands a
  battle to the built-in AI after `max_battle_turns` rounds (default 30, `--max-battle-turns`).
- **Quadratic battle server.** Every main-line op (`action`, and `replay([])` at the start of
  every MCTS search) rebuilt the arena and replayed the whole main line; the illegal-command
  validation made it worse (pathfinder per replayed command). Now the server keeps a snapshot of
  the main-line end: `action`/`replay` restore it and apply only the new commands (validated);
  replay-from-root remains as the fallback (battle over) and as a reference: `replay` with
  `"full":1` / `BattleEnv.replay(path, full=True)`. Test: fast path == full replay at every step
  of long random battles.

## LLM agent via TRL GRPO (2026-09-27, not trained yet)

fheroes2 as a multi-turn tool-calling environment for TRL's `GRPOTrainer(environment_factory=...)`
(trl 1.14 + peft installed in `rl/.venv`; torch/transformers were not touched by the install).
- `rl/grpo_env.py` — `HeroesStrategyEnv`: one seeded game per episode, the LLM plays ONE color on
  the strategic layer (target/build/hire/army; battles and the other players stay built-in).
  `reset(**row)` starts the engine and returns the first question (TRL appends it to the prompt),
  the only tool `choose(option)` answers and returns the next question, `get_reward()` finishes the
  game with built-in answers if the model stopped / ran out of tokens and scores it: (score - score
  of the cached all-built-in control game) / 1000 - 0.1 x invalid calls - 1.0 x unanswered share;
  score = str + 2000 x castles + 10000 x outcome. TRL turns EVERY public method into a tool: keep
  helpers `_private`. Questions without a real choice (0-1 candidates) are auto-skipped; targets
  are capped at `max_options` (8), build/hire lists never (the built-in pick can be anywhere).
  Every question marks the built-in choice ("<- default AI"); building has an explicit "let the
  default AI decide" option (= `skip`): an explicit "build nothing" is NOT equivalent to the
  built-in "nothing" (the game diverged). Names come from the engine headers (`rl/game_names.py`).
- Measured on 2kings, 7 days, one color: 16-22 real choices, ~4-5k tokens per episode (Qwen2.5
  template), 1.5-3 s of engine time. Echoing the advisor gives reward exactly 0 (tested on the
  real engine). No engine-side read timeout on strategic answers (blocking getline), so slow
  generation is fine; one idle engine process per open episode.
- Raw Qwen2.5-0.5B-Instruct answers with plain text ("0", "pick 2"): 1/16 samples was a proper
  tool call. Hence `rl/grpo_sft.py`: `gen` plays the built-in AI's choices into SFT conversations
  (exact replays of the control game, reward 0 checked per episode), `train` = LoRA SFT with
  `assistant_only_loss` + merge (saves the tokenizer with the ORIGINAL chat template, so TRL
  recognizes it for tool-call parsing). Then `rl/grpo_train.py --model rl/models/grpo_sft ...`.
- Tests: `rl/tests/test_grpo_env.py` (fake engine; one-step GRPOTrainer and SFTTrainer smokes with a
  tiny random Qwen2 + the cached Qwen2.5 tokenizer; real-engine expert == control).

## Next (plan)

0. Expert data regenerated (v3, real battles included), ResNet retrained and gated — see
   "Expert data v3 and retraining". Open: the 50m transformer, less overfitting (early stopping,
   more battles), self-play data on top of the expert warm start.
1. (done: see "Strategic benchmark" — tempo is no better than builtin.)
1b. Strategic layer integration — done: targets + building + hiring + army budget; the learned
    policy drives all four kinds end to end together with MCTS battles (see "Model-driven game").
2. Strategic model quality (after the integration): longer / multi-horizon labels (the 7-day
   horizon rewards hoarding), gold in the label, then the strict CV rule and the paired bench.
   Earlier round: target-only model — first round done (see "Learned strategic policy"): more army,
   fewer castles, not a net win yet. Next round: shorter horizons / castle weight / more data.
3. (done: every real battle replicates exactly — heroes, sieges, towns, hero spells; see
   "Battle-agent channel". The nets got spell slots, see "Transformer architecture"/encoding.)

## Gate runner (rl/gate.py)

Plays our engine vs the built-in BattlePlanner: `rl/.venv/bin/python rl/gate.py --battles 40
--sims 32 --model rl/models/<ckpt> --arch transformer --device mps`. Sides alternate between
battles (att/def fairness); the built-in side moves via the `suggest` op (planner action is
reported, the client applies it through the normal `action` op), every battle is
determinism-checked by replay. With `--sims 0` there is no agent — the runner requires at
least 1 sim; without `--model` the search uses uniform priors + the material heuristic
(phase-1 baseline). Baseline at 12 sims: pure MCTS loses to the built-in AI (~17% wins on a
6-battle smoke); meaningful numbers need a trained net and bigger sims counts.

**CRITICAL (2026-09-27): action encoding was wrong since stage 2.** `encoding.action_index` and
`transformer_model.decompose_action` read the wire args in constructor order, but the wire is
in REVERSE order (see the `Command` note in the protocol section). Every MOVE of a unit mapped
to `MOVE_BASE + uid` (a real root state: 46 legal moves -> 2 distinct indexes) and ATTACK
fields were scrambled. Consequences: the "~97% imitation accuracy" below is an artifact (the
targets collapsed), every checkpoint in `rl/models/` is invalid, and net-guided MCTS/gate
numbers are meaningless. Fixed via `encoding.ctor_args()` (the single decoding point); the unit
test fixtures had been written in the same wrong order, so they never caught it — the
integration test `test_real_legal_moves_map_to_distinct_action_indexes` now checks real engine
output. Retrain from freshly generated data before any new numbers.

**Known data issue (legal moves, 2026-09-27)**: any `games.jsonl`/`expert.jsonl.gz`/battle-agent
record generated before the legal-move fix may contain phantom legal moves (no-ops in Release)
in battles with wide units or archers; MCTS visit counts over them are meaningless and the
legal-move index space differs. Regenerate data before the next training run.

**Known data issue**: before the replay-op fix (see protocol section), the batched search
replay ignored the search path — every MCTS node materialized the main-line-end state, so
visit counts in any `games.jsonl` produced before that fix are degenerate. Regenerate
self-play data before training on it. Expert data (`expert.jsonl.gz`, `auto` op) is not
affected.

## Battle server protocol (v1, JSON lines)

Ops (stdin): `new` (seed, `att`/`def` as `"monIdx x count,..."`, optional `tile`),
`action` (act = `CommandType` int, args = `Battle::Command` values), `reset`,
`replay` (batched: `acts[]` + `lens[]` + flat `args[]` — resets and applies the whole path
inside the engine in ONE roundtrip; the workhorse of MCTS), `snap`/`restore`/`snap_free`
(battle-state snapshots, see below), `suggest` (the built-in AI's action for the unit to
move, not applied), `quit`.

Illegal commands (2026-09-27): every command of an `action`/`replay`/`restore` path is checked
at its decision point (right unit, a type the enumeration produces, `Arena::isValid*Command`).
An illegal one stops the path and the op answers `{"ev":"error","what":"illegal action"}`
instead of a state; `action` keeps the old main line, `restore` stores no `save_as` snapshot.
Before this, Release silently dropped the command (state unchanged) and Debug hit `assert(0)`.

`new` extras: army slots `"0:13x30,2:21x25"`, formations `sat`/`sdf`, `wseed` (0/absent = the
pinned default 20260926 — never the seed of a previous `new`; it used to stick), colors
`acol`/`dcol`, commanders `ahid`+`ahero`/`dhid`+`dhero` (a commander that cannot be restored ->
`{"ev":"error","what":"bad battle setup"}`), castle `castle` + `dgar` (see "Full replication").
Malformed stack
tokens are skipped (parsing via `std::from_chars`; `std::stoi` used to throw and kill the engine).

Replies (stdout): `{"ev":"state","turn":n,"cur":uid|-1,"units":[{u,side,mon,q,hpl,i,ti,sp,
shots,moved}],"obstacles":[...],"heroes":[{side,sp,cast}],"siege":{...}(sieges only),
"legal":[{act,args},...],"result":"att|def|draw"}`. `legal` includes hero SPELLCASTs
(`EnumerateSpellCasts`).
`legal` is present only when `cur != -1`. `EnumerateLegalMoves` filters every geometric
candidate through `Arena::isValidMoveCommand`/`isValidAttackCommand` — the SAME checks
`ApplyActionMove`/`ApplyActionAttack` run (lifted out of their lambdas in battle_action.cpp),
so the legal list and the engine cannot diverge. Before 2026-09-27 the list over-approximated
(cells that are not the head of a reachable wide-unit position, melee of non-blocked archers,
shots of blocked archers, moat cells). `suggest` adds `"expert":{act,args}`. Unknown
snapshot ids answer `{"ev":"error","what":"unknown snapshot id"}`.

Replay semantics (fixed — see the bug note below): the batched path is applied **on top of
the main line** (main line untouched); the `action` op extends the main line instead. So a
search may only run while the main line ends at the search root (selfplay/gate satisfy this:
every `action` rebuilds the main line).

Main-line fast path (2026-09-27): the server keeps a snapshot of the main-line end. `action`
and `replay` restore it and apply only the new commands (still validated) instead of rebuilding
the arena and replaying the whole main line from the root — that was quadratic in battle length
(worse with per-command validation). Replay-from-root remains the fallback (battle already over)
and the reference: `replay` with `"full":1` / `BattleEnv.replay(path, full=True)`. The fast
path must stay equal to the full replay (tested at every step of long random battles).

Snapshots (battle-state search support, `Battle::ArenaSnapshot`):
- `snap` stores the current pause-point state under a client-chosen id; `restore` rewinds to
  it and may apply a path suffix and save the result under another id — ONE roundtrip per
  search-tree node; `snap_free` releases all stored snapshots.
- Snapshots hold plain data (unit states by value, board cells, graveyard/order/rng) and are
  owned by the **BattleServer**, so they survive the arena rebuilds that every main-line op
  performs; a `new` battle invalidates them.
- Restoring resumes mid-round (`Arena::resumeRound` → the interrupted `UnitTurn` continues
  directly). The resumed unit's morale was already drawn before the pause — `UnitTurn` skips
  the `SetRandomMorale` draw when resuming (`resumeMidTurn` flag), otherwise the RNG stream
  diverges (this bit us once).
- Sieges and commanders are captured too (towers, bridge, catapult/tower round flags, spell
  points + SPELLCASTED). `UnitSnapshotState` (battle_troop.h) / `ArenaSnapshot` must be extended
  whenever `Unit`/`Arena` (or a commander) gains mutable battle-relevant state.

Guarantees and invariants (do not break):
- Battles are deterministic: same (stacks, tile, seed, action sequence) → identical battle.
  Batched replays of identical inputs are bit-identical (verified).
- In battle-server mode the world seed is pinned (`world.SetMapSeed(20260926)` in
  `RunBattleServer`): obstacle placement on the battle tile derives from the world seed,
  which `World::Defaults()` otherwise randomizes per process — without the pin, generated
  datasets are irreproducible across engine restarts (within a process everything is
  deterministic).
- Exactly one state reply per request; the client replies to a decision before sending any
  control op (a control op at a decision point unwinds the battle via `AbortBattle`).
- **Only one `Arena` instance may exist** (static pointer): destroy the old arena BEFORE
  constructing the new one (`_arena.reset()` first — this bit us once).
- `Command` has no public constructor from a runtime type; use `Command::FromRaw(type, values)`.
  Command values are stored in **REVERSE** ctor-param order (the ctor pushes the parameter pack
  right-to-left) and serialized as-is: MOVE is `[dst, uid]`, ATTACK is `[dir, tgt, dst,
  defenderUid, uid]`, SKIP is `[uid]`. `ApplyAction*` reads them via `GetNextValue()` from the
  back, i.e. in ctor order. To decode a command in C++, copy it and call `GetNextValue()` like
  the engine does (see `isAcceptableCommand` in battle_server.cpp) — never index by hand.
  (An earlier version of this file claimed ctor order; that was wrong and cost a debug round.)

## Strategic protocol (AIDecision)

Engine → agent: `turn_context` (per AI turn: day, resources, castles, heroes with army
strength) and four kinds of choice queries — `decision` (hero target: all positive-value
candidates from `Planner::getTargetCandidates()`), `build` (per castle at the end of the turn:
every building allowed by difficulty rules and affordable now or via a marketplace trade;
followed by `build_result`; since 2026-10-26 `bi` = the built-in pick, a dry run), `hire` (castle x tavern-offer candidates + the built-in choice
`bi`) and `army` (before a castle hires monsters: the affordable offer). Agent → engine: `pick`
/ `build` (`b`=0: nothing) / `hire` (`castle`=-1: none) / `army` (`pct` budget) or `skip`
(built-in choice) for any query; a non-candidate answer = built-in choice. Full wire format:
`rl/README.md` "Strategic layer".

Strategic layer implementation notes (2026-09-27):
- Hooks: `AI::Planner::CastleTurn` (build; defensive castles still `reinforceCastle` first),
  `AI::Planner::purchaseNewHeroes` (hire; `recruitHero(castle, hero, buyArmy)` overload applies
  the choice with the same army-buying rule). Candidate enumeration iterates all 32
  `BuildingType` bits through `Castle::CheckBuyBuilding` (safe for every bit).
- Army: `reinforceCastle( castle, reason )` asks for a budget percent of the kingdom's funds
  (reasons "defense"/"visit"/"hire"); the built-in composition logic runs with
  `getRecruitLimit( monster, funds - reserve )`, reserve = funds - funds*pct/100. pct=100 is
  byte-identical to the built-in path (reserve 0); below 100 troop upgrades are skipped
  (they are paid without a budget check). Monster purchases by heroes at map dwellings stay
  built-in. An agent build answer also skips the built-in boat purchase of `CastleDevelopment`.
- Invariant (tested): answering every build/hire query with the built-in AI's own choice
  replays exactly the all-`skip` game. NOT guaranteed: channel-on vs channel-off games — the
  hire query materializes the tavern offer (`Kingdom::GetRecruits()` may generate heroes and
  consume RNG) when the built-in AI would not look at it. Always compare against channel-on
  controls (strategy_bench does).
- The soft hero limit of the built-in AI does not bind the agent (up to the kingdom maximum). Broken/gone agent
=> permanent fallback to the built-in AI. After each playthrough: `game_end` with per-player
results. Enabled with `FHEROES2_STRATEGY_SERVER=1` together with `FHEROES2_AUTO_PLAYTEST=1`.

## Timing rules and measurement conventions

- **60-second timeouts everywhere**: bridges raise `TimeoutError` instead of blocking forever;
  shell commands run with a 60s cap. Never leave a protocol read unbounded.
- Measured hot path (Release, small armies): ~3 000 full state replies/s (each includes legal
  move enumeration), ~19 000 raw action roundtrips/s; batched replay = one roundtrip for a
  whole path. Battle-state snapshot/restore (C++ `ArenaSnapshot`, see protocol section) is
  implemented: MCTS node materialization is O(1) restore+suffix instead of replay-from-root —
  measured ~3.3x search speedup at main-line depth 30 / 200 sims, with visit counts identical
  between the replay and snapshot descent paths (both verified equivalent).
- In this sandbox, interactive pipes to the game are unreliable; for deterministic runs use
  static stdin files (`cat cmds.txt | ./fheroes2 > out.txt`) or a PTY with ECHO disabled.

## Environment pitfalls (learned the hard way)

- Run the game as `./fheroes2` from the repo root — data paths resolve relative to argv[0].
- Several agent sessions may share this checkout (2026-10-21: another session's commit swept up temporary C++
  instrumentation from the working tree). Commit only explicit paths (`git add <files>`, never `-A`/`.`), and do
  C++ experiments in a separate worktree: `git worktree add ../fheroes2-x`, then in it `ln -s ../fheroes2/DATA DATA`
  and link every file of `../fheroes2/maps` into its tracked `maps/` (a plain `ln -s .../maps maps` lands inside
  it). Its own `build-release` and `./fheroes2` leave the shared binary alone (the post-build step overwrites the
  root `./fheroes2` with whichever build ran last — a Debug build too).
- LTO lives in the CMake cache of `build-release`: a build dir configured before 2026-10-21 (e.g. on the training
  server) needs one `cmake -B build-release -DCMAKE_BUILD_TYPE=Release -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=ON`.
- `json.dumps` must use `separators=(",", ":")` and the C++ side must be whitespace-tolerant
  (early desync was caused by `"att": "..."` vs `"att":"..."`).
- `pkill -9 -x fheroes2` before protocol runs — killed test runs leave zombies.
- Python 3.14 (brew) — check torch wheel availability before planning training; use a
  dedicated venv if needed.
- `args.def` is a syntax error in Python (`def` is a keyword) — use `dest=` in argparse.
- Map support in autonomous mode: `.fh2m` + `.mp2`; POL artifacts in `.fh2m` maps crash Debug
  builds but are skipped in Release. Some maps also fail to load in Release (`Failed to load
  ... Price of Loyalty map ... not supported`) — probe before using (a 1-day playtest, then
  count events).
- `pkill -9 -x fheroes2` kills the COLLECTORS' engines too, and the collectors die with it: they
  catch TimeoutError/RuntimeError per game but NOT BrokenPipeError (2026-11-07: both grpo1
  collectors died this way and had to be restarted). pkill only while no collector runs.
- In a plain autonomous playtest (no agent channels) the AI log has NO `game_end` and NO
  `turn_context` — those are only written with the strategic/battle-agent channel. Player colors
  of a map are in `turn_start` events ("p"), one per kingdom turn.

## Code conventions (upstream, must follow)

- C++17, 4-space indentation, formatting enforced by `.clang-format` (run `clang-format -i`).
- Every new source file starts with the GPLv2 license header (copy from any existing file).
- Includes: IWYU-friendly, one system block, one project block, alphabetical.
- Game logic lives under `src/fheroes2/<module>/`; engine primitives in `src/engine/`.
- Debug logging via `DEBUG_LOG(DBG_XXX, level, stream-expr)` (needs `WITH_DEBUG`);
  always-on logging via `VERBOSE_LOG`/`ERROR_LOG`.
- Battle state determinism: battles are fully determined by (armies, tile, PCG32 seed, commands).
  `Battle::Command` (see `battle_command.h`) is the action protocol; `Arena::ApplyAction` mutates.
  Any random decision must go through the arena's PCG32 stream so replays stay reproducible.

## Transformer architecture (stage 3.5)

- `rl/transformer_model.py`: policy/value transformer on the ready-made HuggingFace **Qwen3**
  body (RMSNorm, SwiGLU, RoPE, grouped-query attention; 4 layers, d_model=128, 4 heads /
  2 KV heads, head_dim=32, ~1.01M params). Tokenization: one token per board cell (continuous
  per-cell features projected to d_model) + [CLS] (value) + [ACTION] (policy query).
  Everything goes through `inputs_embeds` — no vocabulary tokens. RoPE replaced GPT2's
  learned `wpe`, so there is no position table to overflow.
- Actions are decoded autoregressively in two steps: prefill [cells, CLS, ACTION] gives the
  target-cell logits and the value; a one-token cell-identity decode step gives the direction
  distribution. The decode reuses the prefill KV-cache — the reason the cache exists here.
  Batched training: `forward_batch(states, decode_cells)` prefills the batch once and decodes
  directions for the attack rows via `DynamicCache.batch_select_indices`.
- Hero spells (2026-09-27): the first decoding step is over 99 cells + SKIP + 73 spell tokens
  (`NUM_POLICY_TOKENS`, `SPELL_TOKEN_BASE + spell id`); the ResNet's fixed action space grew to
  1460 (`encoding.SPELL_BASE + spell id`, after the attack block grew, see "Expert data v3"). The target of a spell is not encoded: all legal targets
  of one spell share its slot/token and split its probability evenly (MCTS picks the target).
  `NUM_SCALARS` 3 -> 9 (per side: commander present, spell points/100, cast this round, from the
  state's `heroes`). Old checkpoints do not load (shapes changed) — they were invalid anyway.
- Battle input = what the battle screen shows (user request 2026-09-30): until then the transformer
  saw only the 11 planes per cell — NOT the creature (`mon`), the count only as log2/8, health capped
  at 100 hp, and no commander at all (`NUM_SCALARS` fed only the ResNet). Now `enc.battle_tokens`:
  per cell the planes + the stack on it (head and tail: exact count log+linear, top creature's hp
  uncapped, speed, shots, moved) + the creature id (`mon_embed`), then one token per commander
  (attacker's, defender's: present, spell points, cast this round, turn). Sequence
  [99 cells, att hero, def hero, CLS, ACTION] (`BATTLE_TOKENS`, `CLS_POS`, `ACTION_POS`). New
  layers `unit_proj`/`mon_embed`/`hero_proj`; older checkpoints load with them fresh (and their CLS/
  ACTION positions moved: fine-tune, do not evaluate them as they are). The ResNet planes are unchanged.
- Battle history (user request 2026-09-30): the transformer sees the actions of the battle so far,
  one token per action in front of the board — [history (last `MAX_BATTLE_HISTORY` = 256), 99
  cells, att hero, def hero, CLS, ACTION]. An action (`battle_history_entry`, from the state it was
  taken in + the command) = acting creature (`mon_embed`), own/enemy relative to the side to move,
  kind (move/attack/skip/spell), first-step token (target cell / skip / spell, `hist_action_embed`
  over the policy's token space), strike direction, round, stack size. Rows are `BATTLE_ROW_W` wide
  with a row-kind column (`battle_rows`); batches are LEFT-padded (`batch_rows`) with an attention
  mask and position ids over real tokens only (`_attention`), so CLS/ACTION sit at the end of every
  row; tested: padding does not change a shorter history, evaluate == forward_batch. Training data:
  `train.attach_battle_history` rebuilds the history from the previous expert records of the same
  battle (gen_expert files keep a battle's records together and in order; longest battle 191
  decisions). States without "history" (MCTS, battle_agent) are evaluated with an empty history —
  open: pass main line + search path there.
- Creatures shared by battle and strategy (user request 2026-09-30): strategic tokens used to drop
  the creature id of every army stack (only count, strength, speed, shooter, flyer). Now every token
  ends with `STRAT_MON_SLOTS` (5) creature ids + 1 (`strategy_net._mon_slots`: own heroes, rivals,
  own garrisons, rival castles; 0 elsewhere), embedded by the battle's `mon_embed` through one
  projection per slot (`strat_mon_slots`, `transformer_model._strategic_embeds`); `strat_proj` reads
  the first `STRAT_FEATURE_W` columns as before, so older checkpoints still load. Same id space as the
  battle's `mon` (Monster::GetID); the collected data already had the ids, nothing to regenerate.
  ONE encoding for both: `enc.monster_token`. Checked on a real game (Battlefi 14 days, 43 hero
  battles): battle_start == first battle state 43/43; battle == strategic hero token in 29/29 battles
  whose hero had the same creature types. The other 14 differ in the ARMY, not the encoding:
  `turn_context` is a snapshot at the start of the player's turn, the hero bought/collected troops
  before the battle. So strategic queries in mid-turn see start-of-turn armies (open: send a fresh
  hero snapshot with each query).
- Sizes (`transformer_model.PRESETS`, `train.py --size`): `small` (~1.0M, the prototype),
  `50m` (hidden 512, 12 layers, 8/4 heads of 64, SwiGLU 2048: 47.4M, window 512 since 2026-09-29),
  `100m` (hidden 768, 12 layers, 12/4 heads of 64, SwiGLU 3072: 104.1M, window 512) and `0.5b`
  (Qwen3-0.6B layer shape x 32 layers: 503.7M, window 2048). A battle state is 104 tokens; the
  window is headroom. Checkpoints store the shape (`save_checkpoint`/`load_checkpoint`,
  `{"arch","config","state_dict"}`; a bare state dict = `small`). Measured on the M1 Pro 16 GB
  laptop (MPS): 0.5b — AdamW does not fit (batch 8: 12.6 GB, 47 s/step in swap; batch 32 OOM),
  with SGD-sized memory 1.7 s/step at batch 8 (~4 h/epoch of 67k positions), `evaluate` 0.28 s
  (32 sims ~9 s per decision) — user decision: train `50m` locally instead (batch 32: 0.79 s/step,
  ~28 min/epoch, 3.7 GB; `evaluate` 0.073 s). Transformer training: AdamW + 5% warmup + cosine
  to 10% (`warmup_cosine`), grad clip 1.0, checkpoint every epoch.
- transformers 5.x pitfalls (cost us an afternoon): the attention **mutates** the cache object
  it receives even with `use_cache=False`, so each decode needs its own cache copy
  (`_clone_cache` builds a fresh DynamicCache from cloned per-layer tensors); legacy tuple
  caches are rejected (`no attribute get_seq_length`). Qwen3Config silently defaults
  `head_dim` to 128 (NOT hidden_size/num_heads) — pass it explicitly or the model quietly
  grows to ~1.6M params.
- `rl/train.py --arch transformer` trains with teacher forcing (cell CE + direction CE +
  value MSE); sample builders (`build_resnet_samples`/`build_transformer_samples`) are
  module-level functions so they can be unit-tested.
  `rl/selfplay.py --arch transformer --model ...` runs network-guided self-play.
- `rl/mcts.py` consumes a unified interface: `policy_value.evaluate(state) -> (priors by
  legal move index, value)`. `rl/policy_value.py` wraps the ResNet; the transformer
  implements it natively.

## Tests (rl/tests, pytest)

- Run: `rl/.venv/bin/python -m pytest rl/tests -q` (190 tests, ~1 min since the autonomous-mode
  speed fix; was ~2.5 min — the battle-agent
  integration file shares ONE engine session, ~33 s; do NOT go back to one-session-per-test,
  it cost 21 minutes). Coverage:
  `rl/.venv/bin/python -m pytest rl/tests -q --cov=rl --cov-report=term-missing`
  (pytest-cov is installed in the venv; overall ~79%).
- Fully covered: encoding, model (ResNet), policy_value, transformer_model, plus unit tests
  for the train.py sample builders, gen_expert record conversion, selfplay.play_one /
  verify_determinism, strategy_env.run, the engine_bridge EOF/broken-pipe paths and the
  MCTS snapshot descent (SnapshotFakeEnv) — all against fake engines/processes (see the
  FakeEnv pattern in test_mcts.py).
- `test_battle_agent.py` — runner vs a scripted fake engine (`FakeProc`) and a fake replica
  (`FakeReplicaEnv` via `replica_factory`, which records the requested `map_name`);
  `make_runner` bypasses `__init__`, so every new runner attribute must be set there too.
- C++ has NO unit-test framework upstream (no gtest/ctest): the C++ side is tested through
  the integration files in `rl/tests` against the real binary. **Run them against BOTH builds**:
  Debug turns engine-rejected commands into `assert(0)` crashes, Release silently drops them —
  the illegal-legal-move bug was only visible in Debug (see "Verification recipes").
- `test_server_protocol.py` also covers: `new` slots/formations/`wseed` reset/malformed tokens,
  every legal move is accepted by the engine (wide units + archers, applied from snapshots —
  a dropped command leaves the state unchanged), illegal commands in `action`/`replay`/`restore`.
- `test_battle_agent_protocol.py::test_mcts_replica_stays_synced_in_hero_battles` — a seeded
  real game with the MCTS runner: every searchable decision keeps the replica in sync, and at
  least one hero battle is replicated (fails with 37/287 desynced decisions when the commanders
  are not sent). `test_server_protocol.py`: bad commanders -> error and the server stays usable,
  army colors (neutral 0) accepted.
- `test_replica_protocol.py`: harvests real `battle_start` setups from a seeded 14-day Battlefi
  playtest (heroes, castles, garrisons, a siege) and checks in the battle server: every setup
  rebuilds; random games preferring spells keep snapshot restore == walked state and fast path
  == full replay (siege: a tower and the bridge get destroyed, walls change); a cast sets
  `cast` and spends spell points; the built-in AI's spells are legal. Run it on Debug too.
- `test_agent_channels_protocol.py`: a dead agent gets exactly one query per channel; the game
  survives the agent process dying (SIGPIPE); one GameAgent serves both channels in a real game
  (Arena.mp2, 5 days: first battles on day 4, world seed is random per process — 4 days once
  produced no battle).
- `test_playtest_protocol.py`: equal seeds replay equal games, `p` colors match `game_end`,
  kingdom stats present. `test_strategy_bench.py`: verdicts, sign test, bootstrap, ForColor.
  `test_strategy_env.py::test_query_in_the_same_chunk_as_the_previous_event_is_answered` is the
  regression for the reader deadlock (an interactive fake engine that blocks for the reply).
- `test_strategic_layer_protocol.py`: all four query kinds arrive, echoing the built-in
  choices replays the built-in game, random agent choices are applied (build_result, hires
  above the built-in limit); `test_learned_policy_drives_every_kind_in_a_real_game` — the
  learned policy answers target/build/hire/army queries in a real game.
- `test_server_protocol.py::test_main_line_snapshot_fast_path_matches_the_full_replay` — the
  snapshot fast path of `action`/`replay` == `"full":1` replay at every step of long random
  battles. `test_battle_agent.py::test_long_battles_are_handed_to_the_builtin_ai` — the
  round limit (`max_battle_turns`).
- Rollout speed (2026-10-21): a `"rollout":1` restore matched the built-in AI's command to the legal move by
  building the FULL legal list at every unit turn (~35% of the battle server's time in duels). Now
  `matchLegalMoveFast` (battle_server.cpp) decides list membership with the enumeration's own filters
  (`isEnumeratedMove`) and tries the only two attacks that can match a resolved one (the shot `[-1,-1,0]`, then
  the resolved command). `FHEROES2_ROLLOUT_CHECK=<file>` makes every rollout decision use the full enumeration
  and compare: mismatches + a summary line (`decisions`, `mismatches`, `resolved`, per-type counts) are appended
  at exit. Checked: 429k decisions of 21k rollouts on rl/data/v4 real battles (root + mid-battle, 3 reseeds;
  moves, attacks, 14.5k spells, retreats, surrenders) + 51k duel decisions — 0 mismatches; rollout final states and
  duel labels byte-identical to the old binary. Duels (hero_equivalent) 24-33% faster.
  Test: `test_server_protocol.py::test_rollout_fast_choice_matches_the_full_enumeration`.
- Replica kingdoms (fixed 2026-10-21): the replica restored the commander hero but kept the map's kingdom lists, and
  the built-in AI's retreat/surrender decision reads them (`ai_battle.cpp` `isPossibleToReHire`: last hero of the
  kingdom? castles left?); Debug asserted the restored hero is the kingdom's hero (~4% of Debug rollouts on v4 setups
  aborted). Now `battle_start` sides with a hero carry `kh` (kingdom hero ids) + `kc` (castle tiles), the `new` op takes
  them as `akh`/`akc`, `dkh`/`dkc`, and every rebuild puts the map's lists back and gives each commander's kingdom the
  real lists (`restoreKingdomLists`/`applyCommanderKingdom`; without them the hero is only added to his kingdom).
  `kingdoms` op = the replica's lists (test: `test_replica_protocol.py::test_commander_kingdoms_follow_the_real_game`).
  Checked: Debug rollouts 0 aborts (fresh setups: 13 125, before 193; v4 setups 6 069, before 236 of 5 703); Release
  rollouts byte-identical before/after (v4 20 979, fresh 13 125) — the decision differs only for a kingdom's last hero
  without castles (1 of 1 734 hero battles in 26 games of 20-30 days). `rl/replica_check.py` (engine
  `FHEROES2_AGENT_EXPERT=1`: decision queries carry the real built-in AI's choice) compares the real AI with the
  replica's `suggest` over whole games: all 31 retreats + 3 surrenders agree. The 23 other "mismatches" of that run were
  the tool's own: when the real choice was not a legal move it answered "planner" and went on with a replica that missed
  that action (now the battle stops being compared, `real_not_legal`). With that fixed: 33 145 decisions, 0 mismatches.
- Lich tail shots (2026-10-22): the 38 real choices that were not legal moves (of 33.5k, 26 games) were all Lich /
  Power Lich shots at the TAIL cell of a wide unit. An area shot hits every unit around the target cell, own ones too
  (`battle_action.cpp`), so it differs from the plain shot `[0,-1,-1,def,uid]` (the engine aims that at the head).
  `EnumerateLegalMoves` now adds `[0,tail,-1,def,uid]` next to the plain shot for AREA_SHOT shooters and wide targets
  (`isTailAreaShot`; the rollouts' `isEnumeratedMove` too). Encoding unchanged: the ResNet's ranged sub-slot of the
  tail cell, the transformer's tail-cell token. Checked: replica_check 33 501 decisions, 0 mismatches, 1 real choice
  left outside the list (below); FHEROES2_ROLLOUT_CHECK 429 638 decisions on v4 setups, 0 mismatches; Release
  rollouts from the root byte-identical to the old binary (only random walks over the longer lists of lich battles
  change); Debug rollouts 0 aborts; test `test_area_shots_at_the_tail_of_wide_units_are_legal_moves` + a lich setup in
  `WIDE_AND_ARCHER_SETUPS`. Data generated before has no tail shots (~0.1% of the decisions).
- Open (not fixed): the built-in AI may cast a targetless spell WITH a cell (seen once: Death Ripple `[23, 38]`), the
  enumeration lists only `[-1, spell]`. Not equivalent: `GetTargetsForSpell` puts the unit on that cell first in the
  target list, and the order of targets is the order of the random rolls.
- `test_strategy_model.py`: options/feature widths per kind, every kind learned and enabled on a
  clear signal, noise labels keep a kind disabled (`--rule ci`), MLP fit, `LearnedPolicy` answers
  every kind and reads the first model format, a rollout branch answers only its expected query,
  built-in option per kind, legacy target-record conversion.
- `test_game_agent.py` reuses those fakes (`make_agent` swaps `__class__` to `GameAgent`):
  interleaved hero decision -> battle -> hero decision ordering, outcome on both record kinds.
  `test_strategy_policies.py` covers the policies (pure functions).
- Integration (test_battle_agent_protocol.py + test_server_protocol.py, needs the built `./fheroes2`, skips otherwise):
  snapshot restore == walked states at every prefix, restore+suffix == full replay,
  snapshot lifetime (survive rebuilds, freed by snap_free, invalidated by `new`), and the
  `suggest` op (expert action present in the legal list, state not applied).
- NOT unit-tested (accepted): CLI mains (incl. gate.py), the 60 s watchdog TimeoutError path
  (too slow), real-engine behavior beyond the integration file. Fake engine scripts must
  close stdout (shell `exit 0`), never block holding it open, or `_read` spins until the
  watchdog.

## Licensing constraints

- This repo is **GPLv2**. Do NOT copy code from GPL-3-only projects (Stockfish, lc0) —
  implement from ideas/descriptions only. Python prototype code is separate and private to this fork.
- Map packs from third parties are data, never committed.

## Verification recipes

```sh
# Full build with zero warnings is the gate (msgfmt "Charset ... not portable" lines from the
# upstream .po files are not compiler warnings):
cmake --build build-release -j8 2>&1 | grep -E "warning:|error:" | grep -v Charset
cmake --build build -j8 2>&1 | grep -E "warning:|error:" | grep -v Charset

# Integration tests against the Debug binary (asserts on), then put Release back — the post-build
# step copies whichever build ran last to ./fheroes2:
cp build/fheroes2 ./fheroes2 && rl/.venv/bin/python -m pytest rl/tests -q
cp build-release/fheroes2 ./fheroes2

# Smoke-test a battle-heavy self-play game:
FHEROES2_AI_LOG=/tmp/fh2_ai.jsonl FHEROES2_AUTO_PLAYTEST=1 \
FHEROES2_AUTO_PLAYTEST_DAYS=7 FHEROES2_AUTO_PLAYTEST_MAP="Arena.mp2" ./fheroes2
python3 - <<'EOF'
import json
lines = [json.loads(l) for l in open('/tmp/fh2_ai.jsonl')]
from collections import Counter
print(Counter(e['ev'] for e in lines))
EOF
```

Expected event types: `session_start`, `turn_start`, `hero_target`, `visit`, `battle_start`,
`battle_action`, `battle_end`.

## AI research (stage 3)

- Battle server `auto` op: plays the current battle with the built-in BattlePlanner and
  streams (state with legal moves, expert action) records; 200-round cap guards against
  pathological matchups. Dataset generator: `rl/gen_expert.py` (gzip JSONL).
- Expert-iteration result v1 (INVALID — see the encoding note in "Gate runner"): "~97%
  imitation accuracy" was an artifact. Checkpoints stay out of git (`rl/models/`).

## Expert data v3 and retraining (plan item 0, 2026-09-27)

- Real battles: `rl/harvest_battles.py` plays seeded games with the built-in AI (battle-agent
  channel answering `planner`) and stores every `battle_start` (+ `map`, `game_seed`):
  `rl/data/battles_<map>.jsonl` (training: Battlefi/Thechaos/2kings seeds 1-8 30 days, Arena
  1-8 20 days = 2285 battles, all with heroes, ~50 on castle/town tiles) and
  `battles_gate_<map>.jsonl` (held-out games, seeds 101-102: 545 battles). Rebuilt in the battle
  server by `engine_bridge.new_battle_from_setup` (shared with battle_agent.py).
- `auto`/`suggest` fixes (battle_server.cpp): (1) the built-in AI's action is reported as the
  EQUAL enumerated legal move (`builtinChoice`: attacks are compared after
  `Arena::resolveAttackCommand` fills in the target cell/direction the AI leaves at -1);
  (2) `auto` applies one command per decision (the AI planned "spell + attack" in one go and
  only the spell was recorded). Result: 1690/1690 expert actions are literally in the legal list
  (was 993/1003 plus mislabels: an in-place melee with dir -1 was encoded as a shot).
- Legal-move gap found by (1): a wide unit may strike from its TAIL cell (the AI does, the
  engine accepts it); `EnumerateLegalMoves` only tried neighbors of the head. Fixed (dedup by
  command). Encoding consequence: (target cell, dir) no longer identifies an attack (head strike
  from one position == tail strike from another), so the attack block is 99 x 13 sub-slots
  (6 head dirs, 6 tail dirs, ranged; `encoding.attack_parts`, shared with the transformer's
  13-way direction head): ACTION_SPACE 1460. `test_real_legal_moves_map_to_distinct_action_indexes`
  caught it.
- `rl/gen_expert.py --battles N --setups FILES`: random-army battles + harvested real battles;
  records keep `heroes`/`siege`, a `battle` key, exact expert move. v3 dataset
  (`rl/data/expert.jsonl.gz`): 1000 random + 2285 real battles -> 75 490 records in 20 s
  (108 skipped: retreats).
- `rl/train.py`: several `--data` files, `--val` (held-out share of BATTLES, hash of the
  `battle` key) with imitation accuracy (`exact` = argmax legal move == expert move, `slot` =
  same action slot) and value MSE, `--val-max`, `--threads 2`, line-buffered progress.
- `rl/gate.py --setups FILES`: paired gate on real battles — every (setup, side) is played by
  our MCTS vs built-in AND built-in vs built-in; verdict by (outcome, share of own creatures
  alive). Raw win rates on random armies are not paired (the armies differ per battle).
- Results v3 (Release, sims 32):
  - ResNet (`az_battle_expert_v3.pt`, 15 epochs, 67k train positions): held-out imitation
    exact 0.545 / slot 0.547, value MSE 0.207 — overfits (train policy CE 0.17, value 0.016).
  - Gate, random armies (100 battles, same armies): MCTS+ResNet 44% vs pure MCTS 25%.
  - Paired gate, held-out real battles (60 setups x 2 sides): pure MCTS better 3 / equal 73 /
    worse 44 (wins 40% vs built-in 48%); MCTS+ResNet 10 / 83 / 27 (48% vs 48%): matches the
    built-in AI's outcomes, loses more creatures. Not stronger yet.
  - Transformer `50m` (`az_battle_tr50m_expert_v3.pt`, 4 epochs, batch 32, lr 3e-4, ~35 min per
    epoch): held-out imitation exact 0.461 (ResNet 0.545), value MSE 0.208 (ResNet 0.207);
    cell CE 3.00 -> 1.92 -> 1.45 -> 1.04, value 0.27 -> 0.07, but the DIRECTION loss
    stalled (1.78 -> 1.65) near the marginal entropy of the direction labels (1.93) although for
    47% of the expert attacks exactly one direction is legal for the chosen target. Cause: this
    run trained the transformer WITHOUT legality masks (softmax over all 173 first-step tokens and
    all 13 directions), unlike the ResNet (masked policy) and unlike evaluate() (renormalizes over
    legal moves). Fixed afterwards: `build_transformer_samples` stores the legal first-step tokens
    (`cells`) and the legal directions of the target cell (`dirs`), the losses use masked logits
    (`legal_mask`). Retrain the 50m model with the masked loss before comparing it to the ResNet.
- Games vs the built-in AI (`rl/play_vs_builtin.py`, paired by seed: control game all built-in,
  treatment = one color played by our agent; battle units of the other colors move by the
  built-in AI taken from the replica's `suggest`, so the replica stays synced —
  `BattleAgentRunner(battle_color=...)`, `battle_agent.py/game_agent.py --color`). MCTS(32)+ResNet
  battles, built-in strategy: 2kings 30d seeds 1-4: 3 better / 1 equal / 4 worse, d_str -334
  [-1214, +437]; Arena 20d seeds 1-2: 3/0/5, d_str **-407 [-842, -43]**; + learned strategy on
  2kings: 3/1/4, d_str -226. 0 replica desyncs. Not stronger than the built-in AI; loses army.
- **transformers 5.x bug in forward_batch (found 2026-09-28):** `DynamicCache.batch_select_indices`
  filters IN PLACE and returns None; the code assigned its result, so the batched direction decode
  ran with NO cache (no board) in every transformer training so far, while inference decoded with
  it. Fixed + `test_forward_batch_direction_decode_matches_the_full_forward`. Every transformer
  checkpoint (incl. `az_battle_tr50m_expert_v3.pt`) must be retrained. `evaluate()` now uses
  masked softmaxes too (legal tokens, legal directions of the cell) — exactly what the masked
  losses and DPO train (`test_transformer_move_log_probs_match_the_mcts_priors`).
- DPO for the battle policy (`rl/train_dpo.py`, own loss — TRL's DPOTrainer is for token LMs):
  frozen reference copy, -log sigmoid(beta x [(log pi - log ref)(chosen) - (...)(rejected)]),
  log pi over legal moves exactly as MCTS priors (ResNet slots / transformer token x direction),
  optional RPO NLL term. Pairs: `rl/battle_prefs.py` walks real battles with the built-in AI and
  at sampled decisions compares the built-in move, the policy's top-2 and a random move by
  ROLLOUT to the end with the built-in AI on both sides — new battle-server `restore` flag
  `"rollout":1` (~3 ms per rollout, deterministic); score = outcome + own strength left - enemy
  strength left (per-unit `"str"` = monster strength x count, new state field). 2285 training
  battles -> 7597 pairs in 4 min (`rl/data/battle_prefs.jsonl`; expert chosen in 3477, rejected
  in 2017). Not trained yet (waits for the fixed transformer).
- Unified strategic output (user decision: no LLM; the same transformer answers the strategic
  queries with a masked softmax over the options): `rl/strategy_net.py` (query -> context token +
  one token per option from strategy_model's features, width `STRAT_TOKEN_W` = 61; SFT data from
  base games with the built-in answer; DPO pairs from strategy_rollout labels; `NetStrategyPolicy`),
  `transformer_model.strategic_logits` (causal body: [context, options, options], scores from the
  second copy so every option sees all options), `strat_proj`/`strat_head` (older checkpoints load
  with them fresh), `rl/train_strategy_net.py sft|dpo` with a battle-imitation anchor batch per
  step. Not trained yet. Existing labels give 329 pairs (Battlefi).
- Strategic DPO from our own games (2026-09-28, `rl/strategy_games.py`): one color is played by
  the unified net (`--strategy net --strategy-model <ckpt>`), for sampled queries the seeded game
  is replayed with the net's answers and branched (net answer / built-in answer / random option),
  the net continues after the branch. Label (`--label duel`, user design): after a WEEK, the
  score of our player's real hero-vs-hero battle in that week (branch AI log), else a DUEL in the
  battle server of our strongest hero vs the rivals' strongest (game_end now carries `top`:
  hid + save-game serialization + str), attacking and defending, built-in AI on both sides;
  score = outcome + own strength left - enemy strength left. 40 games (2kings 30d) -> 112 pairs
  in ~48 min (2 engines: the game + one duel server).
  - Build queries got a "let the built-in AI decide" option (`strategy_net.BUILTIN`, answered
    `skip`): the built-in building choice depends on inputs the query lacks, imitation of
    explicit buildings topped out at 0.81 even with the race build-order features
    (`build_priority_features`); with BUILTIN the SFT net reproduces the built-in AI on 100% of
    held-out queries and in games (20/20 equal pairs).
  - DPO barely moves the argmax: (1) the SFT net is certain (log p ~ -17 on non-built-in
    options) and DPO's loss vanishes at ~5/beta nats — `--label-smoothing 0.1` cut the gap to
    3.4 nats; (2) `--sft-data/--sft-weight` anchor 1.0 froze every choice (0.1 used); (3) the
    query tokens lack what decides a duel a week later (hero armies, rivals, game history):
    similar queries carry opposite labels, only 6/112 training pairs flipped. Paired games
    (2kings 30d seeds 101-110): SFT 0/20/0; DPO 6 better / 3 equal / 11 worse, d_heroes -0.55,
    d_str -195 [-702, +296]. The duel label favors "one strong army" (32/48 hire pairs prefer
    hiring nobody). Next: richer strategic context (hero armies, rival strength, history),
    a balanced label, more pairs.
- Strategic history (2026-09-28, user request "predict from the previous steps"): the strategic
  input is [previous days of the player (turn_context: day, resources, castles, heroes, army
  strength), previous decisions (kind + the chosen option's features), own heroes (army
  strength, move points, the query's hero), context, options, options] — token types one-hot
  (`STRAT_TOKEN_TYPES`, width 73), capped at 60 days + 400 decisions (window 2048).
  `attach_history` rebuilds it for SFT records (grouped by map/seed/player, ordered by n);
  `NetStrategyPolicy` keeps it during a game (`reset`, `decide`, `record`); `PolicyBranch` records
  the forced answer so a branch's history is exact; DPO pairs store the history they were made in.
  SFT with history: 100% held-out imitation (~6 min/epoch). With history DPO finally fits the
  pairs: loss 0.69 -> 0.29, the best option became the argmax in 90/111 pairs (6/112 without).
  Paired games (2kings 30d, seeds 101-110): 10 better / 1 equal / 9 worse, d_str -498
  [-1241, +178]; final duel (`play_vs_builtin.py --duel`: strongest-hero duel at game end,
  treatment - control) -0.66 [-1.53, +0.13], duel better in 10 pairs, worse in 7. Not yet a win.
- The duel label stays without hero/castle penalties (user: the effective strategy is ONE big army
  passed between heroes, so the objective is the same). Two horizons (user request): the label is
  the mean over `--horizons 7,14`; one replay per branch to the last horizon, the earlier state
  comes from the engine's `day_report` event (`FHEROES2_REPORT_DAYS=d1,d2`: before the first AI
  turn of those days every player's stats + strongest hero, as in game_end;
  `AIDecision::writeKingdomStats` now serves both).
- Round 2 (on-policy from the round-1 DPO model, horizons 7+14, 40 games -> 181 pairs, ~95 s per
  game; a game that ends before a report day falls back to game_end — a crash at seed 28 found it):
  DPO from the round-1 model: train loss 0.76 -> 0.16 but held-out preference accuracy 0.58 ->
  0.55 (chance): the labels do not generalize at this data size. Paired games (seeds 101-110):
  6 better / 5 equal / 9 worse, d_str -452 [-1228, +283], final duel -0.74 [-1.65, +0.10]
  (7 better / 8 worse). No gain over round 1. Candidates: far more pairs per round (overnight),
  several duel seeds per label to cut battle luck, fewer epochs / stronger anchor against
  overfitting, rival information in the input (the label is about the rival's strongest hero,
  the input only sees our side).
- Rival information = what a human player sees (user request 2026-09-28; from the adventure-map
  quick info, `dialog_quickinfo.cpp`): turn_context `rivals` lists enemy heroes on tiles OUTSIDE
  the fog of our color — color, tile, army as monster types with the size word's lower bound (1,
  5, 10, 20, 50, 100, 250, 500, 1000 = few ... legion), `est` = strength estimated from that; with
  full information (Kingdom IDENTIFYHERO / Crystal Ball) exact counts, level, attack/defense/
  power/knowledge, spell and move points, morale, luck. Never the spell book. `w` = map width.
  Fog is maintained for AI kingdoms too (2kings seed 3: rivals visible in 31/46 turn contexts).
  Network: `rival` token type (width 74): estimate, full flag, stacks, Chebyshev distances to the
  query's hero / nearest own hero / castle, skills only when fully known.
- Duels are fought with 3 battle seeds per orientation (user request): the duel score is the mean
  of 6 battles (`strategy_games.DUEL_SEEDS`).
- Result with rivals + 3-seed duels (SFT 100%, 40 games -> 183 pairs, DPO 10 epochs): held-out
  preference accuracy stayed 0.52-0.62 (0.62 before), paired games 3 better / 1 equal / 16 worse,
  d_str -700 [-1228, -151], final duel -0.59 [-1.62, +0.44] (7 better / 12 worse): DPO fits noise.
  Suspected cause: a different answer reshuffles the whole game's randomness, so a week later the
  branch-minus-baseline difference is mostly chance.
- War label (user design, 2026-09-28; `strategy_games.py --label war`, the default): one horizon of
  THREE weeks (21 days) after the query; +2 / -2 if our player won / lost the game by then; else
  the result of our hero battles against the STRONGEST active rival (by total army strength) in
  that window; else duels of our strongest hero against the strongest hero of EVERY active rival
  (3 seeds x attacking/defending each), the mean. Base games are 45 days (queries up to day 24).
  `play_vs_builtin.py --duel` scores the end of the game with the same rule (`war_score`).
- Continuous on-policy DPO (`rl/strategy_loop.py`, user request): collect 100 pairs with the
  current model -> DPO from it (it is the reference; SFT anchor 0.1, 4 epochs) -> paired games vs
  the built-in AI on seeds 101-110 -> `progress.jsonl` -> next round from the new model; `--resume`
  continues. Strictly one step at a time.
  First run (from the rivals SFT model, 100 NEW pairs per round, DPO only on them): round 1 1/19/0,
  d_str +13, duel +0.06; round 2 7/4/9, d_str -274; round 3 4/2/14, d_str -391; held-out
  preference accuracy 0.40 -> 0.24 -> 0.15 (below chance: each round fits its own 100 noisy pairs
  and drifts). Stopped in round 4. Now `--accumulate` (DPO on ALL pairs so far + `--extra-pairs`);
  restarted from round-1 model with the 406 old pairs (`rl/data/strategy_loop_acc`).
- Accumulating loop results (from the round-1 model + 406 old pairs): round 1 2/16/2, duel +0.11,
  held-out preference accuracy 0.55; round 2 7/2/11, d_str -29, 0.62; round 3 6/1/13, d_str -474,
  0.54. Slower drift, same direction; stopped. Suspected cause: the input lacked what decides a war.
- Extended strategic context (user request 2026-09-29, "what a human sees" + all previous steps):
  `turn_context` (AIDecision::sendTurnContext; wire format in rl/README.md) now carries the day of
  the week/week, own heroes in full (stacks with creature traits, level, primary/secondary skills,
  artifacts, spell points, morale, luck), own castles (buildings mask, garrison, creatures per
  dwelling level), rival heroes with stacks, and castles of other owners outside the fog with the
  quick-info rules (Thieves' Guild count / Crystal Ball decide what is seen of the defenders).
  Network (`strategy_net.py`): token types + `castle`, `rcastle` (STRAT_TOKEN_W 76; older
  checkpoints load with a fresh strategic projection), every token carries its day (DAY_SLOT);
  the prefix is the player's game in time order — per previous day [day, heroes, castles, rivals,
  rival castles, that day's answers] — then today's snapshot, context, options x2, trimmed from the
  oldest day to the model window. Window 512 (user decision; `50m` preset, `train_strategy_net
  --window`): a 45-day 2kings game needs <= 489 tokens (median 173).
  SFT (`rl/data/strategy_sft_2kings_v2.jsonl`, 60 seeds x 45 days, 12 934 queries):
  `rl/models/unified_sft_ctx.pt`, 100% held-out imitation after epoch 1; paired games 0/20/0.
- Training memory (the laptop swapped: 16.7 GB, 93 s/step for batch 32 x 490 tokens on the 50m
  model): `train_strategy_net.py` uses gradient checkpointing on the body (3.6 GB, 5.3 s for that
  batch; switched off around the battle anchor, whose decode needs the KV cache) and batches of
  similar history length (`length_batches`): ~11 min per SFT epoch, 5.6 GB process footprint.
- **Battle distillation (`--battle-distill <resnet ckpt>`, 2026-10-23):** the joint model's battle
  policy was the weak part (imitation 0.44-0.49, gate 46-49% vs the grpo3 ResNet reference 50%+),
  so the battle anchor arm can imitate the frozen ResNet's MOVE DISTRIBUTION instead of the expert
  argmax: soft targets over each state's legal moves (zeroed on undecomposable moves,
  renormalized), computed once at load (89k records ~ 3 min on the server). The loss is a
  shared-prefill forward per state with one direction decode per (state, attack cell) — the
  `train_dpo.transformer_group_logps` layout — soft CE + the usual battle value MSE. Reports add
  `distill agree <argmax match share> kl <KL(teacher||model)>` on held-out battles. joint19
  started at agree 0.284 / kl 3.01 (joint20 resumed from it with the arm on).
  Why the EXPERT imitation fell (0.46 -> 0.29 in ~1300 joint20 steps; diagnosis 2026-10-24 on the run's own 500
  held-out positions): the distillation REPLACES the expert anchor, and the grpo3 teacher matches the expert in only
  31.8% of the positions while being confident (mean max prob 0.91, entropy 0.23 nats) — GRPO moved it off the
  built-in moves where they lose creatures. The student followed it (teacher agreement 0.29 -> 0.41; "expert only"
  positions 132 -> 46, "teacher only" 46 -> 105). Not a bug; expert imitation is no quality measure for a distilled
  battle policy, and an expert anchor next to it would pull towards the weaker player. joint20 stopped at that point
  (training RSS 47-61 GB, ~68 s/step, ~9 days per epoch).
- **Only real games decide (user decision 2026-10-24).** Imitation, gates and preference accuracy rose in every run
  while the games did not move; the only gains in games came from plan rules. Every change (model, checkpoint, rule) is
  accepted by paired games on enough fresh seeds (300+ pairs): `rl/game_compare.py --a DIRS --b DIRS` pairs two arms of
  `play_vs_builtin` results by (map, seed, color) — they share the control game — and prints each arm vs the built-in
  AI and B - A per metric with seed-cluster bootstrap CIs. `play_vs_builtin --threads 1 --bf16` for many processes side
  by side. First check: `rl/data/eval1` (Battlefi 30d, fresh seeds 9001-9060, 360 pairs; reference = plan + built-in
  answers + grpo3 battles, net_strategy = joint20 answers, joint = joint20 for everything).
  Result (360 pairs, 95% seed-cluster CIs): reference vs built-in hero **+0.22 [+0.14, +0.31]**, duel **+0.085 [+0.02,
  +0.15]**, army -539*, castles -0.70*; joint20 answers - reference: hero -0.02 [-0.09, +0.04], duel +0.01 [-0.05, +0.06]
  (the net only repeats the plan's built-in answers); joint20 for everything - reference: hero **-0.52 [-0.65, -0.41]**,
  duel **-0.25 [-0.32, -0.18]**, army -1566*, castles -0.37*, outcome -0.02* — the joint model's BATTLE policy (even after
  distillation, teacher agreement 0.41) is far weaker than its grpo3 teacher in real games.
- **Priority (user decision 2026-10-25): train and check the JOINT network first.** Plans, the ResNet, offline analyses
  are only sources of ideas for improving it; its real-game check is joint-for-everything vs the reference above.
- **Whole-game GRPO with a critic (actor-critic, 2026-10-24):** every answer of a game used to share the game's
  advantage, so the luck and earlier answers that had already decided the game were credited to the late answers too.
  `strategy_game_grpo.py values --model CRITIC` stores a frozen critic's value of our player's state at the start of
  every day of every game (hero units: output x --scale); `day_advantages`/`group_records(values, lam)`: an answer on day
  d gets A = [(R - R_mean) - (V_d - V_mean_d)] / (std + eps) (lambda 1: what the game gained after d over what d
  promised; lambda < 1 = GAE over the days, trusting the critic later on). Training: `train_strategy_net
  --game-grpo-values FILES --game-grpo-lambda L`. Offline check before training: `game_grpo_signal.py --values FILES
  --lam 1 0.5` — per query kind the deviating-minus-built-in advantage with the whole-game and the critic advantages on
  the same answers (narrower intervals = less noise per answer).
  First check (critic joint20, 976 v2 groups, `rl/data/game_grpo_v2_values_joint20.jsonl`, 4 h on 8 cores): lambda 1
  gives the SAME interval widths as the whole game (target 0.023 vs 0.024, build 0.039 vs 0.039, army 0.017 vs 0.017) —
  the games of a group barely differ by the answer's day, the luck after it dominates; lambda 0.5 is 2-5x narrower
  (target 0.007, build 0.010, hire 0.040, army 0.007) at the price of trusting the critic. Where the unbiased estimates
  are significant they agree in sign: army budget below 100% hurts (whole game -0.014*, lambda 1 -0.009*, lambda 0.5
  -0.033*; the game-level regression -0.020* per deviation). Explicit building: game-level regression +0.028*, but per
  answer ~0 / slightly negative under every advantage — the critic does not see that gain.
  The critic in bf16 (3 groups re-run in fp32): value error 0.003 (|value| ~2.4), but its day-to-day change errs by
  0.0047 on changes of 0.035 (~15%) — fine for lambda 1, noticeable for lambda < 1; compute critic values in fp32.
- **Hero label cap (found 2026-10-25):** 24% of the v2 whole-game GRPO rewards sat EXACTLY at the cap -2.95 (our strongest
  hero needed more than 8x its army to match the reference), so those games tied, and the value predicted the edge
  (mean |value| 2.4 of 3, day-to-day changes 0.035 vs a reward spread of 0.65) — the saturation was the label's, not
  tanh's or bf16's. `strategy_games.HERO_LOG2_RANGE` 3 -> 6 (army factors 1/64 .. 64; the battle server scales stacks
  by 1..10000%), `HERO_STEPS` 6 -> 7 (same ~0.1 resolution); won / lost games now +-6. New value records and GRPO groups
  carry `"hero_range"` (old ones none = 3); `train_strategy_net` refuses to mix ranges (`check_hero_ranges`); train the
  value with `--value-scale 6`; `strategy_game_grpo values --scale` is now required (3 for old critics, 6 for new ones).
  Every hero-label dataset made before has the old range: phase 2 needs new value data and new GRPO groups.
- **Training memory of the 200m joint model (joint21, 2026-10-25):** died four times without a traceback (OOM kill).
  (1) battle distillation: every attack cell's direction decode copies the prefix KV cache (~17 MB each), a 64-state
  batch held thousands until the backward — `--battle-micro 16`; (2) the held-out distill metrics in one 500-state pass
  — now in chunks of 16; (3) the strategic + value terms (64 histories of up to 512 tokens each, with gradients, no
  checkpointing) on the same step: the batch order is seeded, so the run died at the same step ~150 every time —
  `--micro 16`. All three use `micro_step` (micro-batches with their own backward pass; the gradient equals the full
  batch's, tested). The reports alone peak below 10 GB (peaks per part are printed in every report: `peak GB ...`).
  A step of 64 battle positions (~130 tokens with the battle history) + every 4th step 64 strategic + 64 value states
  takes ~40 s on 8 cores — the 200m forward/backward itself, not the direction decodes.
- DPO loop on the extended context (`rl/data/strategy_loop_ctx`, fresh pairs only, accumulating):
  round 1 0/20/0 (no argmax moved), 2 7/0/13 d_str -508, 3 9/2/9 d_str -487, 4 9/1/10 d_str -269
  duel -0.72; held-out preference accuracy 0.55 -> 0.48 -> 0.61 -> 0.655. Stopped after round 4.
- **Label noise measured (`rl/label_noise.py`, 2026-09-29):** engine `FHEROES2_RESEED=day:salt`
  re-seeds the game RNG and shifts the world seed (battle luck) before the first AI turn of `day`
  (the game before is byte-identical; tested). 10 games (seeds 301-310) x 3 queries x (built-in
  answer, random answer) x (plain + 4 salts), war label at 21 days: 1/3 of the answers change
  nothing; otherwise the luck spread of ONE answer (sd 0.82) equals the mean difference between
  answers (0.80), only 6/20 queries differ clearly after 4 replays, and the plain one-replay label
  has the sign of the salt-averaged difference in 8/16 — a coin flip. Paired luck does not cancel
  (corr of the two answers over salts -0.2: another answer reshuffles the RNG stream). Army
  strength as the target is no better (12/19). Battles themselves are seeded by map seed + armies
  (`computeBattleSeed`), not by the game RNG. Conclusion: the one-replay DPO labels were noise;
  next: a strategic value network (user decision) instead of single rollouts.
- Unified 100m on the server (2026-09-30/10-01, CPU, 8 threads): 1 epoch without battle history —
  value MSE 2.26 (mean 3.34), corr 0.57, battle imitation 0.076 (battle loss flat at 4.9: one battle
  batch per strategic step = 11k of 67k positions per epoch); 3 epochs WITH battle history
  (`unified_100m_hist.pt`) — battle imitation 0.18 / 0.24 / 0.28, value val MSE 2.43 / 2.56 / 2.79
  while its train loss fell 3.06 -> 1.22 (overfits ~500 games). Strategy 100% incl. the 79
  non-majority queries from epoch 1 (majority baseline 0.960: build/target always option 0, army 2,
  hire 2 in 83%). DPO loop from the 1-epoch model (war label, accumulating): rounds 7/0/13,
  5/4/11, 9/1/10, every CI across 0 — no gain.
- Final duel label (user design 2026-10-01; `strategy_games.final_label`, `--label final`, the
  default of strategy_games/strategy_loop; also play_vs_builtin --duel and the value data): at the END
  of the game (DPO branches are played to the last day) +1 won / -1 lost, else our strongest hero
  vs the strongest active rival's strongest hero, attacking and defending x 3 seeds: all won +1, all
  lost -1; a mixed result is no clear victory — forces are added to the side that won less (battle
  server `new` op `ascl`/`dscl`: every stack of a side at that % of its count, rounded, >= 1; applied
  at every rebuild without accumulating) and the duel is fought again, a 4-step bisection of
  log2(our army / theirs) for the even point; label = -that, in [-1, 1]. The value head predicts
  the same label (`STRAT_VALUE_SCALE` 2 -> 1; value data must be regenerated with it).
- Final-label noise (`label_noise.py --label final`, seeds 301-330, 90 queries x 2 answers x 5
  replays): 41/90 answers never change the label; of the 27 non-zero plain labels the mean of 4
  other-luck replays has the same sign in 12, the opposite in 6, 0 in 9 (war label: 8/16); a single
  other-luck replay repeats the plain sign in only 28%; corr of the two answers over luck 0.55 (war
  -0.2). DPO loop on single-replay final labels (`rl/data/strategy_loop_final`): rounds 3-7 worse
  than the built-in AI (d_str CIs below 0); from round 8 every round collects with / starts DPO from
  model_r6 (`--base-model`) and from round 10 the paired games are against r6
  (`--eval-opponent`; `play_vs_builtin --opponent-model`, `strategy_policies.PerColor`): r8-r11 vs
  r6 10/10, 11/9, 11/9, 11/8 with every duel CI across 0 — no gain.
- Luck-averaged labels (user design 2026-10-03): `--salts K` (strategy_games, strategy_loop) — every
  answer is replayed K times (salt 0 plain, salt k re-seeded from the day after the query), the
  label is the mean of the per-luck differences branch - baseline (`query_scores`; pairs keep
  `salt_scores`). The final duel uses `DUEL_SEEDS` = 5 battle seeds per side (was 3).
  First loop (`rl/data/strategy_loop_avg`, 5 lucks, base r6, vs r6): 7/3/10, 11/0/9, duel CIs across
  0; only 35% of the single lucks agree with their pair's sign, 15/134 pairs have a mean gap > 2 SE.
- Plan of 2026-10-03 (user): (1) DPO only on reliable pairs — `train_strategy_net dpo --min-z`,
  `strategy_loop --min-z` (`reliable_pairs`: mean per-luck gap > z standard errors); (2) 10 lucks per
  answer; (3) a twice larger model, `200m` preset (hidden 1024, 14 layers, 16/4 heads of 64, SwiGLU
  4096: 218.9M), trained from scratch on ALL games: the value data, new seeds, and the DPO games —
  `PolicyBranch` records every player's days + answers (the other players' = the built-in answer),
  `strategy_games.value_trajectories` labels them with `final_label`, the loop appends its base
  games to `value_rN.jsonl`, and `strategy_value.py replay --model M --seeds S` re-plays past DPO
  base games (deterministic: same seed + model = the same game, checked); (4) DPO evaluated against
  the built-in AI again. `train_strategy_net` keeps the best held-out value MSE as `<out>_best.pt`.
- DPO collection profile (2026-10-05, `rl/profile_loop.py`: one label_game with the loop's settings,
  200m model, 2 torch threads): 97% of the wall time is the strategic forward pass (877 ms per query,
  94 queries per 45-day game), the engine 3%, the final-label duels ~0. A round (8 queries x ~25
  replays x 10 lucks per game) took ~14 h. Fix: `NetStrategyPolicy` inference caches — whole answers
  by their exact input (every replay repeats the base game up to the branch point; salt 0's baseline
  IS the base game) and the prefix key/values (`StrategicPrefixCache`, `strategic_logits_cached`):
  the prefix is always computed in fixed 16-token chunks keyed by the hash of all tokens up to the
  chunk's end, so the logits never depend on the cache state (cold == warm, bit-identical; tested).
  Same game: 272 s -> 107 s, output digest identical to the uncached run. What is left is ~0.27 s
  per body call: on CPU a 200m forward of a few tokens is bound by reading the weights.
- Hero label (user design 2026-10-06: "more strength for the final duel", the hero counted with
  skills and magic, the army counted too): `strategy_games --label hero`, `strategy_loop --label
  hero --hero-rule hero|army|mean|agree`, `label_noise --label hero`. Per luck, at the end of the
  game, two parts in log2 units (positive = the branch is stronger), both stored in the pairs
  (`salt_parts`): hero = how much less army our strongest hero needs to win half of the duels against
  a FIXED reference (`hero_equivalent`: bisection of our army scale in [1/8, 8], 6 steps, 5 seeds x
  both sides) — the reference is the strongest rival hero of the BASELINE of the same luck, so the
  rival's luck in the branch does not enter (the two versions of our hero cannot fight each other:
  same hero id = the same world object in the battle server); won game = -3, lost / no hero = +3,
  a rival without heroes = -3 (`equivalent_of`). army = log2 of the strongest heroes'
  `Army::GetStrength` (troops with the hero's attack/defense, morale, luck — not magic). First real
  game: the parts can disagree (no hire: +0.87 army, but the baseline with the hire won the game).
- Hero-label loop round 1 (`rl/data/strategy_loop_hero`, `--hero-rule mean`, 10 lucks, min-z 2):
  12/67 reliable pairs (army part alone 15, hero part alone 8 — the duel-equivalent is the noisier
  part), paired games 8/2/10, d_str -90 [-603, +428], duel +0.09 [-0.31, +0.51]. Then (user choice
  2026-10-06) `--reliable-rule army_hero` (train_strategy_net, strategy_loop): the army part decides
  (mean gap > min-z SE), the hero part must not be against it (mean gap >= 0); every ordered pair of
  the query's scored options is tried, the clearest army gap wins and orients the pair. With the hero
  label strategy_games keeps every query with two scored options (no --margin; the rule filters).
- Hero-label loop rounds 2-4 (army_hero rule): 17 / 12 / 19 reliable pairs per round, paired games
  8/3/9 d_str -369, 9/1/10 d_str -189, 5/1/14 d_str **-1034 [-1711, -344]** duel -0.55 [-1.11, +0.03];
  DPO loss 0.55 -> 0.39, held-out preference accuracy 0.33-0.57: more pairs made the net WORSE, as
  in every earlier loop. Stopped 2026-10-07 (user decision) for the oracle headroom test:
  `rl/oracle_headroom.py` — built-in games, per sampled query the built-in answer + 3 random options
  x 20 lucks; the oracle picks by lucks 1-10, its gain is measured on the fresh lucks 11-20 (the
  selection bias of "best of noisy estimates" stays out); rules mean / army / army_hero.
- Oracle headroom result (120 queries, 40 built-in games, 4 options x 20 lucks): lax rules deviate in
  ~half the queries with an apparent gain of +0.56..0.65 log2 on the selection lucks and ~0 on fresh
  lucks (mean +0.03 [-0.05, +0.12], army 0.00 [-0.09, +0.09]) — pure selection on noise, what the DPO
  loops learned. The strict army_hero rule deviates in 10/120 (8%): fresh army up in 8/10 (~x1.4 per
  deviation), +0.04 [+0.01, +0.08] per query overall — real but rare (no hire, army budget < 100%,
  another hero target). Win/loss rates unchanged.
- Deviations (`rl/deviation_stats.py`, 10 seeds x 2 colors, 30 days): hero-loop model_r4 leaves the
  built-in answer in 29 decisions per game (~40%; hero targets 187/208), median probability margin
  over the built-in answer 0.07; the SFT base 0. Confidence gate (`NetStrategyPolicy(min_margin)`,
  `play_vs_builtin --strategy-margin`): r4 ungated 5/1/14 d_str -1034; margin 0.3 7/2/11 d_str -940
  [-1487, -414]; 0.5 11/1/8 d_str -191 [-740, +288] duel +0.21 [-0.30, +0.71]; 0.8 8/3/9 d_str -189
  [-640, +208] duel +0.21 [-0.24, +0.64]. The gate removes the harm, no significant gain yet.
  40 seeds (101-140, 80 pairs; `rl/data/gate40`): margin 0.5 35/4/41, d_str -335 [-666, -7], duel -0.02
  [-0.26, +0.23]; margin 0.8 32/9/39, d_str -170 [-478, +136], duel +0.06 [-0.15, +0.29]; both ~-0.75
  heroes and ~+1000 unspent gold. The 10-seed duel plus was luck. `strategy_loop --gate-margin` exists
  (collection + paired games) but was not run: nothing to gain at this signal level.
- Group-advantage update (`train_strategy_net pg`, the GRPO idea without selecting pairs; 2026-10-07):
  all 336 hero-loop queries with >= 2 scored options, loss -sum_i adv_i log pi(i) + kl x KL(ref||pi),
  4 epochs from the 200m base. Held-out mean advantage of the argmax 0.053 (base) -> 0.049 (kl 0.1;
  the loss runs away to -3.2 by pushing negative-advantage options to log pi -> -inf) / 0.053 (kl 1.0,
  argmax unchanged). 40 seeds: kl 0.1 24/2/54, d_str ~-640 (both halves' CIs below 0), duel ~-0.51
  (CIs [-0.85, -0.13], [-0.87, -0.22]) — clearly worse; kl 1.0 37/5/38, d_str ~-140, duel ~+0.03 —
  a tie (it barely leaves the base). Not better than DPO: the signal per query is the bottleneck.
- Plans instead of single decisions (user decision 2026-10-08): whole-game rules on top of the
  built-in AI, evaluated by paired games (`play_vs_builtin`, 40 seeds 101-140, both colors, 30 days).
  Python rules (`strategy_policies.RulePolicy`, `--strategy rule --rule ...`): army=0 30/3/47 d_str
  -449 [-757, -126] duel -0.50 [-0.73, -0.26]; army=50 35/5/40 d_str -72, duel -0.03; hire_after=15
  33/3/44 d_str -428 [-778, -74]; hire_after=8 35/2/43 d_str -191, duel +0.01; max_heroes=1 35/2/43
  d_str -74, duel -0.22; max_heroes=2 31/6/43 d_str -31, duel +0.13 [-0.06, +0.31]. Nothing better.
- Engine plans (`src/fheroes2/ai/ai_plan.{h,cpp}`, `FHEROES2_PLAN="color=Blue,champion=1,
  secondary_min=1"`, off by default; `StrategyEnv(plan=...)`, `play_vs_builtin --plan`, applied to our
  color only; the control games never get it). The user's rules (2026-10-08): one main hero that fights
  most battles; secondary heroes collect resources and dwelling troops, carry minimal armies (one
  monster of a FAST BUT WEAK kind: the fastest of the weaker half), hand armies over in chains;
  single-creature stacks to soak retaliation strikes. Upstream assigns a Champion/Courier only with
  more than three heroes, so on 2kings (2-3 heroes) none of it happens. Implemented: `champion=1`
  (the strongest army becomes Champion and stays while it lives; every other hero a Courier, which
  falls back to Hunter when it has nothing to carry), `secondary_min=1` (`AIPlan::handOverArmy` on
  meeting the champion and on visiting an own castle — the secondary leaves its troops in the
  garrison and takes none). Pitfall found: the castle turn of day 1 runs before the first role
  assignment — "secondary" must mean "not the champion the plan already chose" (else the starting
  hero dumped its army into the garrison). Turn contexts carry each hero's AI `role` (0 scout,
  1 courier, 2 hunter, 3 fighter, 4 champion). Seed 7 trace: the champion had 907 strength on day 10
  (136 without the plan), but the emptied castle fell on day 22.
- Plan sweeps (40-80 seeds, both colors, 30 days; d_str / duel / outcome with 95% CIs):
  champion=1 on 120 seeds (240 pairs): 114/2/124, d_str -254 [-445, -65], duel -0.08 [-0.23, +0.07],
  outcome +0.03, castles +0.05 — no gain. Seeds 101-180 (160 pairs): A champion+secondary_min+
  garrison_slowest 69/1/90, duel **-0.57 [-0.75, -0.39]**; B champion+champion_skills 78/1/81, d_str
  -186 [-403, +30], duel +0.08 [-0.10, +0.26], outcome +0.03 (best, not significant); C primary_castle+
  secondary_guild (RulePolicy builds) 68/6/86, d_str -256 [-491, -18], outcome -0.10 [-0.19, -0.01];
  D champion+skills+garrison_slowest+castles 69/3/88, duel -0.18 [-0.35, -0.01]. The minimal-army rule
  hurts the final duel badly even with a garrison kept; the castle rule loses castles. Then
  `secondary_skills=1` (estates first, user rule).
- Long games and a 6-player map (`rl/data/plans6`; A = the OLD secondary_min without the champion's
  return): 2kings 45d A 33/35/92 outcome -0.39 [-0.52, -0.26]; B 70/22/68 duel +0.06, outcome +0.07;
  E 64/25/71 ~0. 2kings 60d A outcome -0.61; B duel +0.04; E -0.08. Battlefi 30d (20 seeds x 6 colors):
  A castles -0.80; **B d_str +599 [-39, +1282], duel +0.15 [+0.00, +0.29]** (first borderline gain),
  castles -0.18; E duel +0.08. Diagnosis of A (seeds 101-103 traced): the champion never came back for
  the troops the secondaries left in the castle (built-in fighters value an own-castle visit at half
  and ignore it below 500) — fixed (`secondary_min` makes the champion value it fully, threshold
  100); secondaries with one monster die to the rival's main hero (feeding it experience) —
  `secondary_min=2` hands over only on meeting, in a castle the secondary takes the garrison like a
  built-in courier and carries it to the champion.
- Battlefi re-run (`rl/data/plans7`, 40 new seeds x 6 colors): B (champion+champion_skills) duel +0.10
  [+0.03, +0.17]; over all 60 seeds (360 pairs) **duel +0.12 [+0.05, +0.19]** — the first significant
  gain over the built-in AI — but castles -0.33 [-0.47, -0.18]. G (champion+skills+secondary_min=1
  with the champion's return+garrison_slowest) duel -0.12 (Battlefi) / -0.43 (2kings); H (secondary_min
  =2) ~0. Then `secondaries=1` (the non-champions keep the built-in fighter/hunter roles — the
  suspected cause of the lost castles: all-courier secondaries capture none).
- Factorial sweep (user remark 2026-10-09: "some rules only work together"): `champion=1` always on
  (the other keys depend on it), five binary keys S champion_skills, R secondaries=1, M
  secondary_min=2, E secondary_skills, G garrison_slowest in all 32 combinations, Battlefi 30d seeds
  101-140 (`rl/data/factorial`, tags `_f<letters>_<seeds>`). `rl/plan_factorial.py` fits main
  effects + pairwise interactions (factors -1/+1, effect = 2 x coefficient) with a seed-cluster
  bootstrap — every pair informs every effect, so far more power than one-rule-at-a-time sweeps.
- Two strategies (user, 2026-10-09): **outcast** — one main hero whose goal is to beat the rival's main
  hero — and **standard** — capture every castle and kill every enemy hero. The current work trains
  OUTCAST: the final duel is the primary metric, castles/outcome secondary. Interim factorial (4980
  pairs, 21/32 cells): R secondaries=1 castles +0.37* but duel -0.07* (a standard-strategy rule);
  E duel -0.05*; S str +140*; RE duel -0.04*, SR str -169*; best cells fS / fG duel ~+0.11.
- Factorial final (7680 pairs, 32 cells, Battlefi 30d seeds 101-140), duel effects: champion (mean
  over cells) +0.047 [+0.013, +0.081]; G garrison_slowest +0.028*; S 0.00 (str +152*); M -0.03;
  E -0.030*; R -0.084*; RE -0.045* (estates hurt only with built-in-role secondaries: with courier
  secondaries E ~ +0.015 — the user's "estates for non-fighting secondaries"); SR str -143*. R
  castles +0.37* (a standard-strategy rule). Best cells: fSEG +0.152, fSMEG +0.120, fEG +0.119, fS
  +0.109, fG +0.108; every R cell is at the bottom. Confirmation on fresh seeds 141-200 (fSEG vs f,
  `rl/data/confirm`) against the winner's curse of picking the best of 32.
- Confirmation on fresh seeds (Battlefi 30d, 141-200, 360 pairs each, `rl/data/confirm`): f (champion
  only) duel **+0.074 [+0.006, +0.143]**, castles -0.40; fSEG duel **+0.079 [+0.004, +0.151]**, castles
  -0.33; fSEG - f on the same games +0.005 [-0.063, +0.073]. The champion rule is a real outcast gain
  (also +0.047 over the factorial); the extras S/E/G are not proven — the best-of-32 cell's +0.15 was
  the winner's curse. Outcast plan core = `champion=1`; test new rules paired against it.
- Plan keys added 2026-10-10: `chains=1` (troops travel to the champion as a relay: a courier with
  cargo goes to the champion if it reaches him this turn, else to the own hero it reaches this turn
  that stands >3 tiles closer to him; AIMeeting between two secondaries gives the army to the one
  closer to the champion); `split_singles=1` (`AIPlan::BattleSplit` in Battle::Loader after the
  pre-battle ordering: the champion's weakest stack is split into single monsters in the free slots
  — upstream's `splitStackOfWeakestUnitsIntoFreeSlots`, which the AI only uses from Hard difficulty;
  the playtests run Normal — and merged back after the battle; `BattlePlanner::decoyTarget`: a single
  stack of the champion attacks the strongest enemy it can reach that has not retaliated yet).
  Trace (Battlefi seed 141): singles in 5/12 champion battles (all 5 slots are often full).
- Sweeps of the new keys (Battlefi 30d, fresh seeds 141-200, 360 pairs each, `rl/data/chains`, `rl/data/split`;
  paired against f = champion only on the same (seed, color) from `rl/data/confirm`): fC (champion+chains)
  vs built-in duel +0.063 [-0.002, +0.130], d_str +399 [+35, +764], castles -0.29; fC - f duel -0.010
  [-0.081, +0.056], d_str +128 [-222, +478], castles +0.10 [-0.03, +0.24]. fX (champion+split_singles with
  decoy targeting) vs built-in duel +0.071 [+0.004, +0.143], castles -0.37; fX - f duel -0.003 [-0.069,
  +0.067], d_str -30. Neither adds anything measurable to the champion rule.
- Single stacks measured directly (`rl/split_bench.py`, battle server `new` keys `aspl`/`dspl`: 1 = upstream
  weakest-stack split + champion targeting, 2 = split only, 3/4 = the same with the "fast but weak" split —
  `split_singles=2`, `AIPlan::splitFastStackIntoFreeSlots`): every harvested real battle (4 maps, 6270 battles
  with a split, 5 seeds), built-in AI on both sides, paired by (setup, side, seed). Findings: the upstream
  weakest stack is slower than the main stack in 63% of the battles (its singles move after it); the first
  targeting sent singles at enemies no stack of ours followed up (it now needs an unmoved melee follow-up stack
  that can attack the target at once — then 40-50% of the decoy hits are followed by a main-stack hit on the same
  target in the same round). Result: every variant within +-0.01 score, +-0.005 army share lost, vs heroes
  included (best split+target +0.008 [-0.006, +0.023]); the fast split loses slightly more (+0.4% army, the
  singles die). No measurable gain with the built-in AI driving the battle.
  Kept anyway (user decision 2026-10-10: the rule is useful in real play, the built-in battle AI may just not
  exploit it): outcast plan core = `champion=1,split_singles=1` (weakest-stack split + decoys with a follow-up).
  Pitfall: the AI role is not serialized, so an MCTS replica of a split_singles game does not reproduce the decoy
  targeting (the battle server sets roles only from `aspl`/`dspl`).
- More plan keys (2026-10-10, the user's remaining rules): `defend_relay=1` (chains to a battle far from the
  champion: a courier with troops carries them to an own castle with a DEFEND task that the champion is > 10 tiles
  from and leaves them in the garrison), `mana=1` (every castle builds Mage Guild 1 first, the champion values a
  night in an own castle with a guild by 30 x missing spell points when below half), `collect=1` (secondaries
  value dwellings, mines, resources and artifacts x2; artifacts already travel to the higher role in AIMeeting).
  2^3 factorial on top of `champion=1,split_singles=1` (Battlefi 30d, seeds 201-260, `rl/data/f3`, tags g/gD/gM/gC/...).
- Infrastructure (2026-10-10, open items closed):
  - Strategic queries carry `"now"` (the player's resources, castles and heroes at the moment of the query, the
    turn_context shape); `strategy_net.fresh_context` overlays it on the start-of-turn context (older records
    without it are unchanged). Measured: 77 of 88 mid-turn hero-target queries (2kings 7d) had stale heroes.
  - Battle history in search: `battle_agent` keeps the main line (`_battle_history`, one entry per action it sent;
    planner-decided actions are unknown to it), MCTS gives every searched state the root's history + the search
    path (`_Node.state`), `gate.py` passes it too. Real game check: history up to 151, replica synced 230/230.
  - Retreat and surrender are legal moves (`EnumerateEscapes`: exactly `ApplyActionRetreat`/`Surrender`
    preconditions, appended last, wire args `[]`): ResNet slots 1460/1461 (`ACTION_SPACE` 1462), transformer
    tokens 173/174 (`NUM_POLICY_TOKENS` 175); older checkpoints load with the new rows fresh
    (`transformer_model.grow_rows`, also for the ResNet). The battle server restores the kingdoms' funds at every
    rebuild/restore (a surrender pays gold from the world's kingdom; the next replay found it unaffordable).
    Fixed later the same day: battle_start sides carry `"gold"` (the kingdom's), the battle server `new` op takes
    `agold`/`dgold` and uses them for the sides' kingdoms (`setGold`, `saveKingdomFunds`).
  - No gaps in the battle history: the engine reports the built-in AI's commands after a "planner" reply or a
    rejected action (`{"ev":"planner_actions","bid","acts":[{act,args}]}`, `BattleAgent::reportPlannerActions`, no
    reply), battle_agent adds them; selfplay passes the history to the search too.
  - Escapes have value: battle states of a finished battle carry `"flee"` (the side) and `"how"`
    (`retreat`/`surrender`); `encoding.value_target` (and `mcts.terminal_value`) credit the loser 0.4 for a retreat
    (the hero survives) and 0.8 for a surrender (he keeps the army) — zero-sum; gen_expert records keep flee/how.
- Plan keys, round 3 (2026-10-10, user answers): `mana=1` is now an overnight stay — the castle value counts how
  much movement is left on the day of ARRIVAL (`usedOnArrival`, even days away), weight 200 x missing spell points
  below 2/3, and the champion arriving with < 2/3 of his movement stays till the next day (SLEEPER); guild built
  with `BuildIfPossible` (the funds x2 rule never built it in 30 days). On Battlefi it rarely matters: the champion is
  3-4 days from his castle when the mana runs low. `primary_castle=1` (`AIPlan::isPrimaryCastle`: the most developed
  castle, kept while owned; the others build a Mage Guild + income structures only). Single stacks by the situation
  (`singleStackTarget`): block the strongest enemy shooter (>= 10% of the enemy) reachable this turn, else soak a
  retaliation for a follow-up, else cover an own shooter an enemy can reach — split_bench: changes 1098 battles, all
  variants still within +-0.01 score.
- Rule mechanism (user request): (1) `rl/rule_mining.py` — per checkpoint day, strategy features of every
  player-game (concentration, heroes, the top hero's level/skills/artifacts, dwellings, buildings, gold, garrison
  share, ...) related to the final duel label AFTER regressing it on the player's strength that day (log army, castles):
  "what goes with a better duel at the same strength", seed-cluster bootstrap CIs. On 3000 2kings player-games
  (`strategy_value_final5_2kings.jsonl`): dwellings +0.12..0.15 per sd (early), garrison share -0.04..-0.10, top
  hero's army share +0.06, shooter share +0.06..0.08, pathfinding +, ballistics/leadership - (necromancy - is the
  race). Associations, not causes. (2) candidates become plan keys (`dwellings_first`, `no_garrison`,
  `champion_skills=2`), (3) `rl/plan_race.py` races them against the reference plan on fresh seeds, paired by
  (seed, color), dropping a candidate when its CI is below 0; a winner still needs a fresh-seed confirmation.
  First race: `rl/data/race1` (Battlefi 30d, seeds 261-320, reference champion=1,split_singles=1).
- Race 1 result (360 pairs each): no candidate beat the core — no_garrison +0.011 [0, +0.028] (barely triggers),
  champion_skills=2 -0.009, dwellings_first -0.012, primary_castle+mana -0.033, mana (overnight) -0.036; the three
  mined keys together dropped in round 3 (-0.097 [-0.189, -0.001]): 2kings associations did not transfer. The core
  itself on 261-320: duel +0.017 [-0.054, +0.088], castles -0.28, str +553; pooled over seeds 141-320 (1080 pairs)
  champion=1,split_singles=1 duel **+0.055 [+0.016, +0.094]**. The 2^3 factorial (seeds 201-260) of defend_relay /
  mana (old) / collect: all three slightly negative for the duel, defend_relay -174 str* (troops left in castles),
  all together str -573*.
- Mining on the map we play: `strategy_value.py gen --plan` (every player uses the plan) recorded 480 Battlefi 30d
  games with the core plan (`rl/data/mine1_battlefi.jsonl`, 2880 player-games, ~7 s/game). The final duel label is
  degenerate there (everyone but the strongest player loses it clearly: -1), so records carry two continuous labels:
  `hero` (minus the hero equivalent against ONE reference per game, the strongest hero; for its owner the second)
  and `army` (log2 of the strongest hero's army). Raw associations are might-vs-magic (attack/defense/leadership +,
  knowledge/spell points/wisdom/guilds -: the hero's class), so `rule_mining --by-race` controls for the strongest
  hero's race. Left at the same strength and race (hero label, days 7/14/21): mage guilds -0.09..-0.16 per sd, the
  top hero's army share +0.10..0.11, heroes / hires early -0.06..-0.10, buildings/dwellings early +, garrison share -.
  New keys `no_guilds=1` (`AI::BuildIfPossible`/`BuildIfEnoughFunds` refuse mage guilds) and `max_heroes=N` (no hire
  beyond N, `purchaseNewHeroes`); race 2: `rl/data/race2` (seeds 321-380).
- Race 2 result (360 pairs each, vs the core on the same games): **max_heroes=2 duel +0.086 [+0.008, +0.163],
  max_heroes=3 +0.085 [+0.006, +0.164], no_guilds+max_heroes=3 +0.091 [+0.014, +0.166]** — the first keys that beat
  the core — but castles -0.19..-0.28 and total army strength -620..-1060 (fewer heroes: less army in total, a
  stronger final hero). no_guilds alone +0.009, no_guilds+dwellings_first -0.014. Core vs built-in on 321-380: duel
  +0.030. Confirmation on fresh seeds 381-440 (`rl/data/confirm2`) against the winner's curse.
- Confirmation (seeds 381-440, 360 pairs each, vs the core): max_heroes=2 duel 0.000 [-0.071, +0.072] (the race-2 gain
  was the winner's curse), max_heroes=3 +0.060 [-0.013, +0.136], no_guilds+max_heroes=3 +0.047 [-0.033, +0.127]; costs
  castles -0.09..-0.14, total army -770..-1190. Pooled race 2 + confirmation (720 pairs): max_heroes=3 **+0.073
  [+0.019, +0.127]**, no_guilds+max_heroes=3 +0.069 [+0.014, +0.125], max_heroes=2 +0.043 [-0.009, +0.096]. Core vs
  built-in on 381-440: duel +0.064. **Outcast plan core (user decision 2026-10-12): champion=1,split_singles=1,
  max_heroes=3** — test new rules paired against it.
- Mining round 2 (`rl/data/mine2_battlefi.jsonl`: 480 Battlefi 30d games, every player on the new core; hero label,
  by race): buildings/dwellings early +0.17 (dwellings_first already failed), guilds -0.07..-0.14 (no_guilds failed),
  new: the top hero's artifacts +0.06..0.09, level +0.08..0.10, shooter share +0.05..0.08. Keys `shooters_first=1`
  (castle recruitment buys shooter dwellings first), `champion_artifacts=1` (artifact objects x2 for the champion),
  `champion_xp=1` (monster fights x1.5 for the champion); race 3: `rl/data/race3` (seeds 441-500, vs the new core).
- Race 3 result (360 pairs each, vs the core): **champion_xp duel +0.075 [+0.005, +0.146]**, castles +0.02, str +289
  [-31, +617] (no cost); champion_artifacts +0.038 [-0.032, +0.111]; all three +0.053; shooters_first +0.012. Core vs
  built-in +0.040. Confirmation of xp and arts on seeds 501-560 (`rl/data/confirm3`).
- Confirmation 3 (seeds 501-560): champion_xp -0.010 [-0.090, +0.070], champion_artifacts -0.064 [-0.145, +0.019] —
  both were the winner's curse (pooled 720 pairs: xp +0.032 [-0.023, +0.090], arts -0.013). Not adopted. The core vs
  built-in on 501-560: duel +0.174 [+0.093, +0.251]. The current core (champion=1,split_singles=1,max_heroes=3) vs the
  built-in AI over seeds 321-560 (1440 pairs): **duel +0.113 [+0.075, +0.153]**, castles -0.60, army strength -777.
- Other maps (core vs built-in, 30 days, `rl/data/maps1`): Thechaos (seeds 601-660, 300 pairs) duel +0.031 [-0.008,
  +0.071], castles -0.35*, army -2234*, outcome -0.017 [-0.033, 0.000]; 2kings (seeds 601-720, 240 pairs) duel -0.057
  [-0.203, +0.100], castles -0.04, army -202*. The core's duel gain is mostly a Battlefi result (every rule so far was
  selected there): weaker on Thechaos, none on 2kings. Next rule work should race on several maps at once.
- `plan_race.py` races on several maps (`--maps A.mp2:10,B.mp2:30`; combined score = mean of the per-map means,
  seeds resampled within maps; no `--reference` = compare with the built-in AI). Race 4 (`rl/data/race4`, seeds from
  801, 4 rounds: Battlefi 40 / Thechaos 40 / 2kings 120 seeds, 680 pairs each), duel vs built-in:
  champion=1: Battlefi +0.064 [-0.003, +0.133], Thechaos +0.019, **2kings -0.152 [-0.264, -0.027]**, all -0.023;
  max_heroes=3: Battlefi +0.066, Thechaos -0.019, 2kings 0.000 (never binds there), all +0.016;
  champion+max_heroes=3: Battlefi +0.066, Thechaos +0.002, 2kings -0.152*, all -0.028;
  core (+split_singles): **Battlefi +0.143 [+0.053, +0.230]**, Thechaos +0.005, **2kings -0.126 [-0.243, -0.004]**, all
  +0.007. The champion rule is map-dependent: it helps on the 6-player Battlefi and hurts on the 2-player 2kings
  (2-3 heroes: making every other hero a courier costs the hunters); nothing helps on Thechaos.
- Why nothing moves on Thechaos (2026-10-14): (1) the duel label is saturated there — in race 4 the core left the duel
  unchanged in 76% of the pairs (Battlefi 75%), but changed it by >= 1 in only 8% (Battlefi 18%, 2kings 35%): our
  player is rarely the strongest, so control and treatment both lose the final duel clearly; (2) the map is a
  different game: rivals are visible from day 1 (Battlefi: first rival seen on day ~27), the strongest hero ends at
  level ~12.5 (Battlefi ~8.3) — constant early fighting, while the champion plan pays off by growing one hero quietly
  (4 core games per map, every player on the core; `heroes` at day 30 2.5 vs 2.9, champion present ~92-96% of days).
  New keys `champion_min_heroes=N` / `champion_min_players=N` (built-in roles below N heroes / players); with
  champion_min_players=3 the 2kings games equal the built-in ones exactly. Race 5: `rl/data/race5` (seeds from 1001).
- Race 5 (seeds from 1001, 680 pairs each, duel vs built-in): core+champion_min_players=3: Battlefi +0.001
  [-0.090, +0.087], Thechaos **+0.066 [+0.026, +0.108]**, 2kings 0.000 (= built-in), all +0.022 [-0.011, +0.053];
  core+champion_min_heroes=3: all +0.005. Per-map results swing a lot between seed blocks (Battlefi core: race 4 +0.143,
  race 5 +0.001); pooled races 4+5: Battlefi +0.072 [+0.002, +0.144] (480 pairs), Thechaos +0.035 [-0.010, +0.082].
  champion_min_players=3 removes the 2kings harm and keeps the rest.
- Thechaos mining (`rl/data/mine3_thechaos.jsonl`, 480 games x 5 players on the core, hero label, by race): weaker
  than on Battlefi (<= 0.12 per sd). Consistent: the top hero's level +0.07..0.12 (day 14-21), buildings +0.04..0.10,
  leadership -0.05..-0.075, defense +0.06, pathfinding/logistics + (day 21), spell book/guilds + later (magic matters
  in the long fights there), shooter share -0.08 (day 21, the opposite of Battlefi). Race 6 on Thechaos with the
  continuous hero metric (`play_vs_builtin --hero`, `plan_race --metric hero`; seeds from 1101): champion_skills=2,
  champion_xp, dwellings_first, mana vs the core with champion_min_players=3 (`rl/data/race6`).
- Race 6 result (Thechaos, seeds 1101-1160, 300 pairs each, hero metric vs the core): champion_skills=2 -0.028
  [-0.087, +0.035], champion_xp -0.014, dwellings_first +0.035 [-0.018, +0.087], mana -0.004 — nothing; duel, castles
  and army differences all within noise too. The core itself on Thechaos vs built-in: hero +0.066 [-0.026, +0.171],
  duel +0.007 [-0.034, +0.046], castles -0.37*, army -2121*: there it only costs castles and army.
- Battle nets v4 (2026-10-15, user: back to training): harvest with the current engine (retreat/surrender legal,
  side gold, flee/how), Battlefi/Thechaos/2kings/Arena seeds 1-40 (11 408 battles) + gate seeds 101-104 (1 095),
  `rl/data/v4`; gen_expert: 297 745 records (2000 random + all real; expert retreats 249, surrenders 17; 5 752 records
  with a flee outcome). ResNet 10 epochs: held-out imitation exact **0.671** (v3 0.545), value MSE 0.156; transformer
  small 4 epochs: 0.653, value MSE **0.105**. Paired gate (240 held-out (setup, side) pairs, MCTS 32): ResNet
  33/158/49 (wins 48% vs 50%), transformer 36/155/49. **More search is worse**: ResNet MCTS 128 20/140/80, wins 30%
  (the value net's errors compound) — `gate.py --sims 0 --model M` now plays the policy alone.
- Battle GRPO (user: "several rollouts like GRPO" instead of single-rollout DPO): battle server `restore` takes
  `"reseed"` (the battle RNG is re-seeded after the candidate move: several rollouts of one position see other dice;
  reseed 0 = deterministic as before). `rl/battle_grpo.py collect` — at 20% of the decisions of real battles the
  built-in move + the policy's top 3 + 1 random move, each rolled out 8x with reseed 1..8 (common random numbers);
  `train` — loss -sum A_i log pi(i) + kl x mean (log pi - log ref)^2, A_i = (mean_i - group mean) / (std + 0.05).
  48 259 decisions (v4 setups, ResNet v4 candidates). Honest headroom (pick by rollouts 1-4, measure on 5-8): +0.0215
  score per decision over the built-in move, the pick differs in 47%; the built-in move is the best candidate in 51%.
  Training (validation: mean score of the net's preferred candidate; built-in +0.2642, start +0.2614): kl 0.5 lr 3e-5
  +0.2626; kl 0.1 lr 1e-4 5 ep +0.2682; **kl 0.02 lr 1e-4 5 ep +0.2731** (~40% of the headroom). Gates (240 pairs):
  v4 policy alone 28/164/48; GRPO kl 0.02 policy 35/152/53 (wins 50% vs 50%), **with MCTS 32 43/153/44** — the first
  battle net with as many better as worse pairs; not yet significant at 240 pairs.
- Large gate (all 1 095 held-out setups = 2 190 (setup, side) pairs; `gate.py` used to spawn a new engine per battle
  through `envs.setdefault(map, BattleEnv(...))` and died at ~508 setups of "too many open files" — fixed; run gates
  ONE at a time: 4 parallel gates under `taskset -c 0-7` ran ~60x slower than one alone), policy alone, better/equal/
  worse: v4 248/1516/426; GRPO r1 (kl 0.02) 374/1468/348; r2 (on-policy candidates from r1, data r1+r2, from r1) kl 0.02
  416/1427/347, **kl 0.005 462/1410/318 (sign test p ~ 2e-7)**; r3 (candidates from r2 kl 0.005, data r1-r3) kl 0.005
  475/1380/335, **kl 0.001 482/1386/322** (`az_battle_grpo3_v4b.pt`, the best battle policy). Win rates stay 49-50% vs 50%:
  the gain is creatures kept (same outcomes, cheaper). Validation pick r3 +0.2917 vs built-in +0.2695 (start +0.2895):
  the rounds flatten out.
- **MCTS backup bug (fixed 2026-10-15):** the backup flipped the value's sign per tree level (chess-style), but battles do
  not alternate — one side often moves several times in a row — so the search preferred the opponent's moves in those
  nodes; the reason "more search is worse" (v4 MCTS 128 20/140/80). Now a child's value is kept for its parent's side to
  move (`test_mcts_backup_follows_the_side_to_move_not_the_depth`). Every MCTS number before is with the bug.
  Fixed search, GRPO r2 kl 0.005, 2 190 pairs: policy alone 462/318; MCTS 32 408/393 (old search 414/379); MCTS 128
  462/322 — search still adds nothing over the GRPO policy.
- Value from the rollouts (`battle_grpo.py value`; collect now stores per-rollout parts [outcome, own left, enemy left]):
  ResNet share head (`share_fc`, expected own/enemy strength left as shares of the current ones), only the value side
  trained (trunk + policy frozen): value MSE 0.035 -> 0.018, share MSE 0.27 -> 0.011 (r3 data, 48k positions). MCTS
  `--score-mode` (leaves valued like the rollout score, rescaled to the search root's strengths): **105/1278/807, wins
  42%** — the value's error (~0.1 per share) is ~5x the real difference between moves (honest headroom +0.02 score per
  decision), so a search that trusts it overrides the much better policy. The plain value (MCTS 32) 408/386. Conclusion:
  the GRPO policy without search is the battle player; search needs a far more precise value (or Q per move).
- The battle net in real games (`rl/data/battlenet1`, Battlefi 30d seeds 1201-1260, 360 pairs, core plan for our color
  in both arms; `play_vs_builtin --battle policy --model az_battle_grpo3_v4b.pt` vs `--battle planner`, paired by
  (seed, color)): net - built-in battles duel -0.022 [-0.099, +0.054], hero -0.029 [-0.121, +0.069], army -251 [-587,
  +105], castles -0.08 [-0.19, +0.03]. The plan's own gain is unchanged (duel +0.107 / +0.085 vs the built-in AI). The
  gate's "more creatures kept" does not show up as a stronger game; no measurable effect.
- Strategic training speed (2026-10-18; the 200m SFT + hero-value run did 52 s per step, 4 641 steps per epoch, stopped
  after 7 h): not a bug — compute. A step = 32 SFT queries + 32 value states of ~100-370 tokens through 218M parameters,
  ~6 x N x tokens ~ 1.7e13 FLOP; the server's 8 cores (AMD EPYC 9654 vCPUs) do 0.75 TFLOPS fp32 / 1.62 TFLOPS bf16 on a
  plain 4096 matmul, the model reaches ~0.4-0.5 TFLOPS fp32. Profile of one batch (`logs/prof_strat.py`): fp32 with
  gradient checkpointing SFT 12+33 s, value 10+29 s; bf16 autocast without checkpointing SFT 7+12 s, value 6+11 s
  (~2.4x faster; RAM is no limit on the server). Token building 0.04 s. Remedies: bf16 autocast + no checkpointing,
  fewer SFT queries (imitation loss 0.003 after 100 steps), the 50m preset (~4x fewer FLOPs).
- Joint model (2026-10-18/19, user: one transformer for battle + strategy, GRPO for both): `train_strategy_net` on
  `unified_200m` with battle imitation (expert v4 with history) + battle GRPO (`--battle-grpo`, `battle_grpo collect
  --history`; `train_dpo.transformer_group_logps`: one prefill per decision) + strategic value (hero label / 3) +
  optional strategic imitation (`--sft-every`) + short-horizon strategic GRPO (`--short-data`: `strategy_short.py collect`
  branches 3 days x 2 lucks, scored by the model's own value head at every report, advantages normalised by the group's
  spread, `--short-kl`); bf16, no checkpointing, 6 cores + 2 collectors; reports every hour (`--report-minutes`) with
  a battle gate (`gate.paired_gate`, 120 pairs) and every 3rd with whole games (`--game-check-every`: plan + ResNet
  battles with built-in vs network answers, and the joint model for everything; 12 pairs). Step ~26 s.
  Results: battle imitation 0.27 -> 0.35 in ~20 h (ResNet 0.67), gate ~15/61/44 (wins 42% vs 50%); the joint model
  for everything in games: hero -1.4..-2.0 vs the built-in AI. Short-horizon strategic GRPO (kl 0.02, no imitation):
  the net left the built-in answer in 21% -> 36% of the queries, its pick beat the built-in answer by its OWN value
  (+0.06 vs +0.02), but in games: net strategy - built-in answers hero -1.34 / -1.77, duel -0.20 / -0.53, army -2147 /
  -2943, gold **+21 013 / +14 589**, castles -0.4 / -0.9 — it changed ~99% of the army-budget answers and hoarded: on a
  3-day horizon the value rewards unspent gold. Stopped (user decision); `--short-kinds` now leaves army out by default;
  value data with deviating answers (`rl/data/mine4_battlefi_*`: core plan for every player, epsilon 0.3/0.5).
- Joint model, 2026-10-19..21 (continued):
  - Value vs hoarding: in the exploration games (`mine4`, 2880 player-games) under-spending on the army goes with a
    weaker final hero (all army answers below 100%: hero -0.51 [-1.10, +0.11] at the same other deviations), random
    answers in the other queries clearly hurt (-2.2 per share); but the value 3 days later still prefers the lower
    budgets (best option below 100% in 61-63% of the army queries, gap +0.005 — below its precision).
  - GRPO normalisation: dividing by the group's spread turns gaps of 0.001-0.01 into advantages of ~1 — `--short-eps`
    0.3 (label units). Hero targets only at eps 0.3: deviations 1-2%, no gain in games (12 pairs, net strategy - built-in
    answers hero -0.03, duel +0.08).
  - Bug: the advantage loss over ALL options pushed a negative-advantage built-in answer's probability to unscored
    options (targets: 89% deviations to unscored options) — `scored_advantage_loss` renormalises over the scored group.
    The KL reference was the start model of every restart (drifted across restarts) — `--short-ref` pins it.
  - One-week branches (`strategy_short.py collect --horizon 7`, `rl/data/short7_battlefi_c*`, 4560 queries, 985 hero
    targets per 1032): the value still cannot tell the built-in target from random ones (built-in = group mean,
    best of 4 in 38%; per-option means -0.11..+0.54 by menu position: noise); GRPO learned spurious patterns (targets
    0.013 accuracy, 95% deviations, the pick worse than the built-in one by the value itself). Short-horizon strategic
    GRPO stopped: the value is too coarse to compare single answers a few days later.
  - Whole-game GRPO (`rl/strategy_game_grpo.py`, `train_strategy_net --game-grpo`): groups of 8 seeded games per
    (seed, color), every player on the plan, per-turn random streams; reward = minus the hero equivalent vs ONE
    reference per group (the strongest rival hero of game 0); A_k = (R_k - mean)/(std + 0.3). v1 explored with uniform
    random answers (eps 0.1) and pushed -A log pi(answer): biased — a near-zero-probability answer rises a lot on A > 0
    and has little to fall on A < 0, so reward noise became a steady drift away from the plan (86 steps: army 0.14,
    targets 0.52). v2 is on-policy: answers SAMPLED from softmax(log p / T) (T=5: ~17% non-greedy from the imitation
    net), the update trains log softmax(log p / T); games stored once (days + answers, history rebuilt per answer).
    First 115-129 groups (~1000 games, 2 collectors, ~16 groups/h): val mean A x log pi_T -0.010 / -0.008 / -0.038 /
    -0.012 (no learning), game check net strategy - built-in answers hero -0.70, duel -0.46 (12 pairs), the policy
    flattened (greedy share 83% -> 56-60%). Now (user decision 2026-10-21): updates paused until ~1000 groups, 6
    collectors on a FROZEN model (`unified_200m_collect.pt`, the plan-imitating start), training on 2 cores with
    imitation (`rl/data/game_grpo_v2_c*.jsonl`, ~33 groups/h).
  - Battle part of the joint model: imitation 0.44-0.46, gate 15-19 better / 35-40 worse of 120 (wins 44-47% vs 50%);
    the joint model for everything in games hero -0.28..-0.71 vs the built-in AI (was -1.4..-2.0).
  - Memory: the joint run was OOM-killed once (no traceback; the training process reached 58 of 64 GB during reports).
    (1) value trajectories kept as compressed lines (`strategy_value.LazyTrajectory`): 30 -> 12 GB after loading;
    (2) heap fragmentation in reports: `release_memory()` (gc + malloc_trim) after every report and
    `MALLOC_ARENA_MAX=2 MALLOC_MMAP_THRESHOLD_=16777216 MALLOC_TRIM_THRESHOLD_=67108864` (a 1 MB mmap threshold kept
    the memory at 24-30 GB but made the backward pass 2x slower). `logs/memwatch.log` records the memory every 5 min.
  - Signal in the v2 groups (`rl/game_grpo_signal.py`, 976 groups / 7360 games of the frozen plan-imitating model, T=5;
    56 groups without reward spread): within-group regression of the reward on deviation counts — army budget below
    100% **-0.020 [-0.027, -0.013] per deviation** (both halves), explicit building instead of "let the built-in AI
    decide" **+0.028 [+0.005, +0.049]**, of which "build nothing" **+0.049 [+0.002, +0.105]** (moat/captain/turrets
    +0.06..0.07, CIs across 0); hero targets 0.000, hire -0.005. Reading: for the final duel, build less and spend on the
    army. joint16 (2 cores) died again at 02:10 on 2026-10-22 without a traceback with ~54 GB in use (training 32 GB +
    6 collectors): the collectors' 200m models count — keep the total under the half-server budget. joint17 trains
    `--game-grpo` on the v2 groups (8 cores, T=5, kl 0.02 pinned to its start, no strategic imitation).
  - Collector speed: the collectors were bound by the 200m strategic net, not the engine (python 100% of its core, the
    engine idle; torch's 2 threads on one core fought: 1.7M involuntary switches). One 12-day game on one server core:
    2 threads fp32 32.4 s, 1 thread 18.9 s, **1 thread + bf16 7.3 s** (`NetStrategyPolicy(threads, bf16)`,
    `strategy_game_grpo collect --threads 1 --bf16`, now the collectors' setting). The strategic channel itself costs
    nothing (laptop: engine alone 6.1 s, through the channel with built-in answers 5.3 s; Python 0.3 s of it).
  - Checkpoints are saved atomically (temp file + rename): collectors re-read the model of a running training.
  - **`rl/models/IN_USE.txt` on the training machine (since 2026-10-30):** the user prunes `rl/models/` by hand (that
    day an eval snapshot still in use went with the old epochs). Every checkpoint a running or planned job needs (start
    model, training output re-read by collectors, eval snapshot, hint model) gets a line `file - job - since` there
    when the job starts and loses it when the job is done; everything not listed may be deleted. New snapshots are
    also named in the status message.
  - Status of a run: `rl/run_status.py` on the training machine, or `rl/run_status.sh RUN COLLECT DATA` from another
    one with `FHEROES2_SERVER` (ssh arguments) and `FHEROES2_DIR` in the environment. Never commit the training
    machine's address (user request 2026-10-21; it is in no tracked file nor in the history).
- **JOLT (user request 2026-10-26, `rl/jolt.py`; paper: Joint On-Policy Learning and Teaching, arXiv 2610.10447).**
  ONE joint network in two roles: the privileged TEACHER = the network with hints, the STUDENT = the network without
  them (the player that plays real games). Teacher: -A log pi_T(sampled answer) + beta_T KL(pi_T || sg pi_S); student:
  beta_S KL(pi_S || sg pi_T) along its own decisions, and (JOLT+, the user's choice, default; `--jolt-plain` = without)
  its own outcome advantage -A log pi_S. Both update the shared weights. The options are discrete, so the KLs are exact
  over the legal options (the paper samples token log-ratios). Defaults beta_T 0.01, beta_S 0.1 (paper 0.001-0.03, 0.1).
  - Strategy (user: "the student must lose its access to the built-in AI"): `strategy_net` views `full` (every model
    so far) / `teacher` / `student`. Student: no target values, ranks or value-sorted order (shown by distance,
    `option_order`; logits back in canonical order, `canonical_logits`), no hire `bi` flag, no "let the built-in AI
    build" option (build = candidates + nothing for both roles). Teacher: the built-in AI's answer flagged in the last
    feature slot (the full view's "built-in decides" slot). The AI role of heroes never reached the strategic tokens.
    Build hint: the engine's build query now carries `bi` — `AI::setBuildProbe` runs the built-in castle development as
    a dry run (no purchase, no trade, no boat; first pick only) before the query: equal to the built-in build_result
    in 322/322 queries (2kings + Battlefi, 30 days, all answers skip). `NetStrategyPolicy(view=...)`,
    `play_vs_builtin --strategy-view student` (the real-game check of the student), value data keeps full-view indexes
    (`full_index`).
  - Battle: the teacher's hint is the battle ResNet's move distribution (grpo3), per first-step token and per (attack
    cell, direction): `AzBattleTransformer` `hint_proj` (ACTION token), `hint_dir_proj` (direction decode token),
    `hint_scale` x log(hint + 1e-3) on the logits; all zero-initialised and bias-free, so an untrained teacher equals the
    student exactly and older checkpoints load with a silent teacher. `forward_batch(hints=...)`.
  - Data: `jolt.py collect` — real setups walked by the STUDENT on one side (built-in AI on the other, side drawn per
    battle); at `--rate` of its decisions `--group` teacher samples (with the hint) and `--group` student samples, each
    rolled out `--rollouts` times to the end with the built-in AI (reseed 1..K), the walk continues with the first student
    sample. `strategy_game_grpo.py collect --jolt --temperature 1` — per seed `--group` teacher games + `--group` student
    games (role per game, reward centred within the role / (spread + eps)).
  - Training: `train_strategy_net.py sft --data <any sft file> --sft-every 0 --epoch-by jolt --jolt-games FILES
    --jolt-battles FILES` (+ `--micro`/`--battle-micro`; both files may still be growing). Reports: strategy `kl`,
    `agree` (argmax student == teacher), `student_builtin` / `teacher_builtin` (argmax == the built-in answer); battle
    `kl`, expected rollout score of the student / teacher / hint over the scored moves, `hint_scale`.
  - Status: implemented and smoke-tested end to end (small fresh model: collectors on the real engine, one training
    epoch).
  - **jolt1 (2026-10-26/27, from joint21_e4, lr 5e-5, beta_T 0.01, beta_S 0.1, JOLT+) collapsed in battle.** Final duels
    of the collectors' games without a trend (teacher 7-17%, student 7-15% per model version, no game won in 30 days);
    the student's real battles 50% won -> 26% (after ~18 h) -> 6% -> 0%, gate 49% -> 3% wins. Cause: the zero-initialised
    hint barely switched on (hint_scale 0.011 after 21 h, battle KL(student||teacher) 0.0002) — the teacher WAS the
    student, so the battle part was plain on-policy policy gradient without any anchor, fed by collectors playing the
    drifting model. Only the last checkpoint existed (`unified_200m_jolt1_broken.pt`). Fixes, all for the TEACHER only
    (user decision 2026-10-27; the student learns from the teacher alone): `--jolt-teacher-anchor W` (the teacher's
    battle policy imitates its hint, cross-entropy), `--jolt-teacher-anchor-strategy W` (-W log pi_T(built-in answer)),
    `--jolt-hint-scale` (start the hint at a given scale). Also `--keep-epochs` (`<out>_e<N>.pt`) and `--jolt-keep N` /
    `--jolt-keep-games N` (train on the newest N battle decisions / strategic answers only). The decisive check stays paired real games of the STUDENT (`--strategy-view
    student`, battles by the joint net) against the reference.
  - jolt2 (2026-10-27, from joint21_e4 with hint_scale 1, both teacher anchors 1, beta_S 0.1): stable, no collapse, but
    no gain in 13 h — strategy final duels teacher 13-18% / student 12-16% per model version, student battles 47-49% won,
    gate 48-50%. The teacher does its job (battle = the hint's level, strategy = the built-in answer in 94-100%), the
    student barely follows it: battle KL(student||teacher) stays ~2.6, strategic 4-10.
  - **Signal measured (jolt2 data, 2026-10-27).** Battle: with replacement 8 samples gave 3.2 distinct moves, one move in
    12% of the decisions; the median score spread between the sampled moves 0.009, > 0.05 in only 20%. Strategy: ~95
    answers per 30-day game, ~25% not the greedy one (~24 deviations), all credited with the game's reward; reward sd
    within a role group 0.77 (luck), against per-deviation effects of ~0.02-0.05 (v2 regression). Consequences:
    - battle collectors now `--distinct` (each role's moves without replacement, Gumbel top-k; the first one is a plain
      sample, the walk stays on-policy) + adaptive rollouts `--screen 2 --rollouts 12 --min-spread 0.05` (drop decisions
      whose moves score alike) `--rate 0.4` — running since 2026-10-27 17:55 (`logs/jolt2b_collect.sh`);
    - NOT done, wrong on second look: "sparse deviations" (1-3 explored answers per game instead of ~24). Luck dominates
      the reward spread whether there are 3 or 24 deviations, so fewer deviations means ~8x less signal per game at the
      same noise. A plain critic baseline (lambda 1) was measured before to give the SAME interval widths (the luck after
      the answer dominates); only lambda 0.5 narrowed them (2-5x, trusting the critic, needs per-day values).
  - **Idea (a) (implemented 2026-10-27): explore where the effects are.** The v2 regression found real effects only for the
    army budget (-0.020 per deviation below 100%) and building (+0.028 explicit, +0.049 "build nothing"), none for hero
    targets (0.000) and hire (-0.005). Per-kind exploration rates in the strategic collectors raise the signal per game
    at the same luck noise: `strategy_game_grpo collect --kind-temperature target=1,build=3,army=4` (SampleBranch draws
    each kind from softmax(log p / T_kind); kinds not listed keep --temperature) and `--kind-epsilon army=0.1` (that
    share of answers uniform-random, marked "eps"). Every answer stores the T it was drawn with, and BOTH update terms
    temper per answer (`train_strategy_net --game-grpo` and `jolt.strategic_loss` read the record's "T"; the KL leashes
    and the JOLT anchor stay on the plain policy), so the update stays on-policy for the per-kind sampler — note the
    on-policy step size makes the push scale 1/T (kinds explored more get a smaller push per answer). An "eps" answer is
    off-policy: its policy term is 0 (game_records/group_records), its reward still feeds the Q head (rare options get
    samples that tempered draws would not give).
  - **Idea (b) (implemented 2026-10-27): a pooled advantage head (Q head).** Instead of crediting every answer with its ONE
    game's reward, learn across all games which option in which state leads to a better outcome, and take the advantage
    from that model — the way the within-group regression found the real effects that per-answer GRPO never saw.
    - Head: `strat_q_hidden`/`strat_q_head` on the SAME option hidden states `strategic_logits(with_hidden=True)`
      already computes for the policy logits (student view; d_model -> 256 -> 1 with GELU, ~0.26M on the 200m; the last
      layer is zero-initialised, so older checkpoints load with Q = 0 = no advantage anywhere). No extra forward pass.
    - Target: only the chosen option of each answer is observed — every JOLT answer record carries "qtarget", its
      game's reward centred within its role group (R_k - R_mean, hero log2 units, undivided); the regression loss
      (train_strategy_net `--jolt-q-weight W`) fits Q(s, a_chosen) on qtarget / `--jolt-q-scale` (6 =
      HERO_LOG2_RANGE). Each target is as noisy as before (luck 0.77); the gain comes from pooling over all answers of
      the window.
    - Advantage for the policy update (OFF by default): A(s, a) = Q(s, a) - sum_a' pi(a'|s) Q(s, a'), detached, E under
      the record's own role's policy. Switched on with `--jolt-q-adv` (manual) or after `--jolt-q-after N` steps of the
      run; `--jolt-q-roles both|student` (default both) keeps the teacher's outcome term on its game advantage instead.
      Collector epsilon answers never get a Q push (off-policy).
      Units: Q predicts qtarget / q_scale, so A_Q is multiplied by q_scale / `--jolt-q-norm` (default 1.07 = the
      jolt2 group spread 0.77 + eps 0.3) to be in the game advantage's units; without it A_Q was ~100x smaller and
      the KL leashes would have silenced the outcome terms (found in review, 2026-10-27).
    - jolt3 (2026-10-27 19:25, from jolt2_e4, Q head trained, its advantage off): after ~7 h Q's held-out MSE == the
      group-mean baseline, corr -0.08..+0.08 on 300 answers. Expected: a single answer's target is luck (sd ~0.1 in
      qtarget/6 units) against effects ~0.003-0.008, so even a perfect Q explains ~0.25% of it (corr ~0.05) — MSE vs
      baseline can never decide the switch. Now `--jolt-q-val N`: a FIXED held-out set (seed % 10 == 0) with an equal
      quota per (kind, deviating from the built-in answer or not) — held-out data had army 190 deviations / 8207
      built-in, build 14459 / 15581, hire 2017 / 3379, target 9984 / 26255 (115 groups) — and `jolt.q_effects`: per
      kind Q's PAIRED estimate Q(s, chosen) - Q(s, built-in) over the deviating answers vs the realised gap (deviating
      minus built-in targets, seed-cluster 95% CI) and their correlation. With 1000 per cell the realised gap's SE is
      ~0.003: build (+0.028/6 = +0.005 in the v2 regression) is borderline, army (190 deviations) cannot be resolved.
    - Warm-up + report: with the head on, every report prints `Q {mse, baseline, corr, per kind {dev_q, dev_target,
      n_dev}}` on the held-out answers (jolt.q_metrics): mse of Q(s, a_chosen) vs the realised centred rewards,
      `baseline` = the group-mean predictor (0) — switch the advantage to Q only once mse < baseline on held-out data;
      corr of Q with the targets; per kind the mean over the answers deviating from the built-in AI's minus its own
      answers, of Q and of the realised target — does Q rank the deviations in the direction of the v2 regression
      (army < 100% negative, explicit building positive)? The training does not check this itself (2026-10-27: judge by
      hand, as always).
    - Risk (kept from the plan): Q can learn spurious state-option associations (the short-horizon value did:
      2026-10-21); keep the KL/anchor leashes and judge only by paired real games.
    - Not trained yet: needs a restart from a jolt2 epoch checkpoint with `--jolt-q-weight` (e.g. 1) and the advantage
      switched on later, plus collectors running `--kind-temperature`/`--kind-epsilon` (idea a) so rare options get
      Q samples.
  - **Where else the strategic signal can come from (ideas, 2026-10-28; 2-4 implemented the same day, 1 remains).**
    The common finding: one
    strategic answer is worth ~0.005 (qtarget/6 units; ~0.02-0.05 hero units), ~20x below the luck of a game (0.77),
    and independent deviations do not add up. The only gains in real games came from PLANS, which push dozens of
    decisions the same way for the whole game.
    1. **Explore with policies, not answers (the main idea).** Per game sample a persistent "style" and keep it for the
       whole game — e.g. army budget 80% / 100%, build less / more, one hero fewer / more, a bias on an option feature
       per query kind — instead of independent per-answer deviations. The effect accumulates over the 30-95 answers it
       touches while the luck stays the same, so the signal per game grows by about that factor (why plan rules were
       visible in games and single answers never were). Learning: (a) GRPO / evolution strategies over the style
       parameters, the group = games of one seed with different styles; or (b) the style as an input token of the net,
       the winning styles distilled into its policy. Open design questions: the style space (a few interpretable knobs
       per kind vs a random bias vector on option features), how many styles per group (8 games per seed today), and
       how to keep the KL/anchor leashes meaningful while a style is active.
    2. **How much of the reward noise is the final duel's own randomness** (implemented: `rl/duel_noise.py`): built-in
       games (the collectors' plan, rng streams), every game's label recomputed on --sets different duel-seed sets —
       the game itself is not replayed (duels cost ~0). Result (2kings 30d, 24 games, 8 sets, hero label): the duel's
       own sd of ONE measurement is 0.04 in hero log2 units — 0.2% of the within-group variance 0.77^2; final_label
       (the value data's): 0.14, 3.3%; per-game medians 0.02 / 0. 5 of 24 games have fixed labels (won/lost/clipped).
       More duel seeds change nothing: the spread is the GAME's (a different answer reshuffles its whole RNG stream),
       which the signal measurement of 2026-10-27 already said. The 5-duel-seed default stays.
       Battlefi 30d (the JOLT map; 24 games, 8 sets, hero label, `rl/data/duel_noise_battlefi.jsonl`, 95 s on the
       laptop): the same — duel sd of one measurement 0.041 (per-game median 0.040, about half the bisection's
       resolution 0.094), 0.3% of the within-group variance; no game with a fixed label; between-game sd 0.85.
    3. **Independent replays at a deviation point** (implemented: `strategy_game_grpo.py deviations`): per game, for
       sampled answers that deviate from the built-in AI's, the PAIRED experiment — sampled answer vs built-in at that
       query, both replayed under `--salts` lucks (salt 0 plain, FHEROES2_RESEED from the day after; everything else
       answered by the same sampled policy: the replay branches get SampleBranch(forced={n: choice}) and share the
       base game's rng stream, so its sampled answers are reproduced exactly) — per salt the hero/army parts against
       the same-salt baseline (strategy_games.hero_state / hero_components); the paired difference removes that salt's
       luck, so a deviation's effect becomes measurable at all. Writes pg-format rows (two scored options: the
       deviation and the built-in answer, keyed by the FULL view's indexes) for
       `train_strategy_net pg --data <out> --min-z 2` (--min-z now also filters pg records: keep only records with a
       per-luck gap above z standard errors). Clean but expensive (2 x salts full-game replays per deviation); not run
       yet (the oracle headroom test found real per-query effects in only 8%).
       Review fixes (2026-10-28): the replays used `args.color` (absent: AttributeError at the first deviation; now the
       game's color is passed and stored per row); `--rest greedy` (default): AFTER the deviation both replays answer
       with the policy's most probable option (`SampleBranch(greedy_after=n)`) — with sampled answers the draws landed on
       other queries once the games diverged, so the replays differed by dozens of random answers, not by one.
    4. **Intermediate events as reward — implemented as an AUXILIARY term only** (idea 4): `collect` stores per game
       the per-day "aux" trajectory of our color (cumulative hero-vs-hero battles won/lost "w"/"l" from the game's AI
       log — a hero on both sides, as real_hero_battles; fights against neutral monsters / hero-less garrisons go to
       "mw"/"ml", weight key `monsters`, off by default: the first version counted them as hero battles; own
       castles and the strongest hero's level from the turn contexts); `train_strategy_net --game-grpo-aux-weight W
       [--game-grpo-aux battles=1,castles=0.5,level=0.25]` turns it into a per-day GAE advantage (aux_advantages:
       centred per day like the critic's values, terminal = the centred final score, normalized by its pooled std +
       eps) and ADDS it to the game advantage — on the --game-grpo path and the JOLT one alike (jolt.game_records
       centres it within the role); epsilon answers stay 0. The records keep one "adv" (baked at refresh: a weight
       change takes effect at the next report, no separate key). Never the main reward (the short-horizon hoarding,
       2026-10-19); not trained yet.
  - **Games to the end (user request 2026-10-28).** Built-in games with per-turn streams: 2kings ends after 33-70 days
    (8 seeds, ~1 s of engine each), Battlefi after 164 / 292 days (2 seeds, 96 / 155 s). With the 200m net in the
    collectors 2kings to the end takes ~70 s per group of 8 games (one core), Battlefi would take ~40 min. So jolt4 =
    2kings up to day 150 (`logs/jolt4s_collect.sh`, tmux `jolt4s`, `rl/data/jolt4/games_2k_c*.jsonl`, seeds 40101+,
    colors Blue,Green, plan + champion_min_players=3): the reward of a finished game is -equivalent_of = +-6 — the game
    outcome, no code change; groups are mostly mixed (first ones: 8/8 lost, 2 won / 6 lost). The two Battlefi strategic
    collectors of jolt3 were replaced; the battle collectors stay. The training restarts with the jolt4 files after its
    epoch 1 (`logs/jolt3_chain.sh` -> `logs/jolt3c.sh`, log `logs/jolt3_train3.log`, the epoch kept as jolt3b_e1).
    Pitfall for the Q advantage: `--jolt-q-norm` 1.07 is the Battlefi group spread; 2kings groups spread ~5 (+-6 rewards),
    so switch it to ~5.5 there before `--jolt-q-adv`.
  - **2kings to the end: the net won only ~25% — and explicit built-in answers did too (found 2026-10-30).** Control
    (`rl/data/ctl2k`, 2kings to the end, seeds 1-40 x Blue/Green, plan + champion_min_players=3, built-in battles):
    built-in answers 40/80 won (the plan equals the built-in AI there: 80/80 identical games); the jolt3 net with
    GREEDY answers (`rl/data/eval2k`): student 28 won / 50 lost / 2 open, teacher 24 / 55 / 1 — and
    `--strategy explicit` (`strategy_net.ExplicitBuiltinPolicy`: no net, every query answered EXPLICITLY with the
    built-in option of the view; model path `kinds=...` limits the kinds) 21 / 59 in both views. Per kind: explicit
    targets, hires and army budgets replay the built-in game exactly (80/80), explicit BUILDING diverged (21 / 59).
    Cause: the build probe (`AI::setBuildProbe`, the hint `bi`) cannot see the boat purchase of CastleDevelopment —
    on a water map it names a building the real development no longer affords after buying a boat (seed 3: probe
    captain's quarters, real: boat + nothing) or nothing where the real one builds (seed 2: probe nothing, real: moat).
    The 322/322 check of 2026-10-26 had no such case. Fix (`ai_planner_castle.cpp` CastleTurn): an agent answer equal to
    the hint (`chosen == builtinPick`, nothing included) runs the real built-in development, exactly as a skip; other
    answers are applied as before. After it: explicit built-in answers 40/80, 80/80 identical games; test
    `test_strategic_layer_protocol.py::test_explicit_answers_equal_to_the_build_hint_replay_the_builtin_game_on_a_water_map`.
    The hint itself can still be off on water maps (the teacher's anchor and the student's "built-in" metric use it).
    Every JOLT 2kings group collected before the fix (`rl/data/jolt4`) played the broken explicit build path.
  - jolt5 (2026-10-30 .. 11-02, from jolt3_e8 on the fixed engine, strategy only from new 2kings full games): the teacher
    plays at the built-in level (2kings wins 41-58% per model version, ~50% overall), the student does not follow
    (21-37%, no trend; battle KL(student||teacher) ~3 throughout). Greedy-student check on fresh seeds
    (`logs/eval2k_big.sh`, 300 pairs per arm, built-in battles): jolt3_e8 ~28% won, jolt5_e10 ~25% (built-in 50%).
    jolt6 (2026-11-02): the same run continued from jolt5's last save with beta_S 1 (was 0.1), new battle pass, group-8
    strategic groups (`logs/jolt6.sh`, `logs/jolt6_collect.sh`).
  - **Greedy-student checks, all on the SAME 300 pairs** (`rl/data/eval2k_big`, 2kings to the end, seeds 60101-60250 x
    Blue/Green, built-in battles, control = built-in 150/300): jolt3_e8 84 (28%), jolt5_e10 73 (24%), jolt5 after 13
    epochs 111 (37%), jolt6 snapshot 2026-11-03 122 (41%), jolt6_e10 123 (41%). Paired: jolt6_e10 - jolt5 +4 pp
    [-3, +11], jolt6_e10 - snapshot +0.3 pp [-7, +8] — the student rose from ~25% to ~40% (between jolt5 e10 and e13
    and in jolt6's first day) and then stalled, ~10 pp below the teacher / the built-in AI.
  - **Where the student leaves the built-in answer (2026-11-04).** jolt6 collector games (~7350 per role, 919 groups,
    eps answers excluded; `/tmp/dev_analysis.py`-style per-kind counts with `builtin_option` in the student view):
    teacher target 0.0% / build 1.3% / hire 0.2% / army 0%; student target 32% / build 40% (mostly where the built-in AI
    builds: "nothing" or another building) / hire 47% (mostly "hire nobody") / army 0%. Within-group regression of the
    win on the student's deviation RATES with log(answers) as covariate (per +10 pp of deviations, seed-cluster 95% CI):
    build **-1.5 pp [-2.5, -0.6]**, target -0.8 [-1.9, +0.3], hire **+1.7 [+1.1, +2.3]** (raw: hire-deviation quartiles
    win 21% / 39% / 47% / 47%). Counts instead of rates mislead (longer games have more answers AND more wins).
    The GREEDY student (jolt6, 1000 sampled student queries, argmax vs built-in): target 30%, build 27% (69 of 84 where
    the built-in AI builds: 47 "nothing", 37 another building), hire 30% (32 another hero, 22 nobody), army 0% — the
    collectors' T=2 inflated build/hire; the greedy hire deviations are mostly ANOTHER hero, whose effect the regression
    does not separate. Pitfall: a 1-core analysis next to a nice-10 collector got 12% CPU — pause the collector.
  - **Plan (2026-11-04, user request; steps 1-2 done 2026-11-04, step 3 next on the server):**
    1. Rule check without the net (DONE, laptop, ~13 min: `rl/data/eval3_rules`, the eval2k_big setup: 2kings to the end
       = --days 150, seeds 60101-60250 x Blue/Green = 300 pairs, plan `champion=1,split_singles=1,max_heroes=3,
       champion_min_players=3` (= the built-in AI on 2kings, ctl2k: 80/80 identical games), built-in battles, control
       150/300): `max_heroes=1` (hire nobody beyond the first hero) **125/300 = 41.7%**, seed-cluster 95% CI
       [36.3, 46.7] — clearly WORSE (more army, d_str +1517 [799, 2253], but d_heroes -1.0, d_outcome -0.15: one big
       army loses the map); `max_heroes=2` **152/300 = 50.7%**, CI [45.7, 55.3] — a tie with the built-in AI. VERDICT
       per the plan: no rule candidate -> the student's HIRING stays alone (no hire leash change: hire deviations were
       +1.7 pp per +10 pp in the regression and the pure no-hire rule loses).
    2. Per-kind KL weight (DONE): `jolt.strategic_loss(..., beta_s_kind={"build": 3})` — the STUDENT's KL leash per
       query kind (a row-wise weight on the student KL; the teacher's beta_T, the anchors and the outcome terms
       unchanged); CLI `train_strategy_net --jolt-beta-s-kind build=3` (kinds not listed keep --jolt-beta-s; parsed like
       the per-kind temperatures). Test: the build query's KL term triples, target/hire do not change, an empty dict ==
       the plain beta_s (test_jolt.test_per_kind_beta_s_tightens_only_that_kind; the mixed-batch mean keeps a 1e-4 rel
       tolerance — padding changes the last float bits).
    3. Restart (DONE, server, 2026-11-04 17:51): jolt7 = jolt6 from its last save (unified_200m_jolt6.pt, 15:36, e11+;
       seeded to unified_200m_jolt7.pt with a copy so the collectors start at once — the training overwrites it at the
       first save), ONLY `--jolt-beta-s-kind build=3` added (beta_S stays 1; everything else = jolt6.sh). tmux jolt7
       (`logs/jolt7.sh`, cores 0-3, log `logs/jolt7_train.log`); the collectors (tmux jolt7c, `logs/jolt7_collect.sh`,
       cores 4-7) re-pointed to jolt7.pt: strategy = 2kings to the end, group 8, NEW seeds 55101-56000 / 56101-57000,
       per-kind exploration unchanged; battles = a new pass over the v4 setups (seeds 25/26) — new files
       `rl/data/jolt7/` (the training reads jolt5+jolt6+jolt7; --jolt-keep windows keep the newest). jolt6's second
       battle pass (jolt6b, started 15:24) was superseded and stopped. IN_USE.txt updated. 2026-11-05 05:05 (not this
       session): jolt7/jolt7c were killed and recreated (the server is up 90 days — a manual restart); the training
       began again FROM jolt6's last save (the script's fixed --model), so the ~11 h of jolt7 steps from Nov 4 evening
       are lost (no epoch had been saved yet); the collectors re-ran seeds 55101+/56101+ in append mode -> 22 + 20
       duplicated seed groups in the jolt7 files (~0.6% of the data, harmless; NOT rewritten — the training tracks the
       files by byte offset). Pitfall repeated: a
       collector pointed at a NOT-YET-EXISTING output model dies at once (NetStrategyPolicy load raises) — seed the
       file first, as jolt5->jolt6 did.
    4. Watch (reports every 2 h): the student's build agreement with the built-in answer should rise (greedy ~73% now);
       the student's collector wins per model version and role.
    5. Decision (DONE 2026-11-06, REJECT): the eval ran from the server cron (05:00 UTC, `logs/jolt7_eval300.sh` +
       `logs/jolt7_verdict.py`; its glob had a typo `planner_j7*` vs the real `plannerj7*` — fixed, verdict recomputed
       by hand) on the eval2k_big setup at jolt7 e4: **jolt7 109/300 = 36.3%**, jolt6_e10 123/300 = 41.0%, built-in
       150/300 = 50%; paired jolt7 - jolt6_e10 **-0.047, seed-cluster 95% CI [-0.095, +0.000]** -> REJECT. The student
       DID follow the teacher more (student_builtin 0.70-0.76 vs jolt6's 0.70-0.74, strategic KL ~10) and the gate
       held 49-50% — but the games got WORSE, not better. Second lesson of the kind: a within-group regression (build
       deviations -1.5 pp per +10 pp) did not transfer to the INTERVENTION of pinning that kind — like every
       observational finding in this project so far. jolt7 (training + collectors) stopped 2026-11-06 11:24 UTC
       (checkpoints e1..e6 + IN_USE mark, deletable); jolt6's e11 save remains the best student (41%).
       Server crontab entry for the eval removed (one-shot done).
       Next (user to choose; the leash direction looks exhausted): hero targets are the last big deviation pool
       (30-32% greedy), but their regression sign was ~0 [-1.9, +0.3] and the build lesson says a leash on it is
       unlikely to help; idea 1 (styles/persistent per-game exploration, 2026-10-28) remains the only un-tried
       branch of the 2026-10-28 list, and PLANS remain the only thing that ever gained in real games.
  - **grpo1 (user decision 2026-11-06: "switch to GRPO with the best student, longer games, against the plan"; started
    2026-11-06 12:02 UTC).** Whole-game GRPO again (no JOLT terms), from the measured-best student
    unified_200m_jolt6_e10.pt (123/300 = 41%), out `rl/models/unified_200m_grpo1.pt` (seeded with a copy of the start
    so the collectors begin at once — the jolt7 lesson). LONG games: Battlefi to the end (`--days 300`; games last
    164-292 days; ~600 answers per 30-day game -> thousands per full game). AGAINST THE PLAN: the collector passes the
    plan WITHOUT a color prefix and `AIPlan::value` then matches EVERY player (`plan().color` empty; ai_plan.cpp) — the
    rivals are plan-armed champions, and our color keeps the plan exactly like the eval arms (net answers on top of it).
    The games are played in the STUDENT view (`strategy_game_grpo collect --view student`, new flag — the student is
    what plays the real games; with --jolt the per-role views apply and a non-full --view is an error). Group 8,
    per-kind exploration as in the jolt collectors (T build=2,army=2 + eps 0.05), Battlefi seeds 57101+ / 58101+ x
    Blue,Green,Red, `rl/data/grpo1/games_bf_c{1,2}.jsonl`. Training (tmux grpo1, `logs/grpo1.sh`, cores 0-3): mode sft
    --sft-every 0, --game-grpo both files (batch 16, per-answer T, KL leash 0.02 to the start), the battle policy held
    by the grpo3 DISTILLATION anchor (expert.jsonl.gz + az_battle_grpo3_v4b.pt; strategic-only training degraded the
    battle before), --epoch-by jolt --jolt-epoch-steps 200, reports every 2 h, game checks every 3rd (student view,
    Battlefi 30d, the eval1 plan). Collectors (tmux grpo1c, `logs/grpo1_collect.sh`, cores 4-5). Smoke (30d group):
    84 s per group of 8, rewards spread sd 0.32 around -3.0 (the reference is the rival CHAMPION — strong), full-length
    groups took ~3.5-6 h each (NOT the estimated 10-40 min) — ~2 groups/hour on the two cores, ~9-12k answers per
    group. 2026-11-07 status: e9, 44 groups / ~200k answers in train, gate 50%, game-checks (12 pairs each, e3..e6)
    duel/hero diffs noise around 0.
  - **Calibration: on FULL Battlefi nobody at the Blue/Green/Red spawns wins (2026-11-07, `rl/data/grpo1_ctl`).**
    Built-in + champion plan, 300 days, 90 pairs (seeds 61001-61030 x Blue/Green/Red): our color won **0/90**
    (85 lost, 5 open at the day-300 cap), by day ~260 some other color holds ~28 castles (Orange in the traces). So the
    collector's 0 wins in 208 student games (26 groups) is the ENVIRONMENT, not a student regression: GRPO's within-group
    centering works on the relative survival signal (reward spreads sd 0.5-4.9). Second finding from the same pairs: the
    plan-armed color LOSES to five plain built-ins over 300 days (better 4 / equal 74 / worse 12, d_outcome -0.1, d_k
    -1.04, d_str -38853*, sign test p 0.077) — the champion plan's +0.12 duel gain was a 30-DAY phenomenon; on full
    games it flips borderline-negative. ctl_b (seeds 61031-61060) was launched to confirm and is running (twice failed
    to start: a &-branch without cd, then cwd=HOME without the game data; tmux from the repo root works).
  - **Map survey (overnight 2026-11-07/08, `rl/data/map_probe.txt`): 612 maps, 476 load and emit events; by players:
    2p 73, 3p 50, 4p 110, 5p 59, 6p 183.** The 4-player calibrations (`rl/data/map_calib/`, built-in + plan, full
    games, 20 seeds x 4 colors; the calibration loop split names with spaces — "04Chateau du Dragon" produced the junk
    "du"/"Dragon.mp2" rows, ignore them): **2_on_2.mp2 won 35/80 (control 36), 4manwar.mp2 40/80 (control 40)** —
    living outcomes at healthy parity; Arena remains 30/120. The grpo1 collectors were switched to Arena on
    2026-11-07 evening (same out files, the training picked the new groups up): by the morning of 2026-11-08 — 79
    Arena groups / 632 games, OUR WINS 109 (17.2% of games; the student wins while the built-in baseline is 25%),
    mean group reward sd 3.54, greedy share 85%, e12, gate 50%, 123 groups / 264k answers in train.
  - **Collector rotation + full 4p calibration (user decision 2026-11-08, items б/в).** (б) `logs/grpo1_collect.sh`
    rotates the two collectors over the balanced 4-player maps: Arena (continuing 62137+/64141+ — a restart from the
    range start would duplicate groups) -> 2_on_2.mp2 (65101+/65301+) -> 4manwar.mp2 (66101+/66301+), all B,G,R,Y,
    same out files. (в) `logs/calib4p.sh` (tmux calib4p, core 7; the survey's own 10-map queue still runs on core 6)
    calibrates every remaining 4-player map (110 total, while-read for the names with spaces — the first run's junk
    "du"/"Dragon.mp2" rows deleted): built-in + plan, 12 seeds x 4 colors, day-300 cap, skip-existing; at the end it
    rewrites rl/data/map_probe_summary.txt with per-map win shares sorted (0.2-0.8 flagged "balanced"). The morning's
    early rows already show living outcomes on the new maps (a student spawn with k5/str31k).
  - **First learning-curve point, night 2026-11-09 (user decision; tmux eval2on2, core 6).** The greedy student e20
    on the 2_on_2 calibration seeds (70101-70125 x B,G,R,Y = 100 pairs, the same setup as the built-in arm) —
    `rl/data/eval_2on2/`. Context for the verdict: the 2026-11-08/09 collector slice — student wins vs the plan-armed
    rivals are 2_on_2 28.8% (built-in base 44%; the map is very deterministic: 149 of 292 groups with sd 0, the
    outcome tied to the spawn color), Arena 19.8% (base 25%; 20.7% -> 18.9% between halves), and the greedy share on
    2_on_2 dropped to 59-77% — no upward trend yet after ~1 day of Arena + half a day of 2_on_2 collection (e20,
    602 groups / 587k answers in train, gate 50%).
  - **Eval verdict + disk incident (2026-11-09..12).** The night eval e20 on the 2_on_2 calibration pairs: the
    student won **31-36/100 vs the built-in arm's 46/100** (better 16 / equal 44 / worse 40, sign test p 0.0018,
    d_str -1927*) — significantly BELOW the base. Follow-up evals by the other session: g1110 34%, g1112 36%,
    jolt6e10 36% — the curve is FLAT around ~34-36% (base 46%) from e20 through e38 / 1161 groups / ~1M answers:
    whole-game GRPO in this setup does not close the ~10 pp gap to the plan-armed built-in so far. The other
    session also improved the collectors: round-robin over ALL 14 calibrated maps with 30-70% control share
    (1 seed per map per pass, ~1 h per pass). calib4p: 65/110. **Disk incident:** the volume hit 100% and the
    grpo1 training CRASHED on a checkpoint save (e39 died mid-write; e38 and the main .pt are intact, torch.load
    OK). Cleanup per the IN_USE policy: 67 superseded epoch checkpoints deleted (55 GB freed, 100% -> 71%);
    the training restarted from its own e38 as grpo1b (tmux grpo1, `logs/grpo1b.sh`/`grpo1b_train.log`; the KL
    leash re-anchors to e38). Collectors and calib4p were unaffected.
  - **GRPO improvement plan (user decision 2026-11-12; the flat-curve diagnosis: game-level credit at ~150:1
    per-answer SNR, half the groups degenerate on deterministic maps, a stale accumulating buffer, the leash
    drifting with restarts).**
    1. `--game-grpo-keep-games N` — train only on the newest N groups (dedup by group key, newest wins): the
       cheapest discriminator — if the curve moves on fresh groups, the stale buffer was the problem.
    2. Critic + GAE lambda 0.5 (measured 2-5x narrower intervals on the v2 groups, 2026-10-24): a `value-data`
       subcommand converts collect files into strategy_value trajectories (the collector reward as the "hero"
       label / 6); the value head is re-trained on them as a FROZEN critic (unified_200m_grpo1_critic.pt); a
       `values` pass over the grpo1 files; then the actor restarts with --game-grpo-values + --game-grpo-lambda
       0.5 + --game-grpo-keep-games 300 + --short-ref unified_200m_jolt6_e10.pt (the anchor stops drifting with
       restarts). Judge on the SAME 100 pairs of 2_on_2 (baseline: e20-e38 flat 31-36% vs 46%).
    3. `--group-screen S` in collect: a group whose first 3 rewards have a spread < S is deterministic — the
       sampled answers cannot change its outcome (half of the 2_on_2 groups were sd 0); the remaining games of
       the seed are skipped. Takes effect at the next collector restart (the round-robin script is shared).
- **Imitation per map (2026-11-10, user question "train on more maps?").** Built-in games (every query answered with
  the built-in option, = the built-in game), 60 days, seeds 7001-7003, the student view's argmax vs the built-in answer
  (`/tmp/imitation_maps.py` on the server, `rl/data/imit_maps*.jsonl`). grpo1 (snapshot 2026-11-10): target 0.72-0.77 on
  trained AND unseen maps alike (2kings/2_on_2/Arena vs ArabianN/BloodBea; 4warlord 0.60), army 0.94-1.00, hire 0.56-0.75
  where queries are frequent; **build 0.13-0.22 on every map**. jolt6_e10 on the same games: build 0.57-0.69, target
  0.62-0.71. No sign of a map-generalization gap; whole-game GRPO moved the student's building far off the built-in
  answers everywhere (the v2 regression liked "build nothing"; the jolt7 lesson says such shifts did not help in games).
- **grpo1 builds MORE, not less (2026-11-10).** Build answers of the grpo1 student (snapshot 11-10) in built-in games
  (2kings/2_on_2/ArabianN, 3 seeds, 60 days): where the built-in AI builds nothing the student builds something in
  93-96% (1060 of 1130); where it builds, the same building 38-51%, another one the rest; "nothing" picked 4 times in
  1770. Paired 2_on_2 games on the eval_2on2 pairs (70101-70125 x 4 colors, built-in 46/100 wins): jolt6_e10 34,
  grpo1 e20 36, grpo1 11-10 31; grpo1 11-10 - jolt6_e10 -0.03 [-0.16, +0.10], e20 - jolt6_e10 +0.02 [-0.07, +0.12]
  (seed-cluster CIs). Two days of grpo1 have not moved the student's wins; it is still ~12 pp below the built-in AI.
- **grpo1 collector rotation v3 (2026-11-10, user decision "diversify the training and give it more time").** v2
  spent ~a day per 200-seed map segment (still on 4manwar, map 2 of 5, after 1.5 days). v3 (`logs/grpo1_collect.sh`,
  v2 kept as `logs/grpo1_collect_v2.sh`) cycles round-robin over ALL 14 calibrated 4-player maps with a control win
  share of 30-70% (julie2, 4manwar, Lords of Magic, Grand Voyage, Garonisl, DynDuo, doubleduel, Magicians battle,
  2_on_2, hodgepod, Big X, DesertRose, hunted, FourTriangles; colors per map from rl/data/map_calib), ONE seed per map
  per collector per pass (4 color groups), seeds 80000 + 1000 x map index + 2 x pass + collector. Same out files,
  training untouched. Pitfall: `pkill -f "strategy_game_grpo.py collect"` inside an ssh command matches that ssh's own
  bash command line and kills the session — kill by tmux session / pid instead.
- **Hung games (2026-11-12).** A calibration game on Mazeworl.mp2 (seeds 70301-70312) spun at 100% CPU for 2.6 days
  and blocked calib4p at 56/110 maps; `play_vs_builtin` has no per-game wall-clock limit. The engine ignored SIGTERM,
  `kill -9` on the engine pid freed it (play_vs_builtin went on with the next map). Check `ps -o etime` of engines
  when a long job stops producing rows. grpo1 status the same day: 168 rotation-v3 groups, student wins 23% in the
  collectors with no trend (thirds 21/25/23%), e37, gate 49%; paired eval 2_on_2 + unseen ArabianN started
  (tmux eval1112, `logs/eval_1112.sh`).
- **Unseen-map eval (2026-11-12/13, user request; `logs/eval_1112*.sh`, 100 pairs per map, seeds 70101-70125 x 4
  colors, greedy student, built-in battles).** Wins (control = built-in + plan): 2_on_2 (trained) control 46, jolt6_e10
  34, grpo1 11-12 34 (diff 0.00 [-0.09, +0.09]); ArabianN (unseen) control 75, jolt6_e10 66, grpo1 74 (**+0.08 [+0.02,
  +0.15]**); Explorat (unseen) control 26, jolt6_e10 17, grpo1 **1** (-0.16 [-0.21, -0.10]; 86 lost, 13 open). Mixed:
  grpo1 closed the gap on ArabianN, collapsed on Explorat, did nothing on 2_on_2 — no general gain; the student stays
  below the built-in AI on every map.
- **Critic timing (user decision 2026-11-13 17:00 server time):** the grpo1 critic (tmux grpo1crit, `--epochs 300`, no
  stop rule, ~3.5 h per 100-step epoch) gets 2-3 more epochs (through epoch 7-8, ~03:00-07:00 on 2026-11-14) before
  plan steps 2 (values pass) and the grpo2 actor restart. Held-out value MSE so far: e4 0.643 (best, saved as
  `unified_200m_grpo1_critic_best.pt`), e5 mid-epoch 0.649 / 0.779 — use `_best`, not the last save. Same day: 12
  superseded model files deleted with the user's approval (eval/diag snapshots, jolt2/jolt3/jolt7/joint17/joint21),
  data dirs kept; disk 75% -> 70%.
- **Critic, 2026-11-14 05:30 server time:** held-out value MSE e5 0.694, e6 0.612, **e7 0.601** (best, `_best`), still
  falling slowly; user decision: one more day of critic training (to ~2026-11-15 05:00, ~epoch 14-15) before the values
  pass and the grpo2 restart. grpo1b at e9, gate 49%.
- **grpo2 chain (user decision 2026-11-15 "after this epoch"; tmux grpo2chain, `logs/grpo2_chain.sh`, log
  `logs/grpo2_chain.log`).** Critic MSE e10 0.557, e11 0.531, **e12 0.482** (best), e13 0.538. Flaw found in the plan:
  `--game-grpo-values` were loaded ONCE at the start, and with --game-grpo-keep-games 300 the window is all new groups
  within ~a day — they had no values, so the critic would have dropped out. Fixed: `values --follow S --min-seed N`
  keeps valuing the collectors' new groups (offset-based, complete lines only); `train_strategy_net` re-reads the values
  files at every refresh (`strategy_game_grpo.read_new_values`) and, with `--game-grpo-values-min-seed N`, skips groups
  below N and STOPS reading a file at a group whose values are not written yet (picked up at the next refresh). Chain:
  critic epoch 14 -> critic stopped, `_best` frozen as `unified_200m_grpo1_critic_final.pt` -> grpo1b's next save, grpo1b
  stopped -> values catch-up over the 365+ rotation-v3 groups (seed >= 80000, ~300k day states, fp32, 6 cores 0-3,6,7;
  estimate 8-15 h) -> `unified_200m_grpo2.pt` = grpo1b's last save, `unified_200m_grpo1.pt` replaced by a SYMLINK to it
  (the collectors keep their path and follow grpo2) -> tmux grpo2v (values follower, cores 6-7) + tmux grpo2
  (`logs/grpo2.sh` = grpo1b + `--game-grpo-values rl/data/grpo1/values_critic.jsonl --game-grpo-lambda 0.5
  --game-grpo-values-min-seed 80000`, log `logs/grpo2_train.log`). Judge on the 2_on_2 / ArabianN / Explorat pairs.
  The catch-up took ~27 h (386 groups, 600-1600 day states each), grpo2 started 2026-11-16 09:46; the follower
  values ~3.9 groups/h, a bit below the collectors' ~4.7 (groups only wait longer).
- **grpo2 verdict (2026-11-18, e10, `logs/eval_1118.sh`, the eval_1112 pairs, greedy student, built-in battles).**
  Wins of 100: 2_on_2 control 46 / jolt6_e10 34 / grpo1 34 / **grpo2 29**; ArabianN 75 / 66 / 74 / **65**; Explorat
  26 / 17 / 1 / **19**. Paired (seed-cluster 95% CIs): grpo2 - control -0.17 [-0.24, -0.10], -0.10 [-0.16, -0.04],
  -0.07 [-0.12, -0.02]; grpo2 - jolt6_e10 -0.05 [-0.15, +0.05], -0.01 [-0.10, +0.08], +0.02 [-0.04, +0.08]; grpo2 -
  grpo1 -0.05, -0.09 [-0.17, -0.01], +0.18 [+0.11, +0.24]. The critic run went back to the jolt6_e10 level on every map
  (grpo1's Explorat collapse gone, its ArabianN gain gone too) and stays below the built-in AI everywhere. Its
  training reports said 0.98 agreement with the built-in answers (300 validation queries) while the games lose 7-17
  pp: that validation set does not measure the deviations that cost the games.
- **Where grpo2 loses on 2_on_2 (2026-11-18/19, user choice; `logs/diag_1118.sh`, `rl/data/diag_2on2`).** Same 100 pairs,
  `play_vs_builtin --strategy-trace` (one line per answered query: pick, built-in option, probabilities; `tr` replays
  the eval exactly) and `--strategy-builtin-kinds K` (kind K answered with the built-in option, the rest by the net).
  Wins of 100 (control 46): tr 29, target built-in 31 (+0.02 [-0.06, +0.09] vs tr), **build built-in 38 (+0.09 [0.00,
  +0.18])**, hire built-in 34 (+0.05 [-0.04, +0.15]), army built-in 29 (== tr: the student never leaves 100%). No single
  kind closes the gap; build + hire + target add up to about it. The greedy student's real-game answers differ from the
  built-in option in **49% of the targets, 75% of the builds, 69% of the hires** (0% army) — while the training report
  said 0.98: `sft_breakdown` scores the SFT validation records in the FULL view (the "built-in decides" build option,
  targets sorted by value), which says nothing about the student view.
- **View bug in whole-game GRPO (found 2026-11-19, fixed).** The grpo1/grpo2 collectors play in the STUDENT view
  (`collect --view student`) and store answer indexes into the student's options, but `train_strategy_net.option_log_probs`
  scored every game-GRPO record in the FULL view: every build answer was pushed onto the option one place earlier (the
  full view puts "let the built-in AI build" first — student "candidate k" was trained as full candidate k-1, the
  student's first candidate as "built-in decides"), targets were shown with the built-in values, and the previous
  answers in the history were decoded the same wrong way. So grpo1/grpo2 never trained the student's own policy on its
  group advantages — it moved only through shared weights (cf. grpo1 building MORE, the flat curves). Fix:
  `option_log_probs` follows each record's "view"; `collect` writes the group's view; `group_records(default_view=...)` /
  `train_strategy_net --game-grpo-view student` for the older groups. The game-GRPO report now adds `argmax == built-in`
  per kind on the held-out answers in their view (`builtin_agreement`). The critic's value data (`value-data`) decoded the
  same groups' history answers in the full view too (not redone). JOLT records were not affected (views per role).
  grpo3 (2026-11-19 07:47, `logs/grpo3.sh`, log `logs/grpo3_train.log`) = grpo2 from its last save + `--game-grpo-view
  student`, out `unified_200m_grpo3.pt`; `unified_200m_grpo1.pt` (the collectors' path) is now a symlink to it.
  Same day: `logs/diag_1119.sh` (build AND hire answered by the built-in AI, the rest by grpo2 e10) on the 2_on_2 pairs.
- **Castle term of the whole-game GRPO reward (2026-11-21, `c4aff8226`).** The diag_1119 verdict (bbh: build+hire
  answered by the built-in AI moves d_str -2206 -> -121 on the 2_on_2 pairs) says the student's build/hire answers
  lose the games, but the hero-only reward cannot see that (the advantages of build answers measure ~0; the critic
  does not predict castle gains). `train_strategy_net --game-grpo-reward-castles K` adds `K * log2(1 + end-of-game
  castles)` to every game's reward BEFORE the group centring (`strategy_game_grpo.game_reward`; bounded and
  diminishing so the won/lost +-6 stays dominant). `collect` stores the end-of-game castle count (game_end "k");
  older groups fall back to the last recorded day's turn_context castles (game_castles). With hero-only critic
  values the castle part arrives with whole-game timing — exact for the within-group centring; collect's
  `--reward-castles` screens on the extended reward (the stored "reward" stays the pure hero part). The same term
  enters the critic labels (`strategy_game_grpo value-data --reward-castles K`; a castle-aware critic trains with
  `--value-scale 10` and the values pass reads `--scale 10`) — deferred until the reward shows signal. grpo3 was
  restarted as **grpo3b** at the e14 boundary (`logs/grpo3b.sh` + watcher `logs/grpo3b_restart.sh`: waits for the
  e14 save, kills the training, relaunches; log `logs/grpo3b_train.log`) with `--game-grpo-reward-castles 1.0`,
  everything else identical (lr 5e-5, KL leash 0.02, keep-epochs; e13 kept for evals). One change at a time.
- **Value states decode the history answers in the trajectory view (2026-11-21, `dd440054c`).** `value_tokens`
  takes the view; `strategy_value.values` reads the trajectory's "view" (`value-data` and `game_day_values` store
  the group's view) — the student-view groups' build answers were decoded as full (BUILTIN shifted them by one) in
  the critic value data and in the values pass; the 2026-11-19 note's "not redone" is closed. The values follower
  was restarted on the new code (already-done groups are skipped; its critic's weights were trained on the shifted
  decode — retrain the critic on regenerated value data before judging its numbers).
- **Trace diagnostics with option descriptors (2026-11-21).** `NetStrategyPolicy._trace` stores "po"/"bo" (the raw
  option descriptors: build `{"b": id}`, NOTHING, BUILTIN) next to the indexes; `logs/diag_build.sh` replays the
  eval_1118 2_on_2 pairs with the grpo3_e13 student (tr) so the analysis can name WHICH buildings the student
  picks instead of the built-in AI. The first launch predated the change and was redone.
- **diag_build result (2026-11-22, 100 games = seeds 70101-70125 x 4 colors, grpo3_e13 student, 12255 queries).**
  The student UNDER-SPENDS: build "nothing" 71% vs the built-in's 35% (build queries deviate 56%, was 75% in the
  grpo2-era diag_1118), hire "nobody" 92% vs 28% (deviate 71%) — top patterns nothing->well x318, nothing->
  leftturret x195, nothing->upgrade3 x166, nothing->dwelling5 x135, nothing->moat x132, nothing->captain x110
  (economy AND siege defense skipped; even the plan's minimal-army secondary hires). Targets deviate 32% (was
  49%), army 0% (never leaves 100%). Deviations are confident (p(pick) 0.63-0.79 vs p(builtin) 0.09-0.17). Every
  build-deviation quartile loses castles to the control (d_k -0.27..-0.45). The castle term of the grpo3b reward
  trains exactly this. `rl/analyze_build_trace.py TRACE PAIRS_JSON` reproduces.
  grpo3b since restart: game-GRPO val improving -0.1018 (start, extended rewards + hero-only critic) -> -0.0631
  (e15) -> -0.0318 (e16); argmax == built-in build 0.50 -> 0.52-0.58, target 0.58 -> 0.65; gate 49-50%; the e16
  12-pair check: joint hero +0.074 (first positive), duel -0.141, army -2514, wins 0/12 (12 pairs = noise).
- **The week of 2026-11-22..28 (runs `logs/grpo3mem.sh`, `logs/grpo3clip.sh`):** grpo3b stopped at e13; grpo3mem
  (history-token day/decision caps + the answer-cache order key, from `unified_200m_grpo3_e10.pt`) ran 5 epochs;
  the PPO clipped-ratio update (`8284b12a6`, uncommitted until 11-28) restarted it as grpo3clip from
  `unified_200m_grpo3mem_e5_before_clip.pt` — 22+ epochs. 100-pair before/after evals (`rl/data/eval_grpo3clip_1127*`,
  before = mem_e5, after = `unified_200m_grpo3clip_1127_eval.pt`, joint battles, `wins.txt` has the paired wins):
  2_on_2 d_str -2787 -> -2359 (fresh controls) and -41 -> +244 (reused controls); ArabianN 32/68 -> 26/74 (worse);
  Explorat before 9/24, d_str -8292, d_k -1.48.
- **eval300_2on2 verdict (2026-11-28, `logs/eval300_2on2.sh`, 300 fresh pairs = seeds 70201-70275 x 4 colors of
  2_on_2, both arms joint battles, `rl/data/eval300_2on2/verdict.txt`).** a = jolt6_e10, b = grpo3clip_1127_eval.
  Army: a -923 [-1623, +24], b **+125 [-1289, +2020]** — the clip student is at ARMY PARITY with the built-in on
  the trained map (a first; b - a +1048 [-572, +2961], not significant). BUT outcomes a -0.347 [-0.433, -0.247],
  b -0.330 [-0.423, -0.237] — BOTH students lose significantly more games than the control, no arm difference;
  castles a -0.530 [-0.647, -0.407], b -0.513 [-0.623, -0.400], b - a +0.017 — the castle deficit is IDENTICAL
  before and after the whole GRPO line: the whole-game-timing castle term has not moved d_k at all. Reading: army
  is solved, the losses come with the missing castles (economy -> late game), and the next lever is day-resolved
  castle credit (the castle-aware critic: value-data --reward-castles 1.0 --value-scale 10, values --scale 10) or
  the build/hire information the query lacks, not more of the same reward.
- **Build-rule diagnosis and query enrichment (2026-11-28, user choice; `b8c38bf8d`, the disk cleanup the same day:
  15 checkpoints + stale grpo1_value_data.jsonl deleted, 11 -> 24 GB free, recorded in IN_USE.txt).**
  `rl/build_rule_diagnosis.py` replicates the built-in castle development (CastleDevelopment: the per-race orders
  with funds multipliers — the savings rule build-only-when-funds-cover-cost-x-priority, the well-on-day-7 rule,
  income/guild-upgrade/defensive branches and the marketplace greedy with the rates of
  fheroes2::getTradeCost) for every collected build query and matches the engine's own dry run `bi`: **95.4%
  exact over 812k queries, built-in "nothing" 100%** (the rates need the kingdom's marketplace count over ALL
  own castles — one castle's mask was the first bug; the residual is the guild branch, whose spellLevel/safetyFactor
  the query lacks). The student's under-building (diag_build: "nothing" 71% vs 35%) is missing information, not a
  bad policy. Enrichment: `requestBuild` sends per candidate `"ord"` (1-based position in the composite built-in
  order, 0 = never considered) and `"prio"` (the funds multiplier), per query `"mkt"` and `"spl"`
  (ai_planner_castle.cpp compositeBuildOrder/annotateBuildOrder: income + race order + guild upgrades + defensive
  x10, first occurrence wins; a defensive-strategy castle walks only the defensive structures at x1).
  `strategy_net.build_priority_features` appends the four columns — build options 58 -> 62 of STRAT_FEATURES 64:
  no token-width change, old checkpoints and old events decode with zeros. Verified: the rebuilt engine emits
  ord=20/prio=2 (strategy_run records), the strategic protocol tests pass. Deployed (user choice "at once"):
  the collectors restarted through their rotation (fresh binary), grpo3clip continues to its epoch boundary and a
  watcher (`logs/grpo3enr_restart.sh`) restarts the chain as **grpo3enr** from `unified_200m_grpo3.pt`
  (`logs/grpo3enr.sh`, log `logs/grpo3enr_train.log`). Gotchas hit: a hand-written echo agent must use a byte-level
  line reader and reply `{"op":"skip"}` (a buffered `for line in sys.stdin` starves the engine into the 60s
  watchdog), and the server build needs `--target fheroes2` without rl_env (no msgfmt in the venv PATH).
- **grpo3enr first verdict (2026-11-30, `logs/dk_check_2on2.sh`, 96 fresh pairs 70301-70324 x 4 colors of 2_on_2
  after epoch 10, joint battles).** SFT build imitation is a flat 1.000 (the enrichment made the rule
  representable), but the games got WORSE: d_k -0.625 (clip -0.513), **d_str -1864 [-2607, -632]** (clip +125,
  parity), outcome -0.354 with sign_test_p 0.019, better/worse 16/39. The enriched GRPO did not convert the
  knowledge into behaviour in ~10 epochs and cost some army. User decision "let it play": no intervention, the
  next same-protocol checkpoint is armed after epoch 20 (`logs/dk_check_e20.sh`, seeds 70401-70424, summary in
  `rl/data/dk_check_enr_e20/dk_summary.txt`, all three points in one line). If e20 does not beat the clip
  baseline, the day-resolved castle credit (the castle-aware critic, value-data --reward-castles 1.0
  --value-scale 10 + values --scale 10) is the prepared next lever — the code has been in place since 11-21.
- Server-local state committed (`9d83a5042`: the running grpo3's full view fix + values follower + diag tooling —
  the laptop's `21e34637c` was a subset of it and was rebased away); git unified across laptop/server via github.
- **Disk cleanup (2026-11-21, user request):** 48 superseded checkpoints (39 GB) + old run data (jolt2-7, mine2/3
  + mine jsonl, game_check_jolt5/grpo1; 16 GB) deleted per the IN_USE protocol, both cleanups recorded in
  `rl/models/IN_USE.txt`; disk 90% -> 60%. grpo3 keeps `--keep-epochs` (~877 MB/epoch): watch again in ~2 weeks.
- `az/` was renamed to `rl/` (user request; the venv moved with it).
- Next (user request 2026-09-28): predictions conditioned on the PREVIOUS steps — history tokens
  before the current state (battle: previous actions of this battle; strategy: previous decisions
  of the player), the reason for the 2048 window. MCTS must pass main line + search path as history.
- Test-suite flakiness under load: the Debug integration run failed 3 fixture setups once
  while a Debug build and the 50m training ran at the same time (60 s protocol watchdog); the
  same suite passes on an idle machine (174/174 Debug and Release). Do not run the suite next to
  a build/training when judging failures.
- `rl/engine_bridge.py` reads replies with a byte-level line assembler and a hard 60s cap
  per reply: the engine can hang mid-line inside the planner, so a plain readline() is not
  enough. All writes are bytes (`text=False`, `bufsize=0`).
- Tests live in `rl/tests/` (pytest, run with `rl/.venv/bin/python -m pytest rl/tests -q`).
  Unit tests use a fake environment; the protocol integration test requires `./fheroes2`
  and is skipped when the binary is missing.
