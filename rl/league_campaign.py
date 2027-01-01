"""Time-limited GRPO sweep over a completed two-generation league archive."""
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from distill_loop import record


GIB = 1024**3
MAPS = ("2kings.mp2", "Painless.mp2")


def trials():
    for batch in range(8):
        for penalty in (False, True):
            for lr in (5e-6, 1e-5):
                yield dict(batch=batch, penalty=penalty, lr=lr, seed=7 + batch // 4,
                           kl=(.02, .1, .02, .02)[batch % 4],
                           clip=.1 if batch % 4 == 2 else .2,
                           castles=.15 if batch % 4 == 3 else 0.,
                           steps=120 if batch < 4 else 200)


def worker(folder):
    from selfplay_league import benchmark, battle, run_step

    job = json.loads((folder/"job.json").read_text())
    parent, setups, model = job["parent"], job["setups"], job["model"]

    def log(event, **fields):
        record(folder, event, **fields)

    if job["test"]:
        gate = job["gate"]
    else:
        c = job["config"]
        log("training", **job)
        run_step(folder, "train", ["rl/train_strategy_net.py", "sft", "--model", parent,
                 "--data", "rl/data/castle_ablation/sft.jsonl", "--sft-every", 0, "--val-max", 32,
                 "--game-grpo", *job["data"], "--game-grpo-batch", 4, "--game-grpo-temperature", 1.2,
                 "--game-grpo-kl", c["kl"], "--game-grpo-clip", c["clip"],
                 "--game-grpo-reward-castles", c["castles"], "--epoch-by", "jolt",
                 "--jolt-epoch-steps", c["steps"], "--epochs", 1, "--threads", 2,
                 "--training-seed", c["seed"], "--lr", c["lr"], "--out", model])
        gate = battle(model, setups, 20, 941101)
        log("battle", **gate)
    results = []
    for i, name in enumerate(MAPS):
        start = job["start"] + i * 100
        result = benchmark(folder/name, parent, model, range(start, start + job["pairs"]), 90, log, name)
        log("match", map=name, **result)
        results.append(result)
    totals = {k:sum(r[k] for r in results) for k in ("wins", "losses", "ties", "better_pairs", "worse_pairs")}
    totals.update(gate=gate, score=totals["wins"]-totals["losses"])
    (folder/"result.json").write_text(json.dumps(totals))


def monitor(root, deadline, stage):
    free = shutil.disk_usage(root).free
    inodes = os.statvfs(root).f_favail
    status = dict(stage=stage, free_gib=round(free/GIB, 3), inodes=inodes, utc=time.time(), deadline=deadline)
    tmp = root/"status.tmp"
    tmp.write_text(json.dumps(status))
    tmp.replace(root/"status.json")
    with (root/"disk.jsonl").open("a") as history:
        print(json.dumps(status), file=history)
    if time.time() >= deadline or (root/"STOP").exists():
        return "deadline_or_stop"
    if free < 4*GIB or inodes < 50000:
        return "disk_reserve"
    return None


def execute(root, deadline, name, job):
    folder = root/name
    folder.mkdir()
    (folder/"job.json").write_text(json.dumps(job))
    record(root, "started", trial=name, **job)
    with (folder/"run.log").open("w") as stream:
        proc = subprocess.Popen([sys.executable, __file__, "--worker", str(folder)],
                                start_new_session=True, stdout=stream, stderr=subprocess.STDOUT)
        limit = time.monotonic() + 8*3600
        try:
            while proc.poll() is None:
                reason = monitor(root, deadline, name)
                if reason:
                    return reason
                if time.monotonic() >= limit:
                    return "timeout"
                try:
                    proc.wait(timeout=max(.1, min(30, deadline-time.time())))
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                time.sleep(2)
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
    return "failed" if proc.returncode else None


def inputs(archive):
    files = json.loads((archive/"inputs.json").read_text())["files"]
    for path, stamp in files:
        if Path(path).stat().st_mtime_ns != stamp:
            raise ValueError(f"changed input {path}")
    parent, setups = files[0][0], files[1][0]
    data = {}
    for penalty in (False, True):
        paths = []
        for n in ("1", "2"):
            folder = archive/n
            if json.loads((folder/"result.json").read_text())["parent"] != parent:
                raise ValueError("archive changed champion")
            source = (folder/"penalty" if penalty else folder)/"groups.jsonl"
            if not source.is_file():
                raise FileNotFoundError(source)
            paths.append(str(source))
        data[penalty] = paths
    return parent, setups, data


def campaign(root, archive, deadline, lock):
    parent, setups, data = inputs(archive)
    plan = list(trials())
    record(root, "queued", deadline=deadline, plan=plan, parent=parent, data=data)
    while True:
        reason = monitor(root, deadline, "waiting")
        if reason:
            return reason
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            time.sleep(30)
    best = None
    failures = 0
    candidate = root/"trial.pt"
    leader = root/"leader.pt"
    jobs = iter(plan)
    tests = 0
    for index in range(1, 100):
        reason = monitor(root, deadline, "ready")
        if reason:
            return reason
        hours = (deadline-time.time())/3600
        if hours < .6:
            return "insufficient_time"
        test = best is not None and (index % 5 == 0 or hours < 5)
        if not test and hours < 4:
            return "insufficient_time"
        if shutil.disk_usage(root).free < (5 if test else 6)*GIB:
            return "disk_preflight"
        if test:
            tests += 1
            job = dict(model=str(leader), source=best["trial"], gate=best["gate"],
                       start=980000+tests*500, pairs=min(16, max(1, int(hours*4))))
        else:
            config = next(jobs, None)
            if config is None:
                return "plan_completed"
            job = dict(model=str(candidate), config=config, data=data[config["penalty"]], start=970001, pairs=8)
        name = f"H21-{index:03d}"
        job.update(parent=parent, setups=setups, test=test)
        error = execute(root, deadline, name, job)
        if error:
            record(root, "interrupted", trial=name, reason=error)
            failures += 1
            if failures >= 2 or error not in ("failed", "timeout"):
                return error
            continue
        failures = 0
        result = json.loads((root/name/"result.json").read_text())
        rank = (result["score"], result["better_pairs"]-result["worse_pairs"], result["gate"]["wins"])
        if not test and (best is None or rank > best["rank"]):
            candidate.replace(leader)
            best = dict(trial=name, rank=rank, gate=result["gate"])
            (root/"leader.json").write_text(json.dumps(best))
        record(root, "completed", trial=name, test=test, leader=best["trial"], **result)
    return "limit"


if __name__ == "__main__":
    os.environ.update(FHEROES2_CASTLE_FEATURES="1", FHEROES2_SPATIAL_FEATURES="1",
                      OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    if sys.argv[1] == "--worker":
        worker(Path(sys.argv[2]))
    else:
        root = Path(sys.argv[1])
        deadline = datetime.fromisoformat(sys.argv[3])
        if deadline.tzinfo is None:
            raise ValueError("explicit timezone required")
        root.mkdir()
        with open(sys.argv[4], "a") as lock:
            try:
                reason = campaign(root, Path(sys.argv[2]), deadline.timestamp(), lock)
                record(root, "finished", reason=reason)
            except BaseException as exc:
                record(root, "failure", error=repr(exc))
                raise
