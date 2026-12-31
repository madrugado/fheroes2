"""Small fixed-set DPO learning curves and module-level updates for H16."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from distill_loop import record
from strategy_net import option_order, query_tokens
from train_strategy_net import option_log_probs, picked, split_by_seed
from transformer_model import load_checkpoint


def gaps(model, rows):
    probs = option_log_probs(model, rows, model.config["obj_vocab"])
    return picked(probs, [r["chosen"] for r in rows]) - picked(probs, [r["rejected"] for r in rows])


@torch.no_grad()
def evaluate(model, rows):
    model.eval()
    return torch.cat([gaps(model, rows[i:i+4]) for i in range(0, len(rows), 4)])


def metrics(values, ref):
    return dict(correct=int((values > 0).sum()), total=len(values), mean_gap=values.mean().item(),
                improved=int((values > ref).sum()), mean_shift=(values-ref).mean().item())


@torch.no_grad()
def layers(model, base):
    sums = defaultdict(lambda: [0., 0., 0.])
    initial = dict(base.named_parameters())
    for name, p in model.named_parameters():
        key = name.split(".")[0]
        if ".layers." in name:
            key = "layer_" + name.split(".layers.")[1].split(".")[0]
        q = initial[name]
        for i, t in enumerate((q, p-q, p.grad)):
            if t is not None:
                sums[key][i] += t.norm().item() ** 2
    return {k:dict(weight=w**.5, update=u**.5, relative=(u/max(w,1e-30))**.5, gradient=g**.5)
            for k,(w,u,g) in sums.items()}


def run(args, log):
    torch.set_num_threads(2)
    rows = [json.loads(s) for s in args.data.read_text().splitlines()]
    train, val = split_by_seed(rows, .15)
    base = load_checkpoint(args.parent, "cpu").eval()
    identical = []
    for i, r in enumerate(rows):
        order = option_order(r["kind"], r["event"], r["view"])
        tokens = query_tokens(r["kind"], r["event"], r["context"], base.config["obj_vocab"],
                              r["history"], view=r["view"])[2]
        if tokens[order.index(r["chosen"])] == tokens[order.index(r["rejected"])]:
            identical.append(i)
    rng = random.Random(7)
    small = []
    for kind in ("hire","build","target"):
        small.extend(rng.sample([r for r in train if r["kind"] == kind], 2))
    log("selection", examples=[(r["kind"],r["seed"],r["n"]) for r in small], identical=identical)
    ref = evaluate(base, small)
    held = evaluate(base, val)
    log("baseline", train=metrics(ref,ref), validation=metrics(held,held), gaps=ref.tolist())
    old = load_checkpoint(args.candidate, "cpu")
    log("H16", train=metrics(evaluate(old,small),ref), validation=metrics(evaluate(old,val),held),
        layers=layers(old,base))
    del old
    for lr in (5e-6, 2.5e-5, 1e-4):
        model = load_checkpoint(args.parent, "cpu")
        torch.manual_seed(7)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
        log("trial", lr=lr, beta=.1, epochs=20, batch=6)
        for epoch in range(1,21):
            model.train()
            opt.zero_grad(set_to_none=True)
            loss = -F.logsigmoid(.1*(gaps(model,small)-ref)).mean()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            if epoch in (1, 2, 5, 10, 20):
                current = evaluate(model,small)
                log("measurement", lr=lr, epoch=epoch, loss_before_step=loss.item(), gradient_before_clip=norm.item(),
                    train=metrics(current,ref), gaps=current.tolist(), validation=metrics(evaluate(model,val),held),
                    layers=layers(model,base))
        del opt, model
    log("completed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parent")
    parser.add_argument("candidate")
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    started = time.monotonic()

    def log(event, **fields):
        record(args.out,event,elapsed=round(time.monotonic()-started,1),**fields)
        print({k:v for k,v in fields.items() if k != "layers"},flush=True)

    try:
        log("started", **vars(args))
        run(args,log)
    except BaseException as exc:
        log("failed", error=repr(exc))
        raise
