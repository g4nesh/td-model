"""Reconstruct recipe decisions from paid prefixes and saved Qwen responses.

python -m scripts.recipe_verify runs/recipe-2027-01-01 [--tokenizer MODEL_DIR]

Read-only. The replay has no model weights, does not call the search driver and
receives only five loss samples per visible run. It cannot independently attest
that a particular GPU produced the saved text or letter probabilities.
"""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import InvalidOperation
import json
from pathlib import Path
import random
import re

from scripts import recipe_forecast as fc, recipe_generate as gen, recipe_plan as plan
from scripts import recipe_propose as propose, recipe_train as train
from tdmodel.horizon_metrics import check, loads, number, read, sha


ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "catalog/recipe-20270101/sources.json"
CATALOG_HASH = "687d75352985408c805d35ec2fafdfa199e33e2ddc67b2dae7cf513cd01cc309"
FROZEN = "6666931dd964671533ea64aca6783f15e8dad342edf3ea13272871124dfc9089"
GEN = {"qwen", "trace", "static", "split", "shuffled"}
MENU = {"qwen", "trace", "static", "observed", "rank", "shuffled"}
EPS = 1e-8


def _books(root):
    check(sha(CATALOG) == CATALOG_HASH, "Source catalog changed")
    catalog = read(CATALOG)
    check(read(root/"books.json") == catalog and
          [item["ebook"] for item in catalog] == [*plan.BOOKS, plan.DEVELOPMENT],
          "Missing, reordered or substituted books")
    for item in catalog:
        n = item["ebook"]
        path = Path("data/recipe-20270101") / f"pg{n}.txt"
        check(item["corpus"] == str(path), f"Wrong path for book {n}")
        raw = (ROOT/path.parent/f"source{n}.txt").read_bytes()
        body = (ROOT/path).read_bytes()
        a, b = item["offset"], item["length"]
        check(plan.sha(raw) == item["source_sha256"] and plan.sha(body) == item["sha256"]
              and body == raw[a:a+b] and len(body) == b, f"Wrong text for book {n}")
        spans = plan.TRAIN if n != plan.DEVELOPMENT else plan.TRAIN[:1]
        check(b == max(spans)+2*plan.FOLD and
              item["train"] == {str(s): plan.sha(body[:s]) for s in spans}
              and item["validation"] == plan.sha(body[-2*plan.FOLD:-plan.FOLD])
              and item["test"] == plan.sha(body[-plan.FOLD:]), f"Split mismatch for book {n}")
    return {item["corpus"]: item for item in catalog}


def _identity(root):
    starts = [read(p) for p in sorted((root/"startup").glob("*.json"))]
    check(starts, "Missing Qwen startup receipt")
    identity = starts[0]["identity"]
    check(all(s["identity"] == s["warmup"]["identity"] == identity for s in starts)
          and identity["thinking"] is False and identity["rotations"] == 4
          and identity["source_sha256"] == sha(Path(propose.__file__)), "Qwen startup drift")
    for name in propose.RECEIPTS:
        path = ROOT / "reports" / name / "weights.json"
        if path.exists() and sha(path) == identity["weights_sha256"]:
            spec = read(path)
            check(all(identity[key] == spec[key] for key in ("model", "revision")),
                  "Mismatched Qwen identity")
            return identity, spec
    raise ValueError("Unknown Qwen weight receipt")


def _tokenizer(folder, spec):
    if folder is None:
        return None
    from transformers import AutoTokenizer

    for name in ("tokenizer.json", "tokenizer_config.json", "config.json",
                 "vocab.json", "merges.txt", "generation_config.json"):
        check(sha(folder/name) == spec["sha256"][name], f"Unverified tokenizer file {name}")
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    eos = read(folder/"generation_config.json")["eos_token_id"]
    return tok, eos if isinstance(eos, list) else [eos]


def _prompt(item, expected, tokenizer, alternatives):
    actual = item["prompt"]
    if actual != expected:
        # A cross-platform rounding difference can move a forecast across
        # a four-decimal boundary. Only allow those exact rounding alternatives.
        pattern = r"(prediction=\d{2}\.\d{4})"
        parts = [re.split(pattern, s) for s in (actual, expected, *alternatives())]
        check(len({len(x) for x in parts}) == 1 and
              all(a in (e, lo, hi) for a, e, lo, hi in zip(*parts)), "Prompt drift")
    check(type(item["input_tokens"]) is int and item["input_tokens"] > 0 and
          re.fullmatch("[0-9a-f]{64}", item["token_sha256"]), "Missing token receipt")
    if tokenizer:
        tok, _ = tokenizer
        rendered = tok.apply_chat_template([dict(role="user", content=actual)],
            tokenize=False, enable_thinking=False, add_generation_prompt=True)
        ids = tok.encode(rendered, add_special_tokens=False)
        check(len(ids) == item["input_tokens"] and
              plan.sha(json.dumps(ids).encode()) == item["token_sha256"], "Input tokens changed")


def _settings(row):
    return {key: row[key] for key in ("optimizer", "lr", "schedule", "wd")}


def _public(model, rows, arm, seed, probes=None):
    """Compute advice from scratch. Untried menu options never have curves."""
    visible = [dict(id=r["option"], **_settings(r)) for r in rows]
    if probes is None:
        for public, row in zip(visible, rows):
            public.update(train=row["train"], validation=row["validation"])
    if arm == "qwen" or (arm == "observed" and probes is not None):
        return visible
    if arm == "static":
        scores = [fc.predict_plan(model, r) for r in rows]
    elif arm == "split":
        scores = [fc.split(r) for r in rows]
    elif probes is None:
        scores = [fc.predict(model, r) for r in rows]
    else:
        scores = [fc.predict_transfer(model, probes, r) for r in rows]
    if arm == "rank":
        for rank, i in enumerate(sorted(range(len(rows)), key=scores.__getitem__), 1):
            visible[i]["rank"] = rank
    else:
        order = list(range(len(rows)))
        if arm == "shuffled":
            randomizer = random.Random(seed)
            for i in reversed(range(1, len(order))):
                j = randomizer.randrange(i)
                order[i], order[j] = order[j], order[i]
            check(all(i != j for i, j in enumerate(order)), "Shuffled advice had a fixed point")
        for public, i in zip(visible, order):
            public["forecast"] = scores[i]
    return visible


def _shift(rows, delta):
    return [dict(r, forecast=max(0., r["forecast"]+delta)) if "forecast" in r else r for r in rows]


def _generation(call, probes, context, seed, tokenizer):
    _prompt(call, gen.prompt(probes, context, seed), tokenizer,
            lambda: [gen.prompt(_shift(probes, d), context, seed) for d in (-EPS, EPS)])
    ids = call["output_ids"]
    check(call["seed"] == seed and call["source_sha256"] == sha(Path(gen.__file__))
          and call["max_new_tokens"] == gen.MAX_NEW_TOKENS
          and 1 <= len(ids) == call["output_tokens"] <= gen.MAX_NEW_TOKENS
          and all(type(i) is int and i >= 0 for i in ids), "Generation metadata changed")
    if tokenizer:
        tok, eos = tokenizer
        body = ids[:-1] if ids[-1] in eos else ids
        check(not any(i in eos for i in body) and (ids[-1] in eos or len(ids) == gen.MAX_NEW_TOKENS)
              and tok.decode(body, skip_special_tokens=False, clean_up_tokenization_spaces=False)
              == call["response"], "Generated text differs from token IDs")
    error = None
    try:
        choice = gen.parse(call["response"])
    except (ValueError, InvalidOperation) as exc:
        error, choice = str(exc), gen.FALLBACK
    check(call["choice"] == choice and call["fallback"] is (error is not None)
          and call["error"] == error, "Generation choice or fallback changed")
    return choice


def _vote(call, menu, history, context, seed, tokenizer):
    expected = propose.queries(menu, history, context, seed)
    draws = call["draws"]
    check(call["seed"] == seed and len(draws) == len(expected) == call["output_tokens"] == 4,
          "Vote count or order seed changed")
    for i, (draw, query) in enumerate(zip(draws, expected)):
        _prompt(draw, query["prompt"], tokenizer,
                lambda: [propose.queries(_shift(menu,d), _shift(history,d), context, seed)[i]["prompt"]
                         for d in (-EPS, EPS)])
        probs = draw["probabilities"]
        check(draw["ids"] == query["ids"] and all(number(p) for p in probs)
              and draw["answer"] == propose.LETTERS[probs.index(max(probs))]
              and 0 <= draw["allowed_mass"] <= 1.0001 and draw["output_tokens"] == 1
              and draw["input_tokens"]*4 == call["input_tokens"], "Menu draw mismatch")
    choice, scores = propose.aggregate(draws)
    check(call["choice"] == choice and call["scores"] == scores, "Menu aggregation changed")
    return choice


def _menu(arm, record, model, options, prefixes, context, seed, tokenizer):
    if arm == "grid":
        return list(plan.GRID)
    history = [prefixes[p] for p in plan.PROBES]
    remaining = {k: r for k, r in options.items() if k not in plan.PROBES}
    choices = []
    check(len(record["projections"]) == (3 if arm == "numerical" else 0), "Projection count")
    for turn in range(3):
        menu = _public(model, list(remaining.values()), arm, seed+20+turn, history)
        if arm == "numerical":
            scores = record["projections"][turn]
            check(scores.keys() == remaining.keys() and all(
                abs(scores[r["id"]]-r["forecast"]) <= EPS for r in menu), "Projection drift")
            choice = min(remaining, key=scores.__getitem__)
        else:
            visible = _public(model, history, arm, seed+10+turn)
            choice = _vote(record["calls"][turn], menu, visible, context, seed+turn, tokenizer)
        choices.append(choice)
        remaining.pop(choice)
        if turn < 2:
            history.append(prefixes[choice])
    return choices


def _replay(document, options, prefixes, title, model, identity, tokenizer):
    """All numeric data here are public prefixes. Build each arm from scratch."""
    probes = [prefixes[k] for k in plan.PROBES]
    first = probes[0]
    mode, arms = document["experiment"], document["arms"]
    seed = 100*first["seed"] + (10 if first["train_bytes"] == 65536 else 50)
    context = (f"Train a {first['parameters']}-parameter {first['architecture']} byte Transformer "
               f"from scratch on {title} ({first['train_bytes']} training bytes). "
               f"{first['steps']} updates of {first['batch']*64} bytes. All trials use the same "
               "initialization and batches. Rates warm up for 5%, then stay flat or decay "
               "to 10% of peak on a cosine schedule.")
    llm = GEN if mode == "gen" else MENU
    controls = {"best_trace", "default", "early"} if mode == "gen" else {"numerical", "grid"}
    check(set(arms) == llm | controls, "Policy set changed")
    totals = Counter()
    for arm, row in arms.items():
        calls = row["calls"]
        expected = (1 if mode == "gen" else 3) if arm in llm else 0
        check(len(calls) == expected and row["uses_probes"] is (arm not in ("grid", "default")),
              "Wrong call count or probe charge")
        for call, base in zip(calls, arms["qwen"]["calls"]):
            check(call["identity"] == identity and call["input_tokens"] == base["input_tokens"]
                  and all(number(call[k]) and call[k] >= 0 for k in ("elapsed_s", "gpu_s")),
                  "Different Qwen identity, token allowance or bad inference charge")
            totals["input_tokens"] += call["input_tokens"]
            totals["output_tokens"] += call["output_tokens"]
        if mode == "menu":
            choice = _menu(arm, row, model, options, prefixes, context, seed, tokenizer)
            totals["menu_prompts"] += 4*len(calls)
        elif arm in GEN:
            history = _public(model, probes, arm, seed+10)
            choice = _generation(calls[0], history, context, seed, tokenizer)
            totals["generated_responses"] += 1
            totals["fallbacks"] += int(calls[0]["fallback"])
        elif arm == "default":
            choice = gen.FALLBACK
        elif arm == "best_trace":
            choice = _settings(min(probes, key=lambda x: fc.predict(model, x)))
        else:
            choice = _settings(min(probes, key=lambda x: x["validation"][4]))
        check(choice == row["choice"], f"Replayed choice differs for {arm}")
        totals["policies"] += 1
    return totals


def _training(root, kind, rows, books, source):
    expected = {row["id"]: row for row in rows}
    check(len(expected) == len(rows) and
          {p.name for p in (root/kind).glob("*.json")} == {f"{rid}.json" for rid in expected},
          f"Missing, duplicate or extra {kind} runs")
    receipts, digests = {}, {}
    for rid, row in expected.items():
        book = books[row["corpus"]]
        hashes = dict(train=book["train"][str(row["train_bytes"])], validation=book["validation"])
        fresh = kind in ("refit", "extra", "repeat")
        if fresh:
            hashes["test"] = book["test"]
        raw = (root/kind/f"{rid}.json").read_bytes()
        obj = loads(raw)
        train.verify(obj, row, hashes, source)
        probes = obj["probes"]
        check(row["test"] is fresh and obj["row"]["test"] is fresh
              and obj["test_targets"] == ((plan.FOLD-1)//64*64 if fresh else 0)
              and obj["eval_targets"] == 2*21*128*64 and obj["parameters"] == row["parameters"]
              and probes["grid"] == [row["steps"]*i//20 for i in range(21)]
              and all(len(probes[k]) == 21 and all(number(v) and v > 0 for v in probes[k])
                      for k in ("validation", "train", "seconds"))
              and re.fullmatch("[0-9a-f]{64}", obj["state_sha256"])
              and 0 < obj["start_ns"] < obj["end_ns"], f"Bad training receipt {rid}")
        receipts[rid], digests[rid] = obj, plan.sha(raw)
    return receipts, digests


def _selected(task, options, arms, picks, bank, digests, jobs):
    """Independently reconstruct which three can compete and which fit is tested."""
    check(set(picks) == set(arms), f"Missing picks for {task}")
    base = options[plan.PROBES[0]]
    for name, arm in arms.items():
        pick, choice = picks[name], arm["choice"]
        for key in ("input_tokens", "output_tokens", "elapsed_s", "gpu_s"):
            check(pick[key] == sum(c[key] for c in arm["calls"]), f"Incorrect {key} charge")
        check(number(arm["prediction_s"]) and arm["prediction_s"] >= 0
              and pick["prediction_s"] == arm["prediction_s"] and
              pick["fallback"] is any(c.get("fallback", False) for c in arm["calls"]),
              "Incorrect predictor charge or fallback")
        paid = [options[p]["id"] for p in plan.PROBES] if arm["uses_probes"] else []
        check(pick["probes"] == paid, "Wrong probes charged")
        if isinstance(choice, list):
            ids = {key: options[key]["id"] for key in choice}
            losses = {key: bank[rid]["validation"][-1] for key, rid in ids.items()}
            winner = min(choice, key=losses.get)
            check(pick["finished"] == list(ids.values()) and pick["validation"] == losses
                  and pick["receipt_sha256"] == {k: digests[v] for k,v in ids.items()}
                  and pick["option"] == winner, "Unpaid or incorrect finalist")
            choice = _settings(options[winner])
        else:
            check(not pick["finished"], "Unexpected finalist charge")
        check(choice == pick["settings"] and re.fullmatch(task+r"-F\d{2}", pick["fit"]),
              "Refit setting or task changed")
        job = dict(base, **choice, seed=base["seed"]+100000, test=True, id=pick["fit"],
                   option=pick["fit"].split("-")[-1])
        key = (task, *sorted(choice.items()))
        check(jobs.setdefault(key, job) == job, "Duplicate refit for the same settings")


def audit(root, tokenizer=None):
    root = Path(root)
    books = _books(root)
    identity, spec = _identity(root)
    tok = _tokenizer(tokenizer, spec)
    frozen = (root/"frozen.json").read_bytes()
    check(plan.sha(frozen) == FROZEN, "Wrong predictor")
    model = loads(frozen)
    source = {name: sha(ROOT/name) for name in train.SOURCES}
    code = {f"recipe_{key}.py": sha(ROOT/f"scripts/recipe_{key}.py")
            for key in ("generate", "plan", "forecast", "search", "propose")}
    code["frozen"] = FROZEN
    tasks = [plan.plan(n, level) for n in plan.BOOKS for level in (0, 1)]
    expected = [r for rows in tasks for r in rows]
    records = read(root/"bank.json")
    check(len(records) == len(expected) and
          {r["id"]: r for r in records} == {r["id"]: r for r in expected}, "Bank plan drift")
    bank, hashes = _training(root, "bank", expected, books, source)
    picks = read(root/"picks.json")
    check(set(picks) == {rows[0]["task"] for rows in tasks}, "Incomplete pick list")
    jobs, documents, counts = {}, {}, Counter()
    latest = 0
    for rows in tasks:
        task = rows[0]["task"]
        title = books[rows[0]["corpus"]]["title"]
        options = {r["option"]: {k: v for k, v in r.items() if k != "test"} for r in rows}
        check(picks[task].keys() == {"gen", "menu"}, "Missing decision mode")
        for mode in ("gen", "menu"):
            name = f"{task}-{mode}.json"
            raw = (root/"decisions"/name).read_bytes()
            doc = loads(raw)
            check(doc["receipt"] == code and (doc["task"], doc["experiment"]) == (task, mode),
                  f"Source or task change in {name}")
            documents[name] = plan.sha(raw)
            latest = max(latest, doc["issued_ns"])
            keys = set(plan.PROBES)
            if mode == "menu":
                for arm in doc["arms"].values():
                    if arm["uses_probes"]:
                        keys.update(arm["choice"][:2])
            prefixes = {}
            for key in keys:
                rec = bank[options[key]["id"]]
                check(rec["end_ns"] <= doc["issued_ns"], "Probe unavailable at decision time")
                prefixes[key] = dict(options[key], train=rec["train"][:5], validation=rec["validation"][:5])
            try:
                counts.update(_replay(doc, options, prefixes, title, model, identity, tok))
                _selected(task, options, doc["arms"], picks[task][mode], bank, hashes, jobs)
            except ValueError as exc:
                raise ValueError(f"{name}: {exc}") from exc
    check({p.name for p in (root/"decisions").glob("*.json")} == documents.keys()
          and read(root/"seal.json") == dict(bank_sha256=sha(root/"bank.json"), decisions_sha256=documents),
          "Missing, added or changed sealed decisions")
    rows = list(jobs.values())
    saved = read(root/"refit.json")
    check(len(saved) == len(rows) and
          {r["id"]: r for r in rows} == {r["id"]: r for r in saved}, "Different fresh refit plan")
    refits, fresh_hashes = _training(root, "refit", rows, books, source)
    check(min(r["start_ns"] for r in refits.values()) >= latest, "Refit predates final decision")
    inputs = {k: sha(root/k) for k in ("bank.json", "refit.json", "seal.json", "picks.json")}
    for name, digest in (("bank", hashes), ("refit", fresh_hashes)):
        inputs[name] = plan.sha(json.dumps(digest, sort_keys=True).encode())
    return dict(verified=True, tasks=len(tasks), books=len(plan.BOOKS), decisions=len(documents),
                bank_runs=len(bank), fresh_refits=len(refits), totals=dict(counts), identity=identity,
                catalog_sha256=CATALOG_HASH, search_sha256=code, training_sha256=source,
                audit_sha256=sha(Path(__file__)), input_sha256=inputs, tokenization_replayed=tok is not None,
                scope="Reconstructed each prompt from permitted prefixes. Replayed saved responses and "
                      "letter scores, finalists, refits and split hashes. Qwen inference was not rerun.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.tokenizer), sort_keys=True, allow_nan=False, indent=2))
