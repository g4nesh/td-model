"""Test whether the same Qwen can revise a common first draft with advice.

Run in order: recipe_unwrap, this module with "drafts", recipe_train for
nonempty drafts.json, this module with "issue" and "audit", recipe_companion.
This module needs only partial training observations, never test scores.
"""
from __future__ import annotations

import argparse
from decimal import InvalidOperation
import json
from pathlib import Path
import time

from scripts import recipe_propose as qp, recipe_search as study, recipe_generate as gen
from scripts import recipe_forecast as fc
from scripts.recipe_plan import BOOKS, plan, save, sha
from tdmodel.horizon_metrics import check, read

ARMS = ("qwen", "trace", "projected", "static", "shuffled")
RATES = (.0002, .00055, .0011, .0022, .0008)


def first_draft(rows, suggestion):
    gen.parse(json.dumps(suggestion))
    for row in rows:
        if study.settings(row) == suggestion:
            return row
    return dict(rows[0], **suggestion, option="D0", id=rows[0]["task"]+"-D0")


def inputs(root):
    raw = (root/"unwrapped.json").read_bytes()
    check(sha(raw) == read(root/"unwrap_audit.json")["unwrapped_sha256"], "Unsealed recipes")
    choices = json.loads(raw)
    trials = []
    for book in BOOKS:
        for i in (0, 1):
            rows = plan(book, i)
            draft = first_draft(rows, choices[rows[0]["task"]]["qwen"])
            trials.append((rows[:4], draft))
    return trials


def prepare(root):
    jobs = [draft for _, draft in inputs(root) if draft["option"] == "D0"]
    save(root/"drafts.json", jobs)
    print(len(jobs), "new drafts required")


def observations(root, probes, draft):
    observed = [study.read_prefix(root, r) for r in probes]
    if draft["option"] == "D0":
        record = read(root/"drafts"/(draft["id"]+".json"))
        check(record["row"] == draft and not draft["test"] and record["status"] == "completed"
              and record["test"] is None and record["grid"][:5] == [0, 80, 160, 240, 320],
              "Unexpected draft record")
        observed.append(dict({k:v for k,v in draft.items() if k != "test"},
                             train=record["train"][:5], validation=record["validation"][:5]))
    elif draft not in probes:
        observed.append(study.read_prefix(root, draft))
    return observed


def whatifs(draft, history):
    rates = [r for r in RATES if r not in {row["lr"] for row in history}][:4]
    check(len(rates) == 4, "Missing new rates")
    base = {k:v for k,v in draft.items() if k != "test"}
    return [dict(base, option=f"W{i}", id=draft["task"]+f"-W{i}", lr=lr)
            for i,lr in enumerate(rates)]


def format_prompt(context, old, hist, options):
    return "\n".join([
        context,
        "You have one chance to revise your first draft. Try a different learning rate from the "
        "observed trials to minimize final validation loss (lower is better). You may change "
        "any of the four settings. Choose any allowed values, including ones outside the examples.",
        "Columns: optimizer (A Adam, W AdamW), peak learning rate, schedule (C cosine, F flat), "
        "weight decay. Train and validation losses are shown at 0%, 5%, 10%, 15% and 20%. "
        "A model trained on past experiments may provide a prediction of final validation loss. "
        "Predictions may be wrong. 99.9999 means no prediction.",
        "Your first draft: " + old,
        "Observed trials including your draft:", *qp._format_rows(hist, True),
        "Untried examples changing just the rate:", *qp._format_rows(options, False),
        "Return only the JSON object with four keys. No explanation. Inclusive bounds:",
        '"optimizer": "Adam" or "AdamW", "lr": number from 0.0002 to 0.0022, '
        '"schedule": "flat" or "cosine", "wd": number from 0 to 0.0001 for Adam '
        'or 0 to 0.2 for AdamW.',
    ]).replace(" rank=00","")


def request(model, context, draft, history, arm, seed):
    examples = whatifs(draft, history)
    forecasts = study.observe(model, history, arm)
    if arm in ("qwen","trace"):
        estimates = None
    elif arm == "static":
        estimates = [fc.predict_plan(model, x) for x in examples]
    else:
        estimates = [fc.predict_transfer(model, history, x) for x in examples]
    if arm == "numerical":
        return study.settings(min(zip(estimates, examples), key=lambda p: p[0])[1])
    hist = study.advise(history, forecasts, arm, seed)
    options = study.advise(examples, estimates, arm, seed+1)
    old = json.dumps(study.settings(draft), sort_keys=True)
    return format_prompt(context, old, hist, options)


def parse(response, draft):
    try:
        return gen.parse(response), None
    except (ValueError, InvalidOperation) as e:
        return study.settings(draft), str(e)


def encoded(tok, prompt):
    formatted = tok.apply_chat_template([dict(role="user", content=prompt)], tokenize=False,
                                       enable_thinking=False, add_generation_prompt=True)
    return tok.encode(formatted+"{", add_special_tokens=False)


def propose(qwen, model, observed, context, draft):
    seed = draft["seed"]*100 + (27 if draft["train_bytes"] == 65536 else 77)
    arms = {}
    for arm in (*ARMS, "numerical", "keep"):
        start = time.perf_counter()
        value = (study.settings(draft) if arm == "keep" else
                 request(model, context, draft, observed, arm, seed))
        overhead = time.perf_counter()-start if arm not in ("qwen","keep") else 0.
        calls = []
        if arm in ARMS:
            before = time.perf_counter()
            ids = encoded(qwen.tok, value)
            text, tokens, gpu_s = gen._completion(qwen, ids)
            response = "{"+text
            choice, err = parse(response, draft)
            calls.append(dict(prompt=value, prefill="{", response=response, output_ids=tokens,
                              identity=qwen.identity, token_sha256=sha(json.dumps(ids).encode()),
                              input_tokens=len(ids), output_tokens=len(tokens), gpu_s=gpu_s,
                              elapsed_s=time.perf_counter()-before, error=err, fallback=err is not None,
                              choice=choice, max_new_tokens=gen.MAX_NEW_TOKENS, seed=seed))
        else:
            choice = value
        arms[arm] = dict(calls=calls, prediction_s=overhead, choice=choice,
                         new_rate=choice["lr"] not in {x["lr"] for x in observed})
    check(len({a["calls"][0]["input_tokens"] for a in arms.values() if a["calls"]}) == 1,
          "Mismatched token cost")
    return arms


def run(root, mode, folder):
    trials = inputs(root)
    raw = (root/"frozen.json").read_bytes()
    check(sha(raw) == study.FROZEN, "Wrong historical fit")
    model = json.loads(raw)
    books = {b["corpus"]:b["title"] for b in read(root/"books.json")}
    source = sha(Path(__file__).read_bytes())
    if mode == "issue":
        qwen = qp.Proposer(folder, batch_size=2)
        save(root/"revision_startup"/f"{time.time_ns()}.json", qwen.startup)
    elif folder:
        from transformers import AutoTokenizer
        qp.verify_model(folder)
        tok = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        eos = read(folder/"generation_config.json")["eos_token_id"]
        eos = [eos] if isinstance(eos, int) else eos
    audit = {}
    for probes, draft in trials:
        task = draft["task"]
        hist = observations(root, probes, draft)
        path = root/"revisions"/(task+".json")
        context = study.static_context(draft, books[draft["corpus"]])
        if mode == "issue" and not path.exists():
            arms = propose(qwen, model, hist, context, draft)
            save(path, dict(arms=arms, task=task, draft=draft["id"], issued_ns=time.time_ns(),
                            source_sha256=source, frozen_sha256=study.FROZEN))
            print(task, "revision sealed", flush=True)
        doc = read(path)
        check(doc["source_sha256"] == source and doc["frozen_sha256"] == study.FROZEN
              and doc["task"] == task and doc["draft"] == draft["id"]
              and set(doc["arms"]) == {*ARMS,"numerical","keep"}, "Revision drift")
        seed = draft["seed"]*100 + (27 if draft["train_bytes"] == 65536 else 77)
        count = {}
        for arm, record in doc["arms"].items():
            if arm in ARMS:
                call, = record["calls"]
                expect = request(model, context, draft, hist, arm, seed)
                check(call["prompt"] == expect and call["prefill"] == "{", "Prompt drift")
                if mode == "audit" and folder:
                    ids = encoded(tok, expect)
                    check(call["token_sha256"] == sha(json.dumps(ids).encode())
                          and call["input_tokens"] == len(ids), "Token drift")
                    out = call["output_ids"]
                    text = tok.decode(out[:-1] if out[-1] in eos else out,
                                      skip_special_tokens=False, clean_up_tokenization_spaces=False)
                    check("{"+text == call["response"], "Response drift")
                choice, err = parse(call["response"], draft)
                check(call["fallback"] is (err is not None) and choice == call["choice"]
                      and len(call["output_ids"]) == call["output_tokens"] <= 96, "Parse drift")
            else:
                choice = study.settings(draft) if arm == "keep" else request(model, context, draft, hist, arm, seed)
            check(choice == record["choice"], "Setting drift")
            count[arm] = choice["lr"] not in {x["lr"] for x in hist}
            check(count[arm] is record["new_rate"], "Repeat flag drift")
        audit[task] = dict(new_rates=count, sha256=sha(path.read_bytes()))
    if mode == "audit":
        print(json.dumps(dict(tokenizer_verified=bool(folder), audit=audit), sort_keys=True))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("drafts","issue","audit"))
    ap.add_argument("root", type=Path)
    ap.add_argument("--model", type=Path)
    args = ap.parse_args()
    if args.mode == "drafts":
        prepare(args.root)
    else:
        run(args.root, args.mode, args.model)
