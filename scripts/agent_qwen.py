"""Offline, constrained Qwen3 proposer and ranker for fixed-budget LR search."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import random
import string
import time

from scripts.agent_bank import CORPORA, RATES, row
from scripts.agent_text import SOURCES
from scripts.agent_weights import MODEL, REV, verify
from tdmodel.horizon_collect import now
from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import file_sha, write_json

ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
LETTERS = string.ascii_uppercase
SCHEMA = 1
# SHA256 over the sorted filename to LFS SHA256 or Git blob ID mapping,
# computed independently from the official revision's metadata on the Mac.
FILE_MAP = "604d1901d2a8b77e69c6e9272052df9b61575acca421cf262fd62c55a5c86642"


def digest(obj):
    value = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(value.encode()).hexdigest()


def verify_folder(root, folder):
    expected = read(Path(root)/"weights.json")
    repo = read(folder/"repo.json")
    check(repo["id"] == expected["model"] == MODEL and repo["sha"] == expected["revision"] == REV,
          "Wrong weights")
    refs = {x["rfilename"]: x for x in repo["siblings"]
            if x["rfilename"].endswith((".json", ".txt", ".safetensors", "LICENSE"))}
    mapping = {k: x["lfs"]["sha256"] if "lfs" in x else x["blobId"] for k, x in refs.items()}
    check(digest(mapping) == FILE_MAP and {f.name for f in folder.iterdir()} == set(refs) | {"repo.json"},
          "Unexpected model file set")
    check(not any(f.is_symlink() for f in folder.iterdir()), "Unexpected weight link")
    shards = set(read(folder/"model.safetensors.index.json")["weight_map"].values())
    check(shards == {k for k in refs if k.endswith(".safetensors")}, "Invalid shard index")
    check({k: verify(folder/k, x) for k, x in refs.items()} == expected["sha256"], "Changed weights")


def context(dataset):
    spec = row(dataset, 0)
    return (f"Optimize final validation loss (nats/byte, lower is better) on {dataset}, "
            f"{SOURCES[dataset]['language']} text, {spec['train_bytes']} unique training bytes. "
            f"Two-block causal byte MLP mixer, {spec['parameters']} parameters, context 64, "
            f"{spec['steps']} steps of 512 byte targets. AdamW betas 0.9 and 0.95, weight decay "
            "0.075, clip norm 1, output dropout 0.1, 5% warmup then cosine to 10% of peak. "
            "Only peak learning rate changes. Same initialization and batch sequence within search. "
            "All measured losses use dropout off. High data reuse can reverse early rankings. ")


def proposal(dataset, history, spent_units, spent_seconds):
    """One fresh menu per round. The first prompt is identical across strategies."""
    used = {p["index"] for rnd in history for p in rnd}
    menu = [i for i in range(len(RATES)) if i not in used]
    check(len(menu) >= 4 and len(used) == 4*len(history), "Repeated or exhausted proposal")
    random.Random(251700 + 100*CORPORA.index(dataset) + len(history)).shuffle(menu)
    shown = []
    for rnd in history:
        values = []
        for p in rnd:
            v = {"lr": RATES[p["index"]]}
            if p["seen"]:
                v["percent"] = p["seen"]
                v["train"] = round(p["train"], 5)
                v["valid"] = round(p["validation"], 5)
            else:
                v["percent"] = 0
            values.append(v)
        shown.append(values)
    prompt = context(dataset) + (
        f"Round {len(history)+1}. Remaining training budget {12-spent_units:.1f} full runs "
        f"and about {round((600-spent_seconds)/10)*10} single-A100 seconds. "
        "Suggest four distinct untried peak rates in order of preference. "
        "Balance promising rates near good completed runs with testing unexplored ranges. "
        "Only some suggestions may finish. Percent denotes training completed. "
        "Less than 100 is censored, not final. Previous rounds, last paid measurement per rate\n"
        + json.dumps(shown, separators=(",", ":")) +
        "\nReply only with four different option letters separated by commas, best first.\n" +
        " ".join(f"{k}={RATES[i]:.5f}" for k, i in zip(LETTERS, menu)))
    return dict(kind="propose", menu=menu, prompt=prompt, count=4, schema=SCHEMA)


def rank_query(dataset, prefixes, rotation, history=None):
    """Only observed front portions are formatted. One output letter per order."""
    order = list(ORDERS[rotation])
    options = []
    for k, i in zip(LETTERS, order):
        p = prefixes[i]
        check(len(p["train"]) == len(p["validation"]) == 5, "Ranking requires a 20% prefix")
        options.append(f"{k} lr={p['row']['lr']:.5f} " + " ".join(
            name + "=" + ",".join(f"{v:.5f}" for v in p[name]) for name in ("train", "validation")))
    completed = [(RATES[p["index"]], round(p["validation"], 5))
                 for rnd in (history or []) for p in rnd if p["seen"] == 100]
    prompt = context(dataset) + (
        "Earlier completed (peak rate, final validation) pairs from this search "
        + json.dumps(completed, separators=(",", ":")) +
        ". Predict which of the next candidates will have the lowest FINAL validation loss. "
        "Values ordered at 0, 5, 10, 15 and 20 percent of the full schedule. "
        "Account for future improvement and overfitting. Reply with the single best letter.\n"
        + "\n".join(options))
    return dict(kind="rank", menu=order, prompt=prompt, count=1, schema=SCHEMA)


def aggregate(draws):
    check(len(draws) == 4, "Four balanced rotations required")
    scores = [0.]*4
    for order, draw in zip(ORDERS, draws, strict=True):
        check(tuple(draw["query"]["menu"]) == order, "Wrong order")
        probs = draw["steps"][0]["probabilities"]
        check(len(probs) == 4 and min(probs) >= 0 and abs(sum(probs)-1) < 1e-5, "Invalid model scores")
        for i, p in zip(order, probs, strict=True):
            scores[i] += p/4
    return sorted(range(4), key=lambda i: (-scores[i], i)), scores


class Qwen:
    """Memoize identical prompts, while charging the full original cost to each user."""
    def __init__(self, root, folder, gpu):
        import torch
        import transformers
        from transformers import AutoTokenizer, AutoModelForCausalLM

        self.directory = Path(root)/"agent"/str(gpu)
        self.directory.mkdir(parents=True, exist_ok=True)
        weights = read(Path(root)/"weights.json")
        check(weights["model"] == MODEL and weights["revision"] == REV and
              sum(k.endswith(".safetensors") for k in weights["sha256"]) == 17, "Missing weight receipt")
        self.identity = dict(weights=file_sha(Path(root)/"weights.json"), model=MODEL, revision=REV,
                             source=file_sha(__file__), gpu=gpu, transformers=transformers.__version__,
                             torch=str(torch.__version__))
        before = time.monotonic()
        verify_folder(root, folder)
        start = time.monotonic()
        self.tok = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            folder, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16,
            use_safetensors=True, device_map={"": "cuda:0"}, attn_implementation="sdpa").eval()
        ids = [self.tok.encode(c, add_special_tokens=False) for c in LETTERS + ","]
        check(all(len(a) == 1 for a in ids) and len(set(a[0] for a in ids)) == len(ids), "Invalid alphabet")
        self.alphabet = [i[0] for i in ids[:-1]]
        self.comma = ids[-1][0]
        torch.cuda.synchronize()
        load_s = time.monotonic()-start
        warm = self._infer(dict(kind="warmup", menu=list(range(4)), count=4, schema=SCHEMA,
                                prompt="Order these options. Reply with four letters separated by commas. A B C D"))
        write_json(self.directory/f"startup-{time.time_ns()}.json", dict(
            **self.identity, elapsed_s=load_s, verify_s=start-before, warmup=warm, ready=now(),
            peak_bytes=torch.cuda.max_memory_allocated(), parameters=sum(p.numel() for p in self.model.parameters())))

    def _infer(self, query):
        import torch
        start = time.monotonic()
        formatted = self.tok.apply_chat_template([dict(role="user", content=query["prompt"])],
            add_generation_prompt=True, tokenize=False, enable_thinking=False)
        tokens = self.tok(formatted, add_special_tokens=False, return_tensors="pt").input_ids.to("cuda")
        n = len(query["menu"])
        check(query["count"] <= n <= 26 and len(set(query["menu"])) == n, "Invalid menu")
        generated, draws, chosen = [], [], []
        cache = None
        ids = tokens
        with torch.inference_mode():
            for j in range(query["count"]):
                # Commas are forced syntax, counted as output and processed in the next forward.
                out = self.model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = out.past_key_values
                scores = out.logits[0, -1].float()
                opts = scores[self.alphabet[:n]]
                if chosen:
                    opts[chosen] = -torch.inf
                probs = opts.softmax(0).tolist()
                mass = float((opts.logsumexp(0)-scores.logsumexp(0)).exp())
                check(all(math.isfinite(p) for p in probs) and math.isfinite(mass), "Nonfinite output")
                pos = probs.index(max(probs))
                chosen.append(pos)
                draws.append(dict(probabilities=probs, allowed_mass=mass, position=pos))
                generated.append(self.alphabet[pos])
                if j+1 < query["count"]:
                    generated.append(self.comma)
                    ids = torch.tensor([generated[-2:]], device="cuda")
        torch.cuda.synchronize()
        answer = self.tok.decode(generated)
        check(answer == ",".join(LETTERS[i] for i in chosen), "Decode mismatch")
        return dict(query=query, answer=answer, steps=draws, choices=[query["menu"][i] for i in chosen],
                    input_tokens=tokens.shape[1], output_tokens=len(generated), prompt_sha256=digest(formatted),
                    elapsed_s=time.monotonic()-start, completed=now(), **self.identity)

    def __call__(self, query):
        path = self.directory/(digest(query)+".json")
        if not path.exists():
            write_json(path, self._infer(query))
        entry = read(path)
        check(entry["query"] == query and all(entry[k] == v for k, v in self.identity.items()), "Call drift")
        return entry
