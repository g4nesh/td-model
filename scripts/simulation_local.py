"""Run the LLM comparison entirely on the existing pod from verified local weights.

Use the same candidate permutations and numerical information as the proposed
frontier comparison. Each example is one panel. Force only JSON syntax and
decimal format, leaving each digit to the language model. Greedy, no tools.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from scripts.simulation_frontier import ARMS, ORDERS, request, decode, locked
from tdmodel.horizon_collect import now
from tdmodel.horizon_metrics import read, check
from tdmodel.simulation_forecast import PLAN
from tdmodel.trajectory_collect import file_sha, write_json

REV = "40c069824f4251a91eefaf281ebe4c544efd3e18"
MODEL = "Qwen/Qwen3-14B"


def verify(folder):
    repo = read(folder/"repo.json")
    check(repo["sha"] == REV and repo["id"] == MODEL, "Unexpected open-weight source")
    expected = {}
    for file in repo["siblings"]:
        name = file["rfilename"]
        if not name.endswith((".json",".safetensors",".txt","LICENSE")):
            continue
        check(Path(name).name == name, "Invalid model file path")
        path = folder/name
        check(path.stat().st_size == file["size"], "Incomplete model file")
        digest = file_sha(path)
        if "lfs" in file:
            check(file["lfs"]["sha256"] == digest, "Model shard mismatch")
        else:
            header = f"blob {path.stat().st_size}".encode() + bytes(1)
            check(hashlib.sha1(header+path.read_bytes()).hexdigest() == file["blobId"], "Model metadata mismatch")
        expected[name] = digest
    check(sum(name.endswith(".safetensors") for name in expected)==8, "Missing model files")
    return expected


def task(issued, arm, order, panel):
    data = request(issued,arm,order)
    pos = data["prompt"].index('[{"panel":')
    row = next(p for p in json.loads(data["prompt"][pos:]) if p["panel"] == panel)
    links = {r["id"]:data["mapping"][r["id"]] for r in row["candidates"]}
    prompt = data["prompt"][:pos]+"Use exactly four decimal places and the given order. "+json.dumps(row,separators=(",",":"))
    return dict(arm=arm, order=order, panel=panel, ids=list(links), mapping=links, prompt=prompt)


def grammar(tokenizer, ids):
    # -1 denotes an unconstrained digit. No unconditional values or bounds from observed outcomes.
    encode = lambda s: tokenizer.encode(s, add_special_tokens=False)
    tokens = encode("{")
    for i, alias in enumerate(ids):
        tokens += encode(("," if i else "")+json.dumps(alias)+":[")
        for j in range(16):
            tokens += (encode(",") if j else []) + [-1]+encode(".")+[-1]*4
        tokens += encode("]")
    return tokens+encode("}")


def infer(root, folder, order):
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM
    data = read(root/"issued.json")
    check(data["plan"]==PLAN and file_sha(root/"issued.json")==os.environ["ISSUED_SHA"], "Changed inputs")
    check(read(root/"weights.json")["revision"]==REV, "Missing weights receipt")
    start = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(folder,local_files_only=True,trust_remote_code=False,padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(folder,local_files_only=True,trust_remote_code=False,
        use_safetensors=True,dtype=torch.bfloat16,device_map={"":"cuda:0"}).eval()
    digits = [tokenizer.encode(str(i),add_special_tokens=False) for i in range(10)]
    check(all(len(x)==1 for x in digits), "Wrong tokenizer")
    allowed = torch.tensor([x[0] for x in digits],device="cuda")
    for short in (False,True):
        batch = [task(data,arm,order,panel) for arm in ARMS if arm.startswith("short")==short
                 for panel in data["panels"]]
        prompts = [tokenizer.apply_chat_template([dict(role="user",content=q["prompt"])],tokenize=False,
                   add_generation_prompt=True,enable_thinking=False) for q in batch]
        inputs = tokenizer(prompts,padding=True,return_tensors="pt",add_special_tokens=False).to("cuda")
        rules = [grammar(tokenizer,q["ids"]) for q in batch]
        check(all(len(x)==len(rules[0]) for x in rules), "Different formats")
        fixed = torch.tensor(rules,device="cuda")
        width = inputs.input_ids.shape[1]
        class Decimal:
            def __call__(self,input_ids,scores):
                token = fixed[:,input_ids.shape[1]-width]
                best = allowed[scores.index_select(1,allowed).argmax(1)]
                chosen = torch.where(token<0,best,token)
                return scores.fill_(-torch.inf).scatter_(1,chosen[:,None],0.)
        begin = time.monotonic()
        with torch.inference_mode():
            output = model.generate(**inputs,do_sample=False,max_new_tokens=fixed.shape[1],
                logits_processor=[Decimal()],pad_token_id=tokenizer.pad_token_id,use_cache=True)
        answers = tokenizer.batch_decode(output[:,width:],skip_special_tokens=False,clean_up_tokenization_spaces=False)
        elapsed = time.monotonic()-begin
        for q, answer, length in zip(batch,answers,inputs.attention_mask.sum(1).tolist(),strict=True):
            target = root/"qwen"/f"{q['arm']}-{order}-{q['panel']}.json"
            write_json(target,dict(query=q,answer=answer,input_tokens=length,output_tokens=fixed.shape[1],
                       batch_size=len(batch),batch_seconds=elapsed,created=now(),issued=os.environ["ISSUED_SHA"],
                       gpu=os.environ["CUDA_VISIBLE_DEVICES"],revision=REV,transformers=transformers.__version__,
                       code=file_sha(__file__),model=MODEL,order_elapsed_s=time.monotonic()-start))
            decode(answer,q["mapping"])
        print(now(), order, short, elapsed, flush=True)


def summarize(root, issued):
    predictions, receipts, usage, draws = {}, {}, {}, {}
    for arm in ARMS:
        samples = []
        tokens = dict(candidates=0, input_tokens=0, output_tokens=0)
        for order in ORDERS:
            sample = {}
            for panel in issued["panels"]:
                path = root/"qwen"/f"{arm}-{order}-{panel}.json"
                result = read(path)
                query = task(issued,arm,order,panel)
                check(result["query"] == query and result["issued"] == file_sha(root/"issued.json")
                      and result["revision"]==REV and result["code"] == file_sha(__file__), "Local inference drift")
                receipts[path.name] = file_sha(path)
                sample.update(decode(result["answer"],query["mapping"]))
                tokens["candidates"] += len(query["ids"])
                for key in ("input_tokens","output_tokens"):
                    tokens[key] += result[key]
            samples.append(sample)
        check(set(samples[0])==set(samples[1]), "Candidate mismatch")
        name = "qwen_"+arm
        predictions[name] = {rid:np.mean([s[rid] for s in samples],axis=0).tolist() for rid in samples[0]}
        draws[name] = samples
        usage[name] = tokens
    return dict(model=MODEL,weights=file_sha(root/"weights.json"),revision=REV,receipts=receipts,
                settings="BF16, greedy, thinking off, constrained JSON 0.0000 to 9.9999, one panel per prompt",
                orders=list(ORDERS),predictions=predictions,usage=usage,draws=draws)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("stage",choices=("verify","infer","gate"))
    parser.add_argument("--model",type=Path,default=Path("model"))
    parser.add_argument("--order",type=int,choices=ORDERS)
    a = parser.parse_args()
    if a.stage=="verify":
        write_json(a.root/"weights.json",dict(model=MODEL,revision=REV,sha256=verify(a.model)))
    elif a.stage=="infer":
        infer(a.root,a.model,a.order)
    else:
        issued = locked(a.root)
        write_json(a.root/"qwen.json",summarize(a.root,issued))
        write_json(a.root/"gate.json",dict(plan=PLAN,prefix=issued["prefix"],forecasts=file_sha(a.root/"issued.json"),
                   frontier=file_sha(a.root/"qwen.json"),locked=now(),
                   comparison="Qwen3-14B on pod. The frontier field binds this local substitute. No external GPT call with experiment data."))
