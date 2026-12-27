"""Offline proposal and matched ranker. The public API consumes a sealed prefix-only bundle."""
import json
from pathlib import Path
import sys
import os
import time

from scripts.transfer_qwen import load_model, infer, REV, MODEL
from tdmodel.horizon_collect import now
from tdmodel.horizon_metrics import read, check
from tdmodel.trajectory_collect import file_sha, write_json

# Balanced order and first-order carryover across four presentations.
ORDERS=((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))
ARMS=("raw","advice","design")
LETTERS="ABCD"


def prompt(issued,p,arm,j):
    check(arm in (*ARMS,"estimate") and 0<=j<4,"Invalid arm")
    ids=[issued["panels"][p][i] for i in ORDERS[j]]
    spec=issued["context"][p]
    context=(f"Choose a training configuration for a two-layer {spec['architecture']} byte language model, "
             f"{spec['parameters']} parameters, on {spec['dataset']} ({spec['train_bytes']} training bytes). "
             f"Train {spec['steps']} updates of 512 byte targets each, context 64, with AdamW, weight decay 0.075, "
             "betas 0.9 and 0.95, clip norm 1, output dropout 0.1, 5% warmup. Flat stays at the peak rate, "
             "cosine decays to 10% of peak. Same seed and batches. Minimize final validation NLL in nats per byte. ")
    menu={}
    for letter,rid in zip(LETTERS,ids):
        row=issued["inputs"][rid]
        item=dict(peak=row["lr"],schedule=row["schedule"])
        if arm!="design":
            for name in ("train","validation"):
                item[name]=[round(z,5) for z in row[name]]
            if arm!="estimate":
                estimate=issued["forecasts"]["gap_ensemble"][rid]["validation"] if arm=="advice" else 0.
                item["external_estimate"]=f"{estimate:.5f}"
        menu[letter]=item
    if arm!="design":
        context+=("Dropout-free train and validation loss are shown at 0, 5, 10, 15 and 20 percent. "
                  "Consider the learning speed, generalization gap, possible overfitting and future schedule. ")
        if arm!="estimate":
            context+=("External estimate is an optional statistical prediction of final validation loss, "
                      "possibly unreliable on the new task. Zero means missing. ")
    if arm=="estimate":
        context+="Predict all four FINAL validation losses. Reply as a JSON array in A,B,C,D order, four decimal places. "
    else:
        context+="Choose the option most likely to have the lowest final validation loss. Reply with one letter A, B, C or D. "
    return dict(panel=p,arm=arm,order=j,ids=ids,prompt=context+json.dumps(menu,separators=(",",":")))


def choice(model,tokenizer,q):
    import torch
    begin=time.monotonic()
    text=tokenizer.apply_chat_template([{"role":"user","content":q["prompt"]}],tokenize=False,
                                       add_generation_prompt=True,enable_thinking=False)
    inputs=tokenizer(text,return_tensors="pt",add_special_tokens=False).to("cuda")
    keys=[tokenizer.encode(c,add_special_tokens=False) for c in LETTERS]
    check(all(len(x)==1 for x in keys),"Invalid labels")
    with torch.inference_mode():
        y=model(**inputs,use_cache=False,logits_to_keep=1).logits[0,-1].float()
        options=y[[x[0] for x in keys]]
        prob=options.softmax(dim=-1).tolist()
        mass=float(torch.exp(torch.logsumexp(options,0)-torch.logsumexp(y,0)))
    torch.cuda.synchronize()
    return dict(query=q,option_p=prob,letter_mass=mass,response=LETTERS[prob.index(max(prob))],
                input_tokens=int(inputs.input_ids.shape[1]),output_tokens=1,gpu_s=time.monotonic()-begin,
                model=MODEL,revision=REV,created=now(),code=file_sha(__file__))


def main(root,gpu,digest):
    check(os.environ["CUDA_VISIBLE_DEVICES"]==str(gpu),"GPU mismatch")
    check(file_sha(root/"issued.json")==digest,"Different issue")
    issued=read(root/"issued.json")
    check(issued["sources"]["scripts/gap_qwen.py"]==file_sha(__file__),"Ranker drift")
    check(file_sha(root/"weights.json")==issued["weights"] and read(root/"weights.json")["revision"]==REV,
          "Weight drift")
    out=root/"qwen"
    model,tok,env=load_model(Path("model"))
    warm=choice(model,tok,dict(prompt="Reply A, B, C or D with one letter."))
    write_json(out/f"env{gpu}.json",dict(env,warmup=warm))
    for p in sorted(issued["panels"]):
        if int(p[-1])!=gpu:
            continue
        results=[]
        for j in range(4):
            arms=ARMS if (j+gpu)%2==0 else ARMS[::-1]
            for arm in arms:
                results.append(choice(model,tok,prompt(issued,p,arm,j)))
        for j in (0,2):
            results.append(infer(model,tok,prompt(issued,p,"estimate",j)))
        write_json(out/(p+".json"),dict(issued=digest,device=gpu,records=results))
        print(p,"complete",flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
