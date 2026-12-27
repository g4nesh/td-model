"""Frozen proposal and endpoint-ranking prompts, run locally with offline Qwen3-14B."""
import argparse
import json
import os
from pathlib import Path
import random
import string
import time

from scripts.simulation_local import MODEL, REV, verify
from tdmodel.horizon_collect import now
from tdmodel.horizon_metrics import read, check
from tdmodel.trajectory_collect import file_sha, write_json

PANELS = {
    "A": ("causal_mixer","shakespeare",16000),
    "B": ("causal_mixer","prose",19200),
    "C": ("ema_ssm","prose",16000),
    "D": ("ema_ssm","shakespeare",19200)}
RATES = (.000347,.000479,.000613,.000809,.001187,.001393,.001729,.002069)
DEFAULT = .000971
ORDERS = (107, 233)
ARMS = ("qwen_all","qwen_short","qwen_all_aided","qwen_short_aided")
SCHEDULES = ("flat","cosine")


def context(panel):
    arch,corpus,h = PANELS[panel]
    model = {"causal_mixer":"a causal MLP mixer with triangular temporal weights",
             "ema_ssm":"a gated state-space model with banks of exponential traces"}[arch]
    source = {"prose":"Pride and Prejudice, English prose","shakespeare":"Tiny Shakespeare, English plays"}[corpus]
    return (f"Task: byte language modeling on {source}, using {model}, about 5 million parameters, "
            f"context 64, 512 targets/update, {h} updates. AdamW betas 0.9 and 0.95, weight decay 0.075, "
            "gradient clipping at 1, output dropout 0.1, linear warmup over 5% then constant peak LR "
            "(flat) or cosine to 10% of peak. Lower final validation loss in nats/byte is better. ")


def propose(panel):
    pairs = [dict(lr=x,schedule=s) for x in RATES for s in SCHEDULES]
    random.Random(164201+ord(panel)).shuffle(pairs)
    menu = dict(zip(string.ascii_uppercase,pairs))
    prompt = context(panel)+(
        f"Design one additional training experiment alongside the shared default ({DEFAULT}, cosine). "
        "Pick the peak learning rate and schedule most likely to improve final validation loss. "
        "Return only the capital letter of your chosen configuration. Options in random order: ")+json.dumps(menu)
    return dict(panel=panel,menu=menu,prompt=prompt)


def recipe(panel, letter):
    """Compare with one draw without replacement from exactly the same rate domain."""
    chosen = propose(panel)["menu"][letter]
    rng = random.Random(183170+ord(panel))
    control = dict(lr=rng.choice([x for x in RATES if x!=chosen["lr"]]),schedule=rng.choice(SCHEDULES))
    return chosen,control


def ranking(issued, panel, arm, order):
    check(arm in ARMS and order in ORDERS, "Invalid query")
    sequence = list(issued["panels"][panel])
    random.Random(order+ord(panel)).shuffle(sequence)
    if "short" in arm:
        sequence = [rid for rid in sequence if rid in issued["screen"][panel]]
    features = []
    for rid in sequence:
        x = issued["visible"][rid]
        row = dict(lr=x["lr"],schedule=x["schedule"],loss=[round(y,6) for y in x["loss"]])
        if arm.endswith("aided"):
            row.update(estimate=round(issued["predictions"]["blend_half"][rid][-1],6),
                       error_radius=round(issued["radii"][rid],6))
        features.append(row)
    prompt = context(panel)+(
        "Forecast the FINAL validation loss for each candidate from losses at 0, 5, 10, 15, 20 percent. "
        "The runs share a seed. Return a JSON array of numbers, one per candidate, in the given order, "
        "four decimal places. ")
    if arm.endswith("aided"):
        prompt += "Estimate is a numerical model forecast. Error radius is historical and may fail on new tasks. "
    return dict(panel=panel,arm=arm,order=order,ids=sequence,prompt=prompt+json.dumps(features,separators=(",",":")))


def load_model(folder):
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM
    start = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(folder,local_files_only=True,trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(folder,local_files_only=True,trust_remote_code=False,
             use_safetensors=True,dtype=torch.bfloat16,device_map={"":"cuda:0"}).eval()
    torch.cuda.synchronize()
    return model,tokenizer,dict(seconds=time.monotonic()-start,transformers=transformers.__version__,
                                torch=str(torch.__version__),gpu=os.environ["CUDA_VISIBLE_DEVICES"],revision=REV)


def infer(model, tokenizer, query):
    import torch
    start = time.monotonic()
    prompt = tokenizer.apply_chat_template([dict(role="user",content=query["prompt"])],
                tokenize=False,add_generation_prompt=True,enable_thinking=False)
    inputs = tokenizer(prompt,add_special_tokens=False,return_tensors="pt").to("cuda")
    def one(s):
        tokens = tokenizer.encode(s,add_special_tokens=False)
        check(len(tokens)==1,"Not a single token")
        return tokens[0]
    width = inputs.input_ids.shape[1]
    if "menu" in query:
        ids = [one(s) for s in query["menu"]]
        mask = [-1]
    else:
        ids = [one(str(i)) for i in range(10)]
        mask = [one("[")]
        for j in range(len(query["ids"])):
            if j:
                mask.append(one(","))
            mask += [-1,one("."),-1,-1,-1,-1]
        mask.append(one("]"))
    options = torch.tensor(ids,device="cuda")
    class Constrain:
        def __call__(self,input_ids,scores):
            idx = mask[input_ids.shape[1]-width]
            if idx == -1:
                pick = options[scores.index_select(1,options).argmax(1)]
                return scores.fill_(-torch.inf).scatter_(1,pick[:,None],0.)
            scores.fill_(-torch.inf)
            scores[:,idx]=0.
            return scores
    with torch.inference_mode():
        y = model.generate(**inputs,do_sample=False,max_new_tokens=len(mask),logits_processor=[Constrain()],
                           pad_token_id=tokenizer.pad_token_id,use_cache=True)
    torch.cuda.synchronize()
    result = tokenizer.decode(y[0,width:],clean_up_tokenization_spaces=False)
    elapsed = time.monotonic()-start
    check(y.shape[1]-width==len(mask), "Short decode")
    if "menu" in query:
        check(result in query["menu"],"Unknown proposal")
    else:
        check(len(json.loads(result))==len(query["ids"]),"Bad candidate count")
    return dict(query=query,response=result,input_tokens=width,output_tokens=len(mask),gpu_s=elapsed,created=now(),
                model=MODEL,revision=REV,code=file_sha(__file__))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("stage",choices=("proposal","ranking"))
    parser.add_argument("device",type=int,choices=(0,1))
    parser.add_argument("digest")
    a=parser.parse_args()
    check(str(a.device)==os.environ["CUDA_VISIBLE_DEVICES"],"Wrong device")
    check(file_sha(a.root/"freeze.json")==a.digest and read(a.root/"freeze.json")["sources"]["scripts/transfer_qwen.py"]==file_sha(__file__), "Changed proposal design")
    directory=a.root/a.stage
    check(read(a.root/"weights.json")["revision"]==REV,"Model revision")
    model,tokenizer,env=load_model(Path("model"))
    # Charge cold load and warmup separately from steady-state calls.
    warm=infer(model,tokenizer,dict(prompt="Choose a single letter from A or B.",menu={"A":1,"B":2}))
    write_json(directory/f"env{a.device}.json",dict(env,warmup=warm))
    for panel in list(PANELS)[a.device::2]:
        if a.stage=="proposal":
            write_json(directory/f"{panel}.json",infer(model,tokenizer,propose(panel)))
        else:
            issued=read(a.root/"issued.json")
            check(issued["freeze"]==a.digest,"Different study")
            for i,order in enumerate(ORDERS):
                for arm in (ARMS if i==0 else ARMS[::-1]):
                    q=ranking(issued,panel,arm,order)
                    write_json(directory/f"{panel}-{arm}-{order}.json",infer(model,tokenizer,q))
                    print(panel,arm,order,flush=True)


if __name__=="__main__":
    main()
