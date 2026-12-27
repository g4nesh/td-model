"""Offline, complete-inventory verification. Never deserialize experiment checkpoints on the host."""
from datetime import datetime
from pathlib import Path

from scripts.transfer_collect import STAGES, validate
from scripts.transfer_extra import extra_rows
from scripts.transfer_freeze import reproduce
from scripts.transfer_gate import seal
from scripts.transfer_qwen import ARMS, ORDERS
from tdmodel.horizon_metrics import read, check
from tdmodel.trajectory_collect import file_sha
from tdmodel.transfer_cost import allocation

GATE="9e88bb3f784380a9e2c3a9299cc4dfd5bbb08473ab0036aef301b4b997d9be12"


def stamp(s):
    x=datetime.fromisoformat(s)
    check(x.utcoffset() is not None,"Missing timezone")
    return x


def inventory(root,report):
    manifest={}
    for line in (report/"pod-files.sha256").read_text().splitlines():
        sha,path=line.split("  ",1)
        p=Path(path)
        check(p.is_relative_to(root) and ".." not in p.parts and not p.is_symlink() and p not in manifest,
              "Invalid inventory entry")
        check(file_sha(p)==sha,"Pod file mismatch "+path)
        manifest[p]=sha
    check(set(manifest)=={p for p in root.rglob("*") if p.is_file()},"Incomplete inventory")
    for filename in ("freeze.json","weights.json","plan.json","issued.json","gate.json","prefix-wave.json"):
        check(manifest[root/filename]==file_sha(report/filename),"Changed "+filename)
    for name in ("proposal","ranking"):
        for path in (root/name).glob("*.json"):
            check(manifest[path]==file_sha(report/name/path.name),"Changed model record")
    return manifest


def audit_start(root):
    gate=read(root/"gate.json")
    check(file_sha(root/"gate.json")==GATE and {**seal(root),"created":gate["created"]}==gate,"Seal drift")
    lock=read(root/"freeze.json")
    check(lock["replay"]==reproduce(),"Historical reproduction")
    check(lock["corpora"]=={x["dataset"]:x for x in read(root/"data.json")["datasets"]},"Different corpus")
    issued=read(root/"issued.json")
    wave=read(root/"prefix-wave.json")
    check(stamp(lock["created"]) < stamp(wave["created"]) < stamp(wave["completed"]) < stamp(issued["created"])
          < stamp(gate["created"]),"Issue ordering")
    for path in (root/"proposal").glob("?.json"):
        check(stamp(lock["created"])<stamp(read(path)["created"])<stamp(wave["created"]),"Proposal timing")
    for path in (root/"ranking").glob("?-*.json"):
        check(stamp(issued["created"])<stamp(read(path)["created"])<stamp(gate["created"]),"Ranking timing")
    pairs=[]
    for p,ids in issued["panels"].items():
        for a,b in zip(ids[::2],ids[1::2]):
            x,y=[read(root/"prefix"/(rid+".json")) for rid in (a,b)]
            check(x["loss"][:2]==y["loss"][:2] and x["telemetry"][0]==y["telemetry"][0],"Warmup drift")
            pairs.append([a,b])
    check(len(pairs)==12,"Incomplete warmup pairs")
    return gate,lock,issued,pairs


def audit_row(folder,row,plan_sha,stage,corpora,manifest):
    rid=row["run_id"]
    paths=[folder/s/(rid+".json") for s in ("prefix","final","dense")]
    a,b,d=map(read,paths)
    check(a["loss"]==b["loss"][:5] and len(b["loss"])==21 and a["telemetry"]==b["telemetry"][:4]
          and len(b["telemetry"])==20,"Incomplete or inconsistent observations")
    check(a["gate"] is None and b["gate"]==d["gate"]==GATE and b["parent_sha256"]==a["checkpoint_sha256"]
          and a["parent_sha256"] is None and a["plan"]==b["plan"]==d["plan"]==plan_sha,"Receipt drift")
    check(a["row"]==b["row"]==d["row"]==row and a["stage"]=="prefix" and b["stage"]==stage,
          "Different candidate")
    corpus=corpora[row["dataset"]]
    check(a["data"]==b["data"]==d["data"] and a["data"]["manifest_sha256"]==corpus["manifest_sha256"]
          and a["data"]["source_sha256"]==corpus["source_sha256"],"Dataset drift")
    check(a["gpu"]==b["gpu"]==d["gpu"]==str(int(rid[0] in "CD")),"Wrong device")
    check(a["updates"]*5==row["steps"] and b["updates"]==4*a["updates"],"Update count")
    for path,rec in zip(paths,(a,b)):
        check(manifest[path.with_suffix(".pt")]==rec["checkpoint_sha256"] and
              rec["training_tokens"]==rec["updates"]*512 and 0<rec["training_s"]<=rec["elapsed_s"],"Checkpoint/cost")
    check(d["primary_exact"] and d["primary_loss"]==b["loss"][-1] and d["final_sha256"]==manifest[paths[1]]
          and d["checkpoint_sha256"]==b["checkpoint_sha256"] and d["split"]=="validation" and
          d["count"]==((corpus["split_bytes"]["validation"]-1)//64)*64 and
          d["source_sha256"]=={p:file_sha(p) for p in d["source_sha256"]},"Dense replay drift")
    check(stamp(a["created"])<stamp(a["completed"])<=stamp(b["created"])<stamp(b["completed"])<=stamp(d["started"])
          <stamp(d["finished"]),"Run ordering")
    return a,b,d


def verified(root,report):
    manifest=inventory(root,report)
    gate,lock,issued,pairs=audit_start(root)
    plan=read(root/"plan.json")
    extra=root/"extra"
    additions=extra_rows(gate)
    check(file_sha(extra/"plan.json")==gate["plan"] and file_sha(extra/"gate.json")==GATE,"Extra linkage")
    for p,h in plan["profiles"].items():
        record=read(root/p)
        check(manifest[root/p]==h and manifest[(root/p).with_suffix(".pt")]==record["checkpoint_sha256"]
              and stamp(record["finished"])<stamp(read(root/"prefix-wave.json")["created"]),"Profile mismatch")
    waves,stage_map={},{}
    last=stamp(gate["created"])
    for stage in STAGES:
        digest=gate["plan"] if stage=="prefix" else GATE
        _,work=validate(root,stage,digest)
        w=read(root/(stage+"-wave.json"))
        check(w["codes"]==[0]*8 and w["digest"]==digest and w["work"]==work and w["stage"]==stage,"Wave drift")
        if stage!="prefix":
            check(last<=stamp(w["created"])<stamp(w["completed"]),"Wave timing")
            last=stamp(w["completed"])
            for batch in work:
                for i in batch:
                    check(i not in stage_map,"Repeated continuation")
                    stage_map[i]=stage
        waves[stage]=w
    check(stage_map.keys()==plan["rows"].keys(),"Missing continuation")
    ew=read(extra/"wave.json")
    check(ew["digest"]==GATE and ew["codes"]==dict.fromkeys(additions,0) and last<=stamp(ew["created"]),"Extra failure")
    waves["proposal"]={**ew,"work":[[i] for i in additions]}
    before,after,dense={},{},{}
    for i,row in {**plan["rows"],**additions}.items():
        stage=stage_map.get(i,"proposal")
        folder=extra if i in additions else root
        a,b,d=audit_row(folder,row,gate["plan"],stage,lock["corpora"],manifest)
        before[i],after[i],dense[i]=a,b,d
        for key,r in [(stage if i in additions else "prefix",a),(stage,b)]:
            check(stamp(waves[key]["created"])<=stamp(r["created"])<=stamp(r["completed"])<=stamp(waves[key]["completed"]),
                  "Candidate outside wave")
        if i not in additions:
            check(last<=stamp(d["started"]) and stamp(d["finished"])<=stamp(ew["created"]),"Dense timing")
    check(len(list(root.rglob("*.pt")))==66,"Checkpoint count")
    prefix,suffix={},{}
    for stage,w in waves.items():
        spends={i:(before if stage=="prefix" else after)[i] for batch in w["work"] for i in batch}
        if stage=="proposal":
            # Simultaneous extra runs include prefix, suffix, and secondary scoring. Only allocate training spans here.
            training={i:dict(elapsed_s=before[i]["elapsed_s"]+s["elapsed_s"]) for i,s in spends.items()}
            all_s=sum(r["elapsed_s"]+dense[i]["elapsed_s"] for i,r in training.items())
            w={**w,"seconds":w["seconds"]*sum(r["elapsed_s"] for r in training.values())/all_s}
            for i,r in allocation(w,training).items():
                for dest,source in ((prefix,before),(suffix,after)):
                    dest[i]={**source[i],"gpu_s":r["gpu_s"]*source[i]["elapsed_s"]/r["elapsed_s"]}
        else:
            target=prefix if stage=="prefix" else suffix
            target.update(allocation(w,spends))
    proposals={p:read(root/"proposal"/(p+".json")) for p in issued["panels"]}
    rankings={a:{p:[read(root/"ranking"/f"{p}-{a}-{o}.json") for o in ORDERS] for p in proposals} for a in ARMS}
    env={s:[read(root/s/f"env{j}.json") for j in range(2)] for s in ("ranking","proposal")}
    receipt=dict(status="passed",files_verified=len(manifest),manifest=file_sha(report/"pod-files.sha256"),gate=GATE,
                 warmup_pairs=pairs,primary=24,supplement=7,final_replays=len(dense),checkpoints=66,
                 elapsed_collection_s=(stamp(ew["completed"])-stamp(waves["prefix"]["created"])).total_seconds(),
                 historical_replay=lock["replay"],qwen_env=env,training_tokens=sum(x["training_tokens"] for s in
                 (prefix,suffix) for x in s.values()),waves=waves,excluded=[],failed_training_runs=[],
                 sources={p:file_sha(p) for p in ("scripts/transfer_audit.py","scripts/transfer_quality.py",
                          "tdmodel/transfer_cost.py","scripts/transfer_results.py")})
    return issued,gate,prefix,suffix,dense,proposals,rankings,receipt
