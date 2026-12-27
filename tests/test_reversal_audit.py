"""Offline integrity tests with synthetic logs, checkpoints, votes and trajectories."""
from datetime import datetime, timedelta, timezone
import math

import pytest

from scripts import reversal_audit as audit, reversal_collect as rc, reversal_dense, reversal_gate as rg
from tdmodel.horizon_metrics import read
from tdmodel.trajectory_collect import file_sha, write_json


def test_file_manifest_exact_and_confined(tmp_path):
    root = tmp_path/"pilot"
    root.mkdir()
    manifest = tmp_path/"pod-files.sha256"
    path = root/"one"
    path.write_bytes(b"test")
    line = file_sha(path)+"  runs/pilot/one\n"
    manifest.write_text(line)
    assert audit.inventory(root, manifest) == {"one": file_sha(path)}
    for text in ("", line+line, line.replace("one", "../one"), line.replace("pilot", "another"),
                 "0"*64 + line[64:]):
        manifest.write_text(text)
        with pytest.raises(ValueError):
            audit.inventory(root, manifest)
    manifest.write_text(line)
    (root/"unlisted").write_text("extra")
    with pytest.raises(ValueError, match="incomplete"):
        audit.inventory(root, manifest)
    (root/"link").symlink_to(path)
    with pytest.raises(ValueError, match="Unsafe"):
        audit.inventory(root, manifest)


def _time(t):
    return (datetime(2026, 1, 1, tzinfo=timezone.utc)+timedelta(seconds=t)).isoformat()


def _wave(root, plan, stage, start, parent=None):
    pre = stage == "prefix"
    folder = root/("prefix" if pre else "final")
    folder.mkdir()
    work, output = rc.allocation(plan), {}
    plan_sha = file_sha(root/"plan.json")
    gate = None if pre else file_sha(root/"gate.json")
    n = 4 if pre else 20
    for worker, batch in enumerate(work):
        log = []
        for j, rid in enumerate(batch):
            t = start+2*j
            row = plan["rows"][rid]
            h, size = row["steps"], row["train_bytes"]
            cp = folder/(rid+".pt")
            cp.write_text(stage+rid)
            data = dict(unit="byte", dataset=row["dataset"], source_sha256="raw", manifest_sha256="manifest",
                        train=dict(bytes=size), validation=dict(bytes=194))
            telemetry = [dict(step=i*h//20, learning_rate=(.55+.45*math.cos(math.pi*(i-1)/19))*row["lr"],
                              gradient_norm=1., weight_norm=1., train_loss=2.) for i in range(1, n+1)]
            updates = h//5 if pre else 4*h//5
            output[rid] = dict(stage=stage, row=row, updates=updates, targets=512*updates, data=data,
                               train_eval_s=.9, elapsed_s=1., created=_time(t), completed=_time(t+1),
                               gpu=rid[3], plan=plan_sha, gate=gate, checkpoint_sha256=file_sha(cp),
                               parent_sha256=None if pre else parent[rid]["checkpoint_sha256"],
                               train=[1.]*(n+1), validation=[2.]*(n+1), telemetry=telemetry)
            write_json(cp.with_suffix(".json"), output[rid])
            for k in ([1] if pre else range(2, 6)):
                log.append(f"{_time(t+k/10)} {stage} {rid} {k*h//5}\n")
        (root/"logs"/f"{stage}-{worker}.log").write_text("".join(log))
    write_json(root/(stage+"-wave.json"), dict(stage=stage, work=work, digest=gate or plan_sha, codes=[0]*8,
               created=_time(start), completed=_time(start+32), seconds=32., devices=2))
    return output


def _vote(query, t):
    return dict(query=query, model=rg.q.MODEL, revision=rg.q.REV, code=file_sha(rg.q.__file__),
                input_tokens=100, output_tokens=1, option_p=[.25]*4, response="A", gpu_s=.05, letter_mass=.9,
                created=_time(t))


def _fixture(root, monkeypatch):
    panels, rows = rc.design()
    corpus = dict(source_sha256="raw", manifest_sha256="manifest", validation=dict(bytes=194),
                  subsets={str(n): dict(bytes=n) for n in rc.SIZES}, split_bytes=dict(validation=194))
    plan = dict(panels=panels, rows=rows, corpora={k: corpus for k in rc.CORPORA}, profiles={},
                sources={"scripts/gap_qwen.py": file_sha(rg.q.__file__)})
    monkeypatch.setattr(rc, "plan_for", lambda root: plan)
    runtime = dict(torch="torch", cuda="cuda", device="device")
    monkeypatch.setattr(audit, "_preflight", lambda *a: ({"0": runtime, "1": runtime}, {}, 0.))
    (root/"logs").mkdir(parents=True)
    (root/"qwen").mkdir()
    (root/"dense").mkdir()
    (root/"logs/weights.log").write_text("model weights\n")
    write_json(root/"weights.json", dict(model=rg.q.MODEL, revision=rg.q.REV, sha256={"model": "weights"}))
    write_json(root/"fitted.json", {})
    plan["weights"] = file_sha(root/"weights.json")
    write_json(root/"plan.json", plan)
    sha = file_sha(root/"plan.json")
    prefix = _wave(root, plan, "prefix", 0)
    context, inputs = {}, {}
    for p, ids in panels.items():
        r = rows[ids[0]]
        context[p] = dict(dataset=rg.TITLES[r["dataset"]], architecture=rg.ARCH[r["architecture"]],
                          **{k: r[k] for k in ("steps", "train_bytes", "parameters")})
        for i in ids:
            inputs[i] = dict(train=[1.]*5, validation=[2.]*5,
                             **{k: rows[i][k] for k in rg.gf.INPUT_KEYS-{"train", "validation"}})
    issued = dict(panels=panels, context=context, plan=sha, inputs=inputs, issued=_time(33), weights=plan["weights"],
                  cpu=dict(reversal_suite_s=.8, gap_suite_s=.2), fit=file_sha(root/"fitted.json"),
                  prefix={f"prefix/{i}.json": file_sha(root/"prefix"/(i+".json")) for i in rows},
                  gaps={i: dict(gap_ratio=2., gap_ridge_no_speed=2.) for i in rows},
                  predictions={i: {m: dict(validation=2., risk=.1) for m in rg.reversal.METHODS} for i in rows})
    write_json(root/"issued.json", issued)
    monkeypatch.setattr(rg, "issue", lambda *args: issued)
    for gpu in ("0", "1"):
        warm = _vote(dict(prompt="Reply A, B, C or D with one letter."), 34)
        write_json(root/"qwen"/f"env{gpu}.json", dict(gpu=gpu, warmup=warm, revision=rg.q.REV,
                                                     seconds=1., torch="torch", transformers="transformers"))
        names = sorted(p for p in panels if p[-1] == gpu)
        (root/"logs"/f"qwen-{gpu}.log").write_text("".join(f"{p} complete\n" for p in names))
        for k, p in enumerate(names):
            votes = [_vote(rg.q.prompt(issued, p, "raw", j), 35+4*k+j) for j in range(4)]
            write_json(root/"qwen"/(p+".json"), dict(issued=file_sha(root/"issued.json"), records=votes, device=int(gpu)))
    gate = dict(rg.seal(root, sha), created=_time(100))
    write_json(root/"gate.json", gate)
    final = _wave(root, plan, "finish", 110, prefix)
    for gpu in ("0", "1"):
        log = []
        for j, i in enumerate(sorted(i for i in rows if i[3] == gpu)):
            t, rec = 150+j, final[i]
            dense = dict(runtime, row=rows[i], run_id=i, data=rec["data"], split="validation", status="completed",
                         worker=int(gpu), gpu=gpu, plan=sha, gate=file_sha(root/"gate.json"),
                         checkpoint_sha256=rec["checkpoint_sha256"], final_sha256=file_sha(root/"final"/(i+".json")),
                         code=file_sha(reversal_dense.__file__), dense_helper_sha256=reversal_dense.DENSE_HELPER_SHA256,
                         replay_helper_sha256=reversal_dense.REPLAY_HELPER_SHA256, primary_exact=True, primary_targets=8192,
                         context_length=64, validation=2., train=1., validation_bytes=194, count=192, chunks=3,
                         excluded_initial_bytes=1, excluded_trailing_bytes=1, loss=1.9, batch_size=8, unit="nats/byte",
                         started=_time(t), completed=_time(t+.8), elapsed_s=.8, dense_elapsed_s=.5)
            write_json(root/"dense"/(i+".json"), dense)
            log.append(f"{_time(t+.9)} {i} reversal dense validation complete\n")
        (root/"logs"/f"dense-{gpu}.log").write_text("".join(log))


def test_end_to_end_and_tamper(tmp_path, monkeypatch):
    root, report = tmp_path/"pilot", tmp_path/"report"
    report.mkdir()
    _fixture(root, monkeypatch)
    (report/"pod-files.sha256").write_text("".join(
        f"{file_sha(p)}  runs/pilot/{p.relative_to(root)}\n" for p in root.rglob("*") if p.is_file()))
    audit.main([str(root), str(report)])
    doc = read(report/"audit.json")
    assert (doc["completed"], doc["dense_exact"], doc["checkpoints"]) == (128, 128, 256)
    actual, replay = doc["compute"]["actual"], doc["compute"]["replay"]
    assert actual["targets"] == 251658240 and actual["training_wave_gpu_s"] == 128
    assert actual["qwen"]["count"] == 128 and actual["qwen"]["usage"]["input_tokens"] == 12800
    assert replay["k2"]["targets"]*5 == actual["targets"]*3
    assert replay["k1"]["targets"]*5 == actual["targets"]*2
    assert replay["k1"]["standalone_numeric"]["input_tokens"] == 0
    assert read(report/"trajectories.json")["R000a"]["dense"] == 1.9
    assert read(report/"scores.json")["events"]["positives"] == 0
    a, b = (read(root/key/"R000a.json") for key in ("prefix", "final"))
    b["train"][4] += .1
    with pytest.raises(ValueError, match="Resume"):
        audit._resume(a, b)
    b["train"][4] -= .1
    row = read(root/"dense/R000a.json")
    with pytest.raises(ValueError, match="Dense endpoint"):
        audit._dense_row(dict(row, count=193), b, audit.inventory(root, report/"pod-files.sha256"), 194, row)
    vote = read(root/"qwen/R000.json")["records"][0]
    with pytest.raises(ValueError, match="Qwen"):
        audit._vote(dict(vote, response="D"), vote["query"], vote["code"])
    with pytest.raises(ValueError, match="Log"):
        audit._log(root/"logs/prefix-0.log", [])
    with pytest.raises(ValueError, match="elapsed time"):
        audit._elapsed(dict(a, elapsed_s=20.))
