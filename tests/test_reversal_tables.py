from scripts import reversal_cost, reversal_diagnostics, reversal_onset, reversal_tables
from scripts.reversal_explorer import POLICIES
from scripts.reversal_score import score
from tdmodel.trajectory_collect import write_json
from tests.test_reversal_score import fixture


def test_all_policies_in_tables(tmp_path):
    plan, gate, curves = fixture()
    for name in POLICIES:
        gate["rankings"].setdefault(name,plan["panels"])
    gate["usage"]={p:dict(input_tokens=2,output_tokens=1,gpu_s=.1) for p in plan["panels"]}
    waves={s:dict(seconds=50) for s in ("prefix","finish")}
    costs={f"k{k}":reversal_cost.evaluate(plan,gate,curves,waves,k) for k in (1,2)}
    write_json(tmp_path/"cost.json", dict(costs,gate="sha",definitions=[]))
    write_json(tmp_path/"audit.json", dict(gate="sha",status="passed"))
    write_json(tmp_path/"scores.json",score(plan,gate,curves))
    write_json(tmp_path/"diagnostics.json",reversal_diagnostics.diagnostics(plan,gate,curves))
    timing=reversal_onset.summarize({r:dict(static=[0.]*15) for r in curves},curves)
    write_json(tmp_path/"timing.json",dict(timing,definition="synthetic"))
    output=reversal_tables.render(tmp_path)
    for method in POLICIES.values():
        assert method in output
    assert "Direct metadata" in output and "Supplementary timing" in output
    count=0
    for line in output.splitlines():
        if not line.startswith("|"):
            count=0
            continue
        count=count or line.count("|")
        assert count==line.count("|")
