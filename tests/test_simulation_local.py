import json
import re
import pytest
from scripts.simulation_local import task, grammar, decode, ARMS, ORDERS
from tdmodel.simulation_collect import design


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(map(ord,text))


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("order", ORDERS)
def test_local_prompt_receives_exact_support(arm,order):
    rows = design()
    panels = {p:[r["run_id"] for r in rows if r["panel"]==p] for p in "ABCD"}
    data = dict(panels=panels, inputs={r["run_id"]:dict(r,loss=[6,4,3,2,1],secret=99999) for r in rows},
                shortlists={"screen":{p:ids[-2:] for p,ids in panels.items()}},
                forecasts={k:{r["run_id"]:[2]*16 for r in rows} for k in
                           ("adaptive","prefix_power","gain_ridge","gain_neighbors")})
    for panel in panels:
        query = task(data,arm,order,panel)
        allowed = panels[panel][-2:] if arm.startswith("short") else panels[panel]
        assert set(query["mapping"].values()) == set(allowed)
        assert "99999" not in query["prompt"]
        assert ("estimates" in query["prompt"]) == arm.endswith("assisted")
        ids = grammar(CharacterTokenizer(),query["ids"])
        assert ids.count(-1) == 5*16*len(allowed)
        answer = "".join("1" if i==-1 else chr(i) for i in ids)
        assert len(re.findall(r"1\.1111",answer)) == 16*len(allowed)
        assert set(json.loads(answer)) == set(query["ids"])
        assert decode(answer,query["mapping"]) == {rid:[1.1111]*16 for rid in allowed}
