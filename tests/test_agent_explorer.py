"""Check offline search comparisons on a synthetic ledger with shuffled row order."""
import csv
import hashlib
import json
import shutil
import subprocess

import pytest

from scripts import agent_explorer as explorer


@pytest.fixture
def rows():
    records = []
    for book, name in enumerate(("grant", "kant", "maias")):
        for p, policy in enumerate(("qwen", "high_rp_local", "grid")):
            for n, cap in enumerate((300, 450, 600), 1):
                seconds = 150 * (n + 1) - 10 * p
                records.append(dict(dataset=name, policy=policy, cap=cap, search_seed=book,
                    deploy_seed=100+book, rounds=n, input_tokens=(2-p)*n*100, output_tokens=(2-p)*n,
                    all_train_targets=(2*n+1)*512, search_s=seconds, deploy_s=25,
                    usd=(seconds+25)*4.39/7200, lr=.001*(p+1),
                    test=((2, 3, 4), (1.75, 3, 4.125), (2.25, 3.5, 4.25))[p][book]))
    return records[::2] + records[1::2][::-1]


def build(root, rows):
    with (root/"decisions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    explorer.main([str(root)])
    return (root/"explorer.html").read_text()


def test_pairing_cost_and_budget_views(tmp_path, rows):
    page = build(tmp_path, rows)
    assert "https://" not in page and "http://" not in page and "fetch(" not in page
    data = json.loads(page.split('id="data">', 1)[1].split("</script>", 1)[0])
    assert data["sha256"] == hashlib.sha256((tmp_path/"decisions.csv").read_bytes()).hexdigest()
    assert (data["a"], data["b"]) == ("high_rp_local", "qwen")
    for n, cap in enumerate(("300", "450", "600"), 1):
        panel = data["panels"][cap]
        assert panel["grid"]["summary"]["input_tokens"] == 0
        a = panel[data["a"]]["summary"]
        assert a["input_tokens"] == 300*n and a["output_tokens"] == 3*n
        assert a["test"] - panel[data["b"]]["summary"]["test"] == pytest.approx(-.125/3)
        assert a["usd"] == pytest.approx(3*(150*(n+1)+15)*4.39/7200)
        assert [a[0]-b[0] for a, b in zip(panel[data["a"]]["books"], panel[data["b"]]["books"])] == [
            -.25, 0, .125]


@pytest.mark.parametrize("change", [
    {"input_tokens": -1}, {"test": "nan"}, {"deploy_seed": 0}, {"search_s": 301},
    {"policy": "</script>"}, {"usd": 0}, {"rounds": 9}, {"lr": .002},
])
def test_wrong_or_unpaired_data_rejected(tmp_path, rows, change):
    rows[0].update(change)
    with pytest.raises(ValueError):
        build(tmp_path, rows)


def test_missing_or_duplicate(tmp_path, rows):
    for invalid in (rows[:-1], rows+[rows[0]]):
        with pytest.raises(ValueError):
            build(tmp_path, invalid)


@pytest.mark.skipif(not shutil.which("node"), reason="Optional JavaScript runtime")
def test_browser_arithmetic_and_controls(tmp_path, rows):
    page = build(tmp_path, rows)
    payload = page.split('id="data">', 1)[1].split("</script>", 1)[0]
    code = page.split("<script>", 1)[1].split("</script>", 1)[0]
    harness = """
const assert = require('node:assert/strict');
const nodes = {data:{textContent:DATA}};
const buttons = [600,450,300].map(cap=>({dataset:{cap},setAttribute(k,v){this[k]=v}}));
const document = {getElementById:id=>nodes[id]??={}, querySelectorAll:()=>buttons};
""".replace("DATA", json.dumps(payload))
    checks = """
assert.equal(nodes.score.textContent, 'A wins 1 · B wins 1 · Ties 1');
assert.ok(nodes.books.innerHTML.includes('−0.250000'));
assert.ok(nodes.delta.innerHTML.includes('−0.041667'));
assert.ok(nodes.delta.innerHTML.includes('−900'));
assert.equal(buttons[0]['aria-pressed'],'true');
nodes.swap.onclick();
assert.ok(nodes.delta.innerHTML.includes('+0.041667'));
buttons[1].onclick();
assert.ok(nodes.delta.innerHTML.includes('+600'));
buttons[2].onclick();
assert.ok(nodes.budget.textContent.includes('truncates'));
assert.ok(nodes.delta.innerHTML.includes('+300'));
nodes.a.value='grid';nodes.a.onchange();
assert.equal(nodes.score.textContent, 'A wins 0 · B wins 3 · Ties 0');
nodes.b.value='grid';nodes.b.onchange();
assert.equal(nodes.score.textContent, 'A wins 0 · B wins 0 · Ties 3');
assert.ok(!nodes.books.innerHTML.includes('NaN'));
"""
    subprocess.run(["node", "-"], input=harness+code+checks, text=True, check=True)
