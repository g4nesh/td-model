# Does checkpoint averaging make optimizer choices travel across books?

**Assessment.** The [prospective study](README.md) supports a technical white paper about repeated optimizer search. Its strongest evidence concerns the value of a previously tuned default. We have little evidence for a new general-purpose predictor. The pilot bought exactly the same main-campaign models as that default at 29.22% more active time, then lost to it on 11 of 12 stress jobs. Neither comparing with six trials nor using a fixed pair that excludes the historical winner establishes an advantage over current practice.

## A sharper hypothesis

Does averaging the last three checkpoints change how consistently different books select the same optimizer recipe? If it does, a researcher may be able to tune less frequently. The question is relevant even when the best action is to use a fixed default.

We reanalyzed the six-recipe **validation** traces after the experiments. For each recipe, compare its best raw snapshot with its best rolling mean of three weight snapshots, evaluated on identical eligible steps starting at step 240. Rank the six recipes separately under each rule. Count the unordered pairs of different books whose winning recipe agrees. The same recipe can yield different weights across books. The result measures transfer of the optimizer setting, not identity of the models.

| Campaign | Book pairs agreeing with raw weights | With three-checkpoint averaging |
|---|---:|---:|
| Earlier 40M SwiGLU, repetition 1 | 112/276 | 276/276 |
| Earlier 40M SwiGLU, repetition 2 | 127/276 | 276/276 |
| Earlier 71M GELU, repetition 1 | 64/276 | 276/276 |
| Earlier 71M GELU, repetition 2 | 88/276 | 276/276 |
| Fresh 71M GELU, 180,000 bytes | 67/276 (24.3%) | 276/276 (100%) |
| Fresh 71M GELU, 60,000 bytes | 21/66 (31.8%) | 19/66 (28.8%) |

The 24 new main books have raw winner counts of 9, 6, 5 and 4 across four recipes. All 24 choose one recipe with averaging. On the stress panel, exact agreement stays low even though the average validation penalty of transferring another book's choice falls from 0.02237 to 0.00916 nats per byte. Near ties and occasional large losses make agreement alone an incomplete performance metric.

**Boundary.** Book pairs overlap. There are 24 distinct new books and two live pilot decisions across the two new campaigns. The stress panel reuses books and changes seeds, order and campaign length. Raw validation determined stopping in every trial. The comparison holds the available checkpoints fixed within each recipe, while different recipes can stop at different times. At a common cutoff equal to the shortest run within each book, the fresh main panel already has 22 of 24 raw winners at 0.00075. At that cutoff, agreement on the stress panel goes from 19/66 raw to 66/66 averaged. This sensitivity to the observation horizon is a reason to replicate with a fixed schedule. The shortest completed run is only known in hindsight. No new models were trained for this analysis. We did not measure held-out test losses from separate raw-only deployments.

## Closest published work and preprints

* Data-derived defaults and the benefit of individual tuning are established questions. [Probst et al., 2019](https://jmlr.org/papers/v20/18-444.html)
* Learning which settings to try on other tasks, including Transformer language modeling, has precedent. [Metz et al., 2020](https://arxiv.org/abs/2002.11887)
* Tuning expense belongs in the optimizer comparison. [Sivaprasad et al., ICML 2020](https://proceedings.mlr.press/v119/sivaprasad20a.html)
* Low-budget observations can guide transfer across tasks. [Xiao et al., 2022 revision](https://arxiv.org/abs/2106.09179)
* The benefits of weight averaging vary with learning rate. Prior experiments also examine sensitivity to tuning across workloads. [Sanyal et al., 2023](https://arxiv.org/abs/2306.03241) and [Ajroldi et al., 2025](https://arxiv.org/abs/2502.06761)
* Optimizer rankings can reverse during language model pretraining. [Wen et al., 2025, revised 2026](https://arxiv.org/abs/2509.02046)
* The decision to pay for another evaluation has formal treatments in Bayesian optimization. [Xie et al., ICML 2026](https://proceedings.mlr.press/v306/xie26c.html)

This targeted review provides no basis for a priority claim. The narrower contribution worth pursuing is a prospective link between **checkpoint selection, cross-task agreement and the measured return on another search**.

## Decisive follow-up

Hold each book, seed, architecture and training horizon fixed while varying training bytes. Cross raw versus three-checkpoint deployment with the historical default, a first-job pilot and repeated tuning. Score all actual policy deployments on untouched test data. Separate fixed-length runs from patience stops. Add independent pilot campaigns on unseen model families and text domains. Include a competitive, cost-aware alternative. Count every probe, discarded fit and final evaluation. Freeze the test-loss tolerance and cost criterion before starting. For a predictive claim, beat the strong default on a held-out cost and quality trade-off. A reproducible failure to improve on that default can still support a useful empirical paper.

## Reproduce the validation diagnostic

Run this standard-library snippet from the repository root with the [earlier](https://github.com/g4nesh/td-model/releases/tag/matched-search-2026-12-30) and [current](https://github.com/g4nesh/td-model/releases/tag/firstjob-search-2026-12-31) snapshots restored. It never reads test scores.

```python
from collections import Counter
from hashlib import sha256
from itertools import combinations, permutations
from math import comb
from pathlib import Path
from statistics import fmean
import json

def read(p):
    return json.loads(p.read_bytes())

def digest(p):
    return sha256(p.read_bytes()).hexdigest()

def compare(panel, common=False):
    rows = [[], []]
    for record in panel:
        fits = record["receipts"]
        assert set(fits) == set("012345")
        end = min(len(r["validation"]) for r in fits.values())
        losses = [[], []]
        for i in range(6):
            v = fits[str(i)]["validation"]
            steps = range(3, end if common else len(v))
            losses[0].append(min(v[j] for j in steps))
            losses[1].append(min(record["extra"][f"{i}-{5*j}-3"] for j in steps))
        for group, row in zip(rows, losses):
            group.append(row)
    for group in rows:
        winner = [row.index(min(row)) for row in group]
        agree = sum(a == b for a,b in combinations(winner, 2))
        penalty = fmean(group[j][winner[i]] - min(group[j])
                        for i,j in permutations(range(len(group)), 2))
        print(Counter(winner), agree, comb(len(group), 2), round(penalty, 5))

for name, date in [("matched", "2026-12-30"), ("firstjob", "2026-12-31")]:
    root = Path("runs") / f"{name}-{date}"
    summary = read(Path("reports") / root.name / f"{name}.json")
    assert digest(root/"verified.json") == summary["verified"]
    assert digest(root/"sealed.json") == read(root/"verified.json")["sealed"]
    files = read(root/"sealed.json")["files"]
    schedule = read(root/"freeze.json")
    if name == "matched":
        groups = {(m, r): [c for c in schedule["confirmation"] if (c["model"], c["rep"]) == (m,r)]
                  for m in ("s640","g768") for r in (0,1)}
    else:
        groups = {k: schedule[k] for k in ("main", "stress")}
    for label, cases in groups.items():
        panel = []
        assert len(cases) == len({c["dataset"] for c in cases}) == (12 if label == "stress" else 24)
        for c in cases:
            path = f"picks/{c['key']}/wide6.json"
            assert digest(root/path) == files[path]
            panel.append(read(root/path))
        print(label)
        compare(panel)
        print("Common cutoff")
        compare(panel, common=True)
```
