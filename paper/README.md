# Can past experiments help an AI agent design a better training recipe?

**Two-page NeurIPS-style preprint** — [Read the PDF](trace-forecast.pdf), [suggest edits in Word](trace-forecast.docx), [read the Markdown](trace-forecast.md), [edit the LaTeX](trace-forecast.tex) or [upload the bundle to Overleaf](trace-forecast.zip). Track Changes is on in Word. The Word and Markdown copies are separate, so carry accepted edits into each format.

We ask what an AI research agent can learn from past training runs. The opening example follows a decision on *War and Peace*. The second page tests whether a forecast helps Qwen write and revise a recipe. The preprint uses the project’s NeurIPS 2025 style. It does not indicate submission or acceptance.

Rebuild from the repository with `cd paper && tectonic trace-forecast.tex`. The [figure script](trace_figures.py) reads the original schedule decisions and learning curves for Figure 1 and the [two-start validation means](../reports/recipe-2027-01-01/revision-validation.csv) for Figure 2. Each plot starts at the first post-update evaluation and magnifies the last 20% of training. Figure 2 averages over 12 books and shows one standard error on each side of the mean. Table 1 uses the final test split. To regenerate the vector figures for LaTeX and the matching PNGs for Word and Markdown, run `.venv/bin/python paper/trace_figures.py` from the project root with Matplotlib installed. Replace the embedded Word images if the data change. The Overleaf ZIP includes both vector figures, `main.tex` and the style file.

- **Recipe design and revision.** The [new study](../reports/recipe-2027-01-01/README.md) covers 12 books, 24 tasks and 195 distinct final recommendations, each trained from scratch twice. The [protocol](../docs/recipe-design.md) separates the strict formatting failure, exploratory draft and revision tests, repeated proposals and fresh training. The [post hoc replay](../reports/recipe-2027-01-01/routing.csv) tests selective advice on these same tasks.
- **Forecasts in the prompt.** Compare `llm_advice` with `llm` in the [32 decisions](../reports/gap-match-2026-12-27/paired-1.json) and [16 decisions with higher reuse](../reports/gap-reuse-2026-12-27/paired-1.json). These are exploratory comparisons. The preselected 50/50 hybrid combined scores outside Qwen. In example G021, compare G021b and G021c in the [predictions](../reports/gap-match-2026-12-27/issued.json), [locked rankings](../reports/gap-match-2026-12-27/gate.json) and [completed runs](../reports/gap-match-2026-12-27/trajectories.json).
- **Forecast accuracy and shortlists.** The [192-trace model](../tdmodel/reversal.py) uses the two studies above as training data. The [128-run evaluation](../reports/reversal-2026-12-27/tables.md) reports the separate training loss and gap forecasts under “train plus gap” and the input control under “recipe only.” These experiments used validation loss.
- **Test loss on fresh fits.** The [six-book search](../reports/retrieval-2026-12-29/README.md) compared Qwen3-32B with two ways to rank its proposals. The [32-recipe search](../reports/scale-2026-12-29/README.md) changed both the tasks and the search procedure. It cannot isolate the effect of adding more recipe choices.

## Earlier paper on experiment budgets

**Four-page white paper** — [Read the PDF](agent-search.pdf), [suggest edits in Word](agent-search.docx), [edit the LaTeX](agent-search.tex) or [upload the source bundle to Overleaf](agent-search.zip). The paper asks how an AI research agent should divide its training budget among competing ideas. Optimizer search is the proof of concept. The [Qwen comparison](../reports/retrieval-2026-12-29/README.md) tests who should rank proposals. A [replay with fresh final fits](../reports/regret-2026-12-29/README.md) tests which runs to finish. The [live campaigns](../reports/firstjob-2026-12-31/README.md) measure the cost of reusing a result without an LLM. Section 7 proposes a test of the full agent.

Track Changes is on in the review copy. Reconcile accepted Word edits in the LaTeX source before rebuilding with `cd paper && tectonic agent-search.tex`. The Overleaf bundle contains the same source as `main.tex` and the preprint style.

**Earlier optimizer-focused draft** — [When Is One Optimizer Search Enough?](optimizer-search.pdf) gives more detail on the [validation replays](../reports/firstjob-2026-12-31/novelty.md) and the [ten-policy study](../reports/matched-2026-12-30/README.md). [Word](optimizer-search.docx) · [LaTeX](optimizer-search.tex) · [Overleaf](optimizer-search.zip)

**When should a research agent reuse an optimizer recipe?** · [Two-page PDF](firstjob.pdf) · [Editable LaTeX](firstjob.tex) · [Overleaf ZIP](firstjob.zip) · [Report](../reports/firstjob-2026-12-31/README.md). The prospective one-pilot test clears the main 50% hurdle and exposes the value of a default selected on previous data. Compile with `cd paper && tectonic firstjob.tex` from the repository root.

**Follow-up on optimizer search** · [Two-page PDF](overnight.pdf) · [Editable LaTeX](overnight.tex) · [Overleaf ZIP](overnight.zip) · [Results, decisions and replication](../reports/overnight-2026-12-30/README.md). Four live studies examine which training recipes to run, how long to run them and whether the cost of calibration pays off. These tests isolate the training controller and make no claims about API savings. Compile with `cd paper && tectonic overnight.tex` from the repository root.

[Main paper PDF](search-elimination-2026-12-29.pdf) · [Editable LaTeX](main.tex) · [Overleaf upload](search-elimination-2026-12-29.zip) · [Cost and loss explorer](../reports/regret-2026-12-29/explorer.html)

**Section 12** tests the [cost of dropping a finalist](../reports/regret-2026-12-29/README.md) on six fresh works. The predictor improved the hybrid's last cut. The six-fit rule remained competitive at lower estimated cost. Run `.venv/bin/python -m scripts.regret_paper` from the project root to check Table 10, the paired results, the reversal example and the source archive. The [earlier ten-page PDF](search-scale-2026-12-29.pdf) and its [Overleaf bundle](search-scale-2026-12-29.zip) are preserved.

[Eight-book study](../reports/agent-2026-12-28/README.md) · [Data reuse study](../reports/exposure-2026-12-28/README.md) · [Frozen blend study](../reports/retrieval-2026-12-29/README.md) · [First-study interactive comparison](../reports/agent-2026-12-28/explorer.html)

**New in Sections 9–11.** The [six-fit study](../reports/scale-2026-12-29/README.md) tested the frozen rule and hybrid on eight further works with models up to 95.94M parameters. The simple rule beat direct Qwen on each of six novels in rate search and came close to Bayesian optimization. Direct Qwen won the larger search over 32 configurations on two nonfiction works. The [decision ledger](../reports/scale-2026-12-29/decisions.csv) contains all 1,208 choices. The [previous seven-page version](search-2026-12-29.pdf), [source bundle](search-2026-12-29.zip) and [frozen blend explorer](../reports/retrieval-2026-12-29/explorer.html) remain available.

Run `.venv/bin/python -m scripts.scale_paper` from the root to check Tables 7–9, Figure 3 and the sensitivity calculations. Run `.venv/bin/python -m scripts.scale_examples` to inspect the rate winners and the 95.94M reversal. See the [replication instructions](../reports/scale-2026-12-29/README.md#reproduction) for a replay against raw records.

The paper follows Qwen3-32B as it proposes learning rates under a fixed search budget. The first study examines a 24-rate menu. The second varies available training text within each book and reports final-fit overruns and a retrospective first-round blend. The third tests that frozen blend end to end on six further works. Across 24 contexts it reduced test loss relative to Qwen ranking by 0.07178 nats per byte. The fixed grid achieved nearly the same loss as the blend at lower estimated cost. A separate ten-fit rule was designed after inspecting the first four works and reused the corresponding fresh test outcomes. The larger-width comparison covers the same two books at both sizes. A second deployment seed set tests budget interruption. Run `.venv/bin/python reports/retrieval-2026-12-29/verify.py --paper` to verify the six-work study, the width comparison and all four budget rows.

The [earlier three-page PDF](main.pdf) and [earlier Overleaf ZIP](td-model-overleaf.zip) cover the eight-book study only. The [proposal](proposal.pdf) and [original source](proposal.tex) preserve the decision rule written before that experiment.

## Edit and check the short paper

Use the built-in LaTeX editor on [main.tex](main.tex), or upload this file and [neurips_2025.sty](neurips_2025.sty) together to Overleaf. All three figures use TikZ. The tables and references are editable in the same TeX file. The NeurIPS preprint style implies no conference submission or acceptance.

From the repository root run `.venv/bin/python -m unittest paper.test_agent` to check the study values. The table has one policy identifier in a TeX comment per row. The checks match the reported decisions to the locked choices, recompute per-strategy cost and training budgets, and compare all displayed rows and the paired plot with the [decision ledger](../reports/agent-2026-12-28/decisions.csv). They also check the [round-three example](../reports/agent-2026-12-28/rounds.csv) against [the measured curves](../reports/agent-2026-12-28/curves.json) and resample the paired book differences for the uncertainty intervals. No training, inference or private snapshot download is needed for these checks.

The primary rule and plan-only comparison used 48 historical groups from the reuse and reversal studies. The exploratory split forecast used 192 historical runs from the gap comparison and reuse studies. The [frozen design](../reports/agent-2026-12-28/freeze.json) preserves the original text. The [study report](../reports/agent-2026-12-28/README.md) covers all 21 strategies, the two retrospective budget cutoffs and the full replay procedure.

Run `PYTHONPATH=. .venv/bin/python reports/exposure-2026-12-28/verify.py --paper` from the repository root for the follow-up. This reconstructs the archived summary from 1,152 decisions, checks the reported intervals and cost comparisons and recomputes the retrospective blend from the two component rankings. The [follow-up report](../reports/exposure-2026-12-28/README.md) lists all 32 strategies and describes a separate optional audit of the raw checkpoint archive.

For the frozen blend, [the protocol](../docs/retrieval-search.md) defines both primary comparisons, the two training sizes, the fixed groups and the budgets. The [main summary](../reports/retrieval-2026-12-29/main/summary.json) covers 408 decisions. This check verifies all three pairs of works, their combined estimates and the eight displayed rows without requiring the separate scale panel.

```sh
PYTHONPATH=reports/retrieval-2026-12-29 .venv/bin/python - <<'PY'
from pathlib import Path
import verify
for pair in ("pair0", "pair1", "pair2"):
    verify.audit(pair)
panel = verify.audit("main")[0]["panels"]["pooled"]
tex = Path("paper/main.tex").read_text()
for policy in verify.HEADLINE:
    assert verify.paper_row(panel, policy) in tex, policy
PY
```

The [ten-fit diagnostic](../scripts/retrieval_shortcut.py) needs the three archived search banks. Its selection step reads final validation from ten full fits. Only after fixing all selections does it check for an identical rate, context and seed in the fresh deployments. Its implied cost excludes CPU selection. This diagnostic cannot show that the rule will match future searches.

## Rebuild the detailed report

The original 16-page study, *What Is an Early Learning Curve Worth?*, is preserved as [technical-report.tex](technical-report.tex) and [technical-report.pdf](technical-report.pdf). Run `tectonic technical-report.tex` here with the other sources and generated fragments in place. This document records the earlier research question and its proposed follow-up. The commands below check its supporting material and do not rewrite the short paper.

* [technical-report.tex](technical-report.tex) contains the title, author, abstract and introduction.
* [pilot-design.tex](pilot-design.tex), [pilot-results.tex](pilot-results.tex) and [pilot-controls.tex](pilot-controls.tex) cover the first study, primary failure and retrospective controls.
* [new-results.tex](new-results.tex) describes the A–D transfer experiments, their primary comparison and exploratory rankers. [trajectory.tex](trajectory.tex) separates replayed forecasts from prospective ones. [trajectory-note.tex](trajectory-note.tex) examines a failure on long runs.
* [grid.tex](grid.tex) reports the shifted grids. [cross.tex](cross.tex) covers the final holdout. [reuse.tex](reuse.tex) tests the selected rate on the second seed in replay.
* [discussion.tex](discussion.tex) covers costs, related research and the proposal. [appendix.tex](appendix.tex), [transfer-appendix.tex](transfer-appendix.tex) and [references.bib](references.bib) supply the protocol, timing, controls and bibliography.

The unmodified [NeurIPS 2025 style](neurips_2025.sty) comes from the [official archive](https://media.neurips.cc/Conferences/NeurIPS2025/Styles.zip) linked by the [conference](https://neurips.cc/Conferences/2025/CallForPapers). Its SHA256 is `67a960f35da6fecb5a0ce0202fa400459f4c8bb6c294f1a3fdd82fbbd39244c2`.

## Check the initial pilot

The figure and first-study tables use the tracked [pilot records](../reports/reversal-2026-12-27/README.md). From the repository root with the project environment installed, run

```sh
.venv/bin/python -m paper.pilot
.venv/bin/python -m unittest paper.test_pilot
```

The script confirms the source hashes, reproduces all 19 locked selection policies from their rankings, checks that predictions use prefixes matching the first five measurements, and compares the generated material with the stored files. Use `--write` only to regenerate those derived artifacts deliberately. LaTeX compilation needs no Python, GPU, weights or private data.

[controls.json](generated/controls.json) preserves the two retrospective diagnostics. The feature experiment crosses three training-loss designs with three gap designs. Only the original A/B pair was sealed. With the same design and penalty for both targets, summed fits match a direct ridge prediction to absolute tolerance 1e-10 before serialization. The second diagnostic transfers whole rankings across seeds and books under exactly matched training recipes. The two alternative book donors are averaged with equal weight. All comparisons reuse the pilot outcomes and cannot independently validate a new policy. The diagnostic uses no new training runs. Stored results include coefficients, per-run predictions, decisions, aggregates and input hashes. Floats in the diagnostic file are rounded to ten decimal places.

## Check the transfer studies

From the repository root, use the tracked [A–D records](../reports/portfolio-2026-12-27/) and the same Python environment.

```sh
.venv/bin/python -m paper.portfolio
.venv/bin/python -m unittest paper.test_pilot paper.test_portfolio
```

To refresh the tables, figure and numeric macros, run `.venv/bin/python -m paper.portfolio --write` and rebuild the paper. The generator requires all four series by default. During collection only, append `--panels A B` or `--panels A B C` to produce an explicitly interim draft. Each requested series needs completed audit, selection and path reports. Follow the [replication guide](../docs/portfolio-replay.md) for the upstream commands.

The generator checks file bindings, timing arithmetic and training counts. It recomputes selection metrics from the rankings, paired intervals from the settings, and curve errors from the saved forecasts. It uses replayed trajectories in A and B and original issued trajectories in C and D. The figure and path table use the pointwise median predictor. The best racing control is chosen separately for each series and budget by validation regret. The same schedule supplies the corresponding test loss. Generated files use the prefix `generated/portfolio-`. The source reports are read-only.

## Shifted grids and joint holdout

The E comparison is in `grid.tex`. Its direct inputs are the lower and upper subgroups of `series.E.grid` in [followup.json](../reports/portfolio-2026-12-27/followup.json). The `cross.tex` section covers the independent F choices and separate telemetry analysis. Use `.venv/bin/python -m paper.cross --write` from the project root to regenerate the F table after the [portfolio replay](../docs/portfolio-replay.md). Omit `--write` to verify it. Rebuilding the A–D fragments leaves these later tests intact. The source bundle contains the style, bibliography and all TeX files required for editing. Training artifacts are separate.

## Repeated runs and alert failures

[Seed transfer](reuse.tex) is an exploratory replay using the first seed for selection and the second for evaluation. Run the two post hoc commands at the end of the [local replay](../docs/portfolio-replay.md) before using `python -m paper.reuse`. [Alert failures](alerts.tex) compares the original alert rule with material rank reversals. Run `python -m paper.alerts` for its count table. The generators check the existing fragments by default. Append `--write` to update them. The six individual F failures use the progress and direct pairs in F/gate.json and their observed losses in F/trajectories.json.
