# Compute-Efficient Experimental Search for AI Research Agents

[Three-page proposal](main.pdf) · [Editable source](main.tex) · [Detailed technical report](technical-report.pdf) · [Data and methods](../reports/portfolio-2026-12-27/README.md)

The proposal asks whether a frontier model can use a numerical selector to explore more configurations under a fixed budget. The 640-run study measured selection on predefined grids. The proposed agent trial has no results yet. The earlier Qwen pilot measured ranking only. Both documents use the NeurIPS preprint layout.

## Edit the short paper

Edit [main.tex](main.tex) directly. It contains all text, the figure, table and references. For Overleaf, upload only that file and [neurips_2025.sty](neurips_2025.sty) at the project root. Locally, run `tectonic main.tex` in this directory. After the first build, `tectonic -C main.tex` uses the cached TeX dependencies.

Figure 1 illustrates the cost of search alone. Table 1 adds one full training run on another seed for each strategy. The table summarizes the `ABCDEF` records in [reuse.json](../reports/portfolio-2026-12-27/reuse.json) and [anchors.json](../reports/portfolio-2026-12-27/anchors.json). The [holdout](../reports/portfolio-2026-12-27/F/tables.md) and [earlier ranking pilot](../reports/reversal-2026-12-27/README.md) use different searches and track winner retention. The eight-corpus proposal evaluates the full agent by test loss at equal cost. Its thresholds are prospective design choices.

## Rebuild the detailed report

The original 16-page study, *What Is an Early Learning Curve Worth?*, is preserved as [technical-report.tex](technical-report.tex) and [technical-report.pdf](technical-report.pdf). Run `tectonic technical-report.tex` here with the other sources and generated fragments in place. This document records the earlier research question and its proposed follow-up. The commands below check its supporting material and do not rewrite the short proposal.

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
