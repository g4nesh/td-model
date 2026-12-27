# What Is an Early Learning Curve Worth?

Open [the preprint](main.pdf) or edit [the main LaTeX source](main.tex). This is a working research paper. It uses the NeurIPS preprint layout and makes no claim of submission, review or acceptance.

## Edit and build

From this directory, run `tectonic main.tex`. The first build can fetch standard TeX dependencies. Later builds with the same cache can use `tectonic -C main.tex`. Tectonic 0.17.0 was used for the initial draft. On Overleaf, upload all top-level TeX files, the style and bibliography, and the generated TeX fragments under `generated/`. Select `main.tex` as the main document.

* [main.tex](main.tex) contains the title, author, abstract and introduction.
* [pilot-design.tex](pilot-design.tex), [pilot-results.tex](pilot-results.tex) and [pilot-controls.tex](pilot-controls.tex) cover the first study, primary failure and retrospective controls.
* [new-results.tex](new-results.tex) holds subsequent studies. Keep each later test separate from the pilot used to select its methods.
* [discussion.tex](discussion.tex) covers costs, related research and the proposal. [appendix.tex](appendix.tex) and [references.bib](references.bib) supply the pilot details and bibliography.

The unmodified [NeurIPS 2025 style](neurips_2025.sty) comes from the [official archive](https://media.neurips.cc/Conferences/NeurIPS2025/Styles.zip) linked by the [conference](https://neurips.cc/Conferences/2025/CallForPapers). Its SHA256 is `67a960f35da6fecb5a0ce0202fa400459f4c8bb6c294f1a3fdd82fbbd39244c2`.

## Check the initial pilot

The figure and first-study tables use the tracked [pilot records](../reports/reversal-2026-12-27/README.md). From the repository root with the project environment installed, run

```sh
.venv/bin/python -m paper.pilot
.venv/bin/python -m unittest paper.test_pilot
```

The script confirms the source hashes, reproduces all 19 locked selection policies from their rankings, checks that predictions use prefixes matching the first five measurements, and compares the generated material with the stored files. Use `--write` only to regenerate those derived artifacts deliberately. LaTeX compilation needs no Python, GPU, weights or private data.

[controls.json](generated/controls.json) preserves the two retrospective diagnostics. The feature experiment crosses three training-loss designs with three gap designs. Only the original A/B pair was sealed. With the same design and penalty for both targets, summed fits match a direct ridge prediction to absolute tolerance 1e-10 before serialization. The second diagnostic transfers whole rankings across seeds and books under exactly matched training recipes. The two alternative book donors are averaged with equal weight. All comparisons reuse the pilot outcomes and cannot independently validate a new policy. The diagnostic uses no new training runs. Stored results include coefficients, per-run predictions, decisions, aggregates and input hashes. Floats in the diagnostic file are rounded to ten decimal places.
