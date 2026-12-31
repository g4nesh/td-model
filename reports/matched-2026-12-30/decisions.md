# Design choices and alternatives

These are implementation and reporting decisions for the [matched experiment](README.md). The [original plan](../../docs/matched-search.md) governs the prospective comparison.

| Decision | Alternatives considered | Reason |
|---|---|---|
| Freeze the ranking rule first, then fit and lock it on two new books per model and repetition | Copy smaller-model rankings unchanged, fit on the target works | The earlier proposal specified a calibration procedure. Refitting on separate books tests that procedure at a new scale. |
| Use eight 640-wide SwiGLU blocks and ten 768-wide GELU blocks | One larger model, additional seeds on the earlier sizes | Two configurations test whether one default transfers. Their differences are confounded. |
| Use 24 fresh held-out authors and two repetitions with 180,000 training bytes each | More repetitions on fewer books, a new domain | Preserve the previous experimental setting while varying authors and scale. The result is conditional on domain and reuse. |
| Test two selected recipes as primary and seven variations as diagnostics | Make one fit primary, choose the winner after seeing results | Protect the original comparison and show how much the second fit adds. |
| Give both controls and all variations the same raw, two- and three-checkpoint choices | Last checkpoint only, exponential moving average | Compare menu selection with matched deployment choices. |
| Keep the raw-loss patience rule and 80-update evaluation interval | Stop on averaged loss, always run all 1,600 steps | Isolate the ranking change. Record caps as explicit variants. |
| Randomize execution order within each paired job and run every arm independently | Reuse overlapping curves, time only the survivors | Capture actual computation, including discarded fits. Use one worker per GPU for comparable timing. |
| Measure synchronized time and training targets, check all targets separately | Count fits, infer cost from maximum steps, use only rental time | Early stopping changes fit length, and evaluation consumes measurable time. Report total rental for the instrumented window separately. |
| Require all four comparisons to pass paired upper bounds at zero loss increase | Pool the models, allow +0.005, use point estimates | A pooled result can conceal a failure. Keep the weaker margin visible separately. |
| Keep receipt hashes, traces, rankings, raw data, versions and telemetry | Copy the entire pod, serialize every intermediate model | Reproduce selections while limiting disk use. Weight snapshots existed in RAM during a trial. There are no deployable weight files for these jobs. |
| Compute a hindsight target-count floor and replay one or two required pilots after the live experiment | Add more ranking features, treat a replay as a new live study | Separate structural cost limits from ranking quality. These are diagnostics using the same jobs. |
| Show the four primary comparisons first with selectable detailed rows in a local HTML file | A single pooled chart, a hosted dashboard | Make the reference and model explicit and preserve a portable view that needs no service. |

The fresh GELU evidence motivates a future first-job pilot. The choice to look at that workflow followed the observed agreement between the two-recipe, one-recipe and six-recipe methods. It was never the registered primary test.
