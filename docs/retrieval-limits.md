# How much search is enough?

This is an exploratory follow-up after observing the width-320 main results. We will evaluate the validation incumbents after 3, 6, 9 and 12 full training runs' worth of targets. This asks what would have happened if we had to stop early. All Qwen calls saw the original 12-fit allowance. We are not testing how an agent would plan around an announced smaller budget.

Use the three completed width-320 pairs and the same 600-second search ceiling. Take only whole rounds within each target ceiling. A screen of four with two completions costs 2.4 fits. The sequential grid gets one complete fit per round. It follows the same ordered list as the original grid. Omit the four-at-a-time version because no round fits under three. Add the exploratory reuse rule as a control, using its first k fits in panel order and ascending order inside the selected pair, at most ten. This policy's search cost counts full fits with no CPU selection charge. The comparison shares caps, with different actual spending. Report that difference.

Lock every choice first. Deploy from initialization with seed 902000 plus twice the book index plus the replica index. Within a context share deployment of the same rate across policies and budgets, charging it to each separately. Keep the 110-second reserve and report any overrun. Replicas and budgets are repeated measures. Reusing test bytes on these six books provides evidence about seed sensitivity only. The larger mixer has a separate evaluation.

Run after the original queue completes, from its existing root, with both A100s available.

```sh
python -u -m scripts.retrieval_limits runs/retrieval-2026-12-29
python -m scripts.retrieval_limits_report runs/retrieval-2026-12-29 reports/retrieval-2026-12-29
```

The runner checks both original GPU profiles, replays and hashes the original decisions, writes separate choices under each pair's limits directory and preserves the original checkpoints. It validates the new test split, seed, training cost, checkpoint and parent bindings before publishing any outcomes. The new fits measure test quality under the replay. They do not measure an end-to-end online speedup.
