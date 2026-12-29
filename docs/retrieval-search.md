# Can a retrieval forecast improve a fixed-budget search?

This is a prospective engineering pilot. The endpoint is test cross-entropy in nats per byte from a fresh initialization at the rate selected by validation. Lower is better. The primary comparison is the 50/50 rank blend minus Qwen ranking and minus the original fixed grid. Both contrasts must improve for a claim against both controls. Compare with sequential grid and both individual experts as checks. The seven hybrid variants are exploratory, including the primary when ranked after seeing results. Re-test any selected alternative independently before adopting it.

## Design fixed before observing new curves

- Freeze the original predictor source and 304 KB history by hash. Do not update the retrieval library, gap fits, reuse threshold or tie rules from any new outcomes. The 20% inputs end at step 1,280. The model cannot read later checkpoints.
- Use Bleak House and Jane Eyre, Crime and Punishment and Montaigne's essays, then the Iliad and Great Expectations. Each book gets 60,000 and 180,000 training bytes from a nested prefix and the same validation and test splits. Pair the two search seeds across sizes and rates. Use two different deployment seeds per work. All six works are English, including translations. Two works share an author. Report within-work natural repetitions from the corpus audit.
- At width 320 there are 24 contexts, each with 24 full candidate trajectories and 17 strategies. At width 512 repeat the first eight contexts if space and exact restoration permit. The larger model has 4,483,328 parameters versus 1,825,280. Keep that comparison separate. This tests one mixer architecture and learning-rate search only.
- Use the same 6,400 updates of 512 byte targets, 24 rates, FP32 and 20% prefix as the prior study. Validate accelerated training against original eager execution at zero tolerance on each GPU, including optimizer state, RNG, restored continuation and sibling isolation. Run the two seeds on separate GPUs. GPU and seed are confounded within each book. Reuse one profile per device and width.
- Qwen3-32B proposes four rates at a time. Qwen ranking uses four rotations. Both frozen predictors, retrieval-weighted rank blends (25%, 50%, 75%), a hedge preserving both winners, minimax, reuse gating and low-rate protection replace that ranking step. Break equal blend ties by best worst rank and then smaller rate. Additional fixed-slate policies rank the same four options with Qwen, retrieval, split, blend or last visible validation, with no proposal or past-round input. Both grid controls train the same ordered twelve rates in blocks of four or one. See scripts/retrieval_policies.py.
- Search costs at most 600 warm single-A100 seconds and 39,321,600 training targets. Every policy pays its own full call, training, evaluation, decision and estimated checkpoint charges even for shared executions. Only whole funded rounds enter the choice. Separately reserve 110 seconds for one independent fit and test. Retain and flag overruns. Compare actual consumption, input and output tokens, and loss. Imputed dollars = (charged search + deployment seconds) x 4.39 / 7,200. The physical two-GPU bill includes idle and setup time and is separate from the replay estimate.
- Lock source, history, profiles and Qwen receipt before inference. Seal all rates for a pair before any test. Reproduce choices from model receipts and verify checkpoint digests. Average equally within work, then across works. Paired work resampling is descriptive with six works, especially with two works by Dickens. Never count policies or seeds as independent works. Preserve unsuccessful or censored attempts and block automatic continuation after integrity failures.

## Execution

From the clean, committed project run the commands below. Stage the data, history, freezes, profiles and matching source on the GPU host with the pinned Qwen weights verified by scripts.agent_weights. Run scripts.retrieval_fast at both widths on both devices with the matching profile paths. Keep the same interpreter and CUDA environment throughout.

```sh
python -m scripts.retrieval_text
python -m scripts.retrieval_study runs/retrieval-2026-12-29 freeze
CUDA_VISIBLE_DEVICES=0 python -m scripts.retrieval_fast pilot-graph-320/profile0 --width 320 --steps 6400
python -m scripts.retrieval_queue runs/retrieval-2026-12-29
```

Launch detached with a persistent log. The queue checks a process lock, job receipts and disk space. It has no seven-hour cutoff and no cloud power controls. Never start a second worker on the same GPU. Check logs and preserve failures before resuming. The optional scale block requires enough space for every possible unique deployment.
