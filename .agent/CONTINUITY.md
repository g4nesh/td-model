[PLANS]
- 2026-11-20T18:06:04Z [USER] Set up the local project and execute experiments on the supplied GPU pod. Use the existing bounded GPU POC protocol (14,400-second orchestrator budget); inspect development signal after profiling before collection.

[DECISIONS]
- 2026-11-20T18:06:04Z [TOOL] Local SSH key was rejected by root@47.47.180.21:19528. User supplied the open RunPod console and instructed use of it. Authenticated web terminal and Jupyter transport work; no SSH/security configuration was changed. Access secrets stay outside Git in a mode-0600 temporary file.
- 2026-11-20T18:06:04Z [TOOL] Use isolated /workspace/td-model-20261120 inside the existing RunPod container, reusing CUDA PyTorch via a project venv. No host system packages installed. Local .venv uses existing bundled Python 3.12 plus zstandard for restoration.

[PROGRESS]
- 2026-11-20T18:06:04Z [TOOL] Previously empty Mac checkout now contains main at 7309f3b from g4nesh/td-model; origin configured. Uploaded exact Git archive to GPU and prepared verified pinned WikiText-2 data. Fresh 48-parent/maximum-288-outcome plan at runs/gpu-poc-20261120. Profiling/collection not yet completed.
- 2026-11-20T18:10:27Z [TOOL] Setup checkpoint 58e264d pushed to main. Profile-small completed in 93.97 s; profile-large in 90.15 s. Development signal check running; collection not started. Remote progress via temporary authenticated Jupyter helper /private/tmp/td-pod.mjs; credentials are separate and must never be printed or committed.
- 2026-11-20T18:15:31Z [TOOL] Supersedes pending profile state: signal check completed in 249.11 s; all three paired seeds gave negative benefit for 0.5x LR and positive for 2x LR, with effects larger than observed paired SD. Gate recorded before held-out outcomes in reports/gpu-2026-11-20/signal-review.json. Full 48-parent/288-branch design at 30% and 60% fits (7,600 s estimate; 9,560 s guarded; 13,965 s remaining). Collection started 18:15:01Z, worker PID 1552 / collector 1556, automatic fixed split/evaluation follows. Monitor PID in remote reports directory; progress.json exposes counts only. Check with `node /private/tmp/td-pod.mjs progress` (network escalation). Do not terminate the pod. Preserve results locally and publish an immutable artifact snapshot when complete.

[DISCOVERIES]
- 2026-11-20T18:06:04Z [TOOL] Pod 134g7erlbb0m8r: idle RTX 4090 (24,564 MiB), driver 595.112.07, Python 3.12.3, torch 2.8.0+cu129, CUDA 12.9 available; 100 GB available container disk. Mac had ~13 GiB free before artifact restoration; track capacity during downloads.

[OUTCOMES]
- 2026-11-20T18:06:04Z [TOOL] GPU-container full suite: 132 passed and 4 subtests; unittest: 35 passed. Protocol validator and package wheel build succeeded. Actual GPU study results remain pending; passing engineering tests are not scientific evidence.
- 2026-11-20T18:10:27Z [TOOL] All 825 archived files (8,252,093,868 bytes) restored and SHA256-verified on the Mac. Receipt copied to reports/gpu-2026-11-20/local-restore-receipt.json. Removed only the reassemblable compressed download after verification; retained restored files, receipt and LFS parts. Mac analysis environment installed; local tests: 122 passed, 10 torch-dependent skips, 4 subtests, one sandbox CPU-count fallback warning. New Dockerfile build unavailable because Docker is absent; GPU provider container and wheel build succeeded.
