# Retrieval and split forecasts for learning-rate search

[Protocol](../../docs/retrieval-search.md) · [Runner](../../scripts/retrieval_queue.py) · [Frozen policies](../../scripts/retrieval_policies.py) · [Paper](../../paper/main.tex)

## Engineering pilot

One matched 6,400-update fixture per device and width. Timings include setup and checkpoint creation. They exclude the test evaluation. Utilization is the mean of the GPU samples during each benchmark, including startup. This measures the training implementation only. All four original and accelerated terminal states matched at zero tolerance, including sampling, dropout and optimizer state. Each promoted continuation also matched. Both methods used FP32 and the same batch size and LR schedule.

| Mixer width | A100 | Eager seconds | CUDA graph seconds | Speedup | Eager GPU % | Graph GPU % |
|---:|---:|---:|---:|---:|---:|---:|
| 320 | [0](pilots/320/gpu0/comparison.json) | 83.52 | 8.84 | 9.45× | 13.8 | 84.6 |
| 320 | [1](pilots/320/gpu1/comparison.json) | 84.29 | 8.85 | 9.53× | 13.6 | 80.2 |
| 512 | [0](pilots/512/gpu0/comparison.json) | 81.00 | 13.44 | 6.03× | 20.9 | 86.6 |
| 512 | [1](pilots/512/gpu1/comparison.json) | 81.95 | 13.29 | 6.16× | 20.2 | 87.1 |

The pilot used two A100-SXM4-80GB devices, Python 3.12.3, PyTorch 2.8.0+cu129, CUDA 12.9 and NumPy 2.5.4. The original code sampled and dispatched small batches from the CPU. The accelerated version keeps the corpus on device, stages matching CPU random draws and replays the static gradient computation as a CUDA graph. AdamW, learning-rate changes and the decision to stop on nonfinite values remain outside the graph. We changed these together and cannot attribute the gain to any one component.

## Frozen study

The [first](pair0/freeze.json), [second](pair1/freeze.json) and [third](pair2/freeze.json) pairs form the six-work study. The [larger mixer](scale/freeze.json) repeats only the first pair. The SHA-256 of each freeze matched on both computers before collection. The primary 50/50 blend and all other policies share the same earlier history. This tests transfer to new works, with no refitting between batches. The GPU pilot used synthetic fixtures and contains no evidence about selector quality.
