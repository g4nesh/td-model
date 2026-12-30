# One calibrated optimizer with local weight averaging

Decided after the 25.96M transfer study and before inspecting outcomes of
the 10.82M cold-start campaign. Keep its 26 books, use the first 180,000
training bytes per work, new seeds, 25.96M SwiGLU, same original schedule.
The authors are new to the larger model. This study shares 24 evaluation
works with the cold-start campaign. It adds no further independent authors.
The earlier probe at this scale frequently promoted low rates while the
broad six favored fast AdamW recipes, especially at 180,000 bytes.

On each of two seeds run six rates on each of two calibration works with
two-check patience. Minimize mean best raw validation across those works,
tie by smaller rate. Freeze before any holdout evaluation. Each learned
arm pays for both searches and selection once over the next 24 jobs.
Use measured device seconds and actual processed targets. Time includes
training, validation, weight management, locking and scoring the selected
model. Exclude preflight, shared device and data preparation, archiving
and the earlier research program. No language model in the loop.

* singleAvg, primary. Run just the predicted recipe for the full 1,600
  steps. At each 80-step check score current weights and the uniform
  averages of the last two and last three checkpoints as available.
  Restore raw weights before continuing. Keep the lowest validation loss.
* wide6 and wideAvg, required references. Use the same six rates as in
  the cold-start study and two misses of raw validation patience, to keep
  training work identical between controls. The second also scores the
  same weight averages at every purchased step. Retain the best paid
  checkpoint across all rates. Averaging never crosses models or seeds.
* single, diagnostic. Same as singleAvg using only raw checkpoints.
* defaultAvg, diagnostic. Same averaging but fix AdamW at 0.0026, weight
  decay 0.075, chosen after transfer results. No calibration charge.

Randomize method order and share initialization and minibatches within
each comparison. Run every method independently. Break validation ties
by recipe index, earlier step and shorter averaging window. Lock choices
before test scoring. Match all overlapping trajectories and scores.
Average seeds within work. Require all three one-sided 95% paired t
bounds to pass against both references on the same 24 works. Bound mean
loss change below +0.005 nats per byte and candidate cost minus half of
reference cost at most zero for both time and training targets. Report
the zero-loss threshold separately. Inference is conditional on the two
calibrations. No joint inference with the other studies.
