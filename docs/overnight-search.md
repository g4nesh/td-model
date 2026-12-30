# Can a search controller cut the total cost of tuning a Transformer in half?

## Development plan, 30 December 2026 UTC

This is a study of repeated tuning with a known menu. The target is the cost
of a **search and one new fit scored on a reserved test segment**. A decision
based on early observations can be useful even if it cannot forecast the full
training trajectory. This pilot has no language model in the controller.

Use 36 new English-language works by different authors. Separate 12 development
works from 24 confirmation works, half fiction within each. Inspect the
[hash and source catalog](../catalog/overnight-text-20261230/sources.json).
All are Project Gutenberg texts, as in the earlier study. An overlap audit
checked exact 128-byte matches across the new splits and against 177 previous
splits. This cannot establish independence from every prior training source.

Cross two new causal decoders with two twelve-configuration menus on every work.
One uses learned positions, LayerNorm and GELU with width 256 and four blocks.
The other uses rotary positions, RMSNorm and SwiGLU with width 384 and six
blocks. Architecture, size and initialization differ together. Each candidate
uses a shared within-search seed and draws 32 windows of 64 target bytes per
step for 1,600 steps. Evaluate the same 128 train and 128 validation windows
at initialization and each 5% progress boundary. Use fixed Adam or AdamW,
5% linear warmup and cosine decay to 10% of peak. Randomize quartet order by
context. Compare a rate-only menu at AdamW decay .075 with a menu where
each rate quartet has its own optimizer and decay. Thus the latter tests
selection across bundles, without identifying a causal optimizer effect.

**Freeze the adaptive comparator before collecting development data.** Use
the historical regression (SHA256
`97c22b0a079af54870f85db1730e04ee19a4cb4c6acba40cc8be6f7075dce09d`).
At 32 or more sampled targets per training byte use the lower two rates of
each quartet, otherwise use the middle two. Pick one per quartet by predicted
loss difference. Start with two predictions, dropping the worst on comparable
bundles and the third on incomparable ones. If the better endpoint rises
more than 0.05 nats per byte above its second-half minimum, complete the four
remaining members of the six-fit rule. Always choose by final validation loss.

Development runs every configuration to completion without test scoring.
Leave one work out at a time, including all its contexts, when developing
history-based selectors. Freeze the trained selector, decision rules and
live confirmation plan before any confirmation fits. Lock choices before
opening test outcomes. Report the paired change in test loss, the time and
target ratios against both six-fit reuse and GP expected improvement, and
a separate comparison with the fixed grid. Require a one-sided bound below
+0.005 nats per byte as in the preceding study and report evidence at zero
separately. Resample or average at work level. Include all attempts and
account separately for the one-time cost of developing the selectors.
