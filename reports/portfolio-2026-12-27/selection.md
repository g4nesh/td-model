# Selecting one contender before the joint holdout

This secondary contrast was specified after reading A–E, while F prefixes were running. The F primary remains the D-selected progress predictor. The table below is a discovery analysis using the 80 C/D/E menus where the 18 path models had issued estimates ahead of continuation. Every menu is weighted equally. Scores in nats per byte compare with finishing all rates and deploying the validation winner. Choosing the best observed method at each budget introduces optimism.

| Training fraction | Lowest mean validation regret at this budget | Mean regret | Test difference | Winners retained |
|---|---|---:|---:|---:|
| 25% | Direct historical neighbors | 0.01349 | +0.01211 | 52/80 |
| 40% | Neighbor gain | 0.01188 | +0.01062 | 52/80 |
| 50% | Direct lowest and highest | 0.00508 | +0.00309 | 48/80 |
| 60% | Split path forecast | 0.00455 | +0.00355 | 61/80 |

Freeze the comparison between the split path forecast (`traj_split`) and using the lowest and highest rates directly (`direct_rp_fixed_14`). Compare also with `early` at the same 60% budget. The path model learns changes in training loss and changes in the generalization gap separately at each of 16 future times from 320 runs. This differs from the older split endpoint forecast (`reversal_split`). The goal on F is lower mean validation regret than both alternatives, with no worse mean test difference than the static pair. Report ranking, winner count and costs even when that criterion fails. Treat this as a secondary check on a single small holdout. No new parameters or routing based on F outcomes.
