from copy import deepcopy

import numpy as np
import pytest

from scripts.simulate_prefix import REPORT, simulate
from tdmodel.horizon_metrics import read


def test_single_prefix_reproduces_stored_trajectories():
    pool=read(REPORT/"issued.json")
    clocks=read(REPORT/"clock.json")["forecasts"]
    blend=read(REPORT/"recalibration.json")["results"]["other_architecture"]["predictions"]["blend_half"]
    for rid,x in pool["inputs"].items():
        original=deepcopy(x)
        output=simulate(x)
        assert original==x
        assert output["cutoff"]==x["steps"]//5
        assert output["query_steps"]==[i*x["steps"]//20 for i in range(5,21)]
        for name,curve in output["trajectory_nll"].items():
            reference = blend if name=="blend_half" else clocks[name] if name in clocks else pool["forecasts"][name]
            np.testing.assert_allclose(curve,reference[rid],rtol=0,atol=1e-10)
            assert output["endpoint"][name]["loss"]==curve[-1]


@pytest.mark.parametrize("change",[{"loss":[1.]*6},{"loss":[True]*5},{"loss":[float("nan")]*5},
                                   {"truth":[]},{"steps":1},{"lr":.1},{"schedule":"unknown"}])
def test_bad_inputs(change):
    with pytest.raises(ValueError):
        simulate(dict(read(REPORT/"example-prefix.json"),**change))
