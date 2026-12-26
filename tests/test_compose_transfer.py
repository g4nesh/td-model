import pytest
import numpy as np

from scripts.compose_transfer import compose


def test_missing_cell_and_additive_gap():
    src = {cell:[dict(cell=cell,lr=lr,prefix=[v]*4,future=[v]*19,schedule="flat")
                 for lr in (.001,.002,.003)]
           for cell,v in {"gru_small":4.0,"transformer_large":2.0,"transformer_small":3.0}.items()}
    out=compose("gru_large",.0015,"flat",src)
    assert np.allclose(out["additive"],3.) and np.allclose(out["ratio"],8/3)
    assert np.allclose(out["same_size"],2) and np.allclose(out["same_architecture"],4)
    with pytest.raises(ValueError):
        compose("gru_large",.0015,"flat",dict(src,gru_large=[]))
