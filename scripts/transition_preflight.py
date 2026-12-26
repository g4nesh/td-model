import json,sys,platform,torch,numpy,time
from pathlib import Path
from tdmodel.architecture_models import verify_restoration,engine
from tdmodel.architecture_collect import config
from tdmodel.trajectory_collect import load_data, write_json, _core_state, _save_checkpoint
from tdmodel.branching import _assert_equal
from tdmodel.transition_state import measure
s=time.monotonic()
p=Path(sys.argv[1]); g=int(sys.argv[2])
write_json(p/f'env{g}.json',dict(python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),numpy=numpy.__version__))
write_json(p/f'restore{g}.json', verify_restoration({'device':'cuda','verification_atol':0.0}))
c=config(dict(seed=97000+g,width=270,layers=4,architecture='gru',lr=.001,wd=.075,steps=800,schedule='cosine'))
data,_=load_data(Path('data/gpu-poc-text-20261120'))
a=engine(c,data)
a.train_to(40)
state=a.snapshot()
metrics=measure(a)
_assert_equal(state,a.snapshot(),0.)
_save_checkpoint(p/f'profile{g}.pt',state)
a.train_to(200)
b=engine(c,data,state)
b.train_to(200)
_assert_equal(a.snapshot(),b.snapshot(),0.)
b=engine(c,data,state)
b.action["lr_multiplier"]=.5
b.train_to(80)
b=engine(c,data,state)
b.train_to(200)
_assert_equal(a.snapshot(),b.snapshot(),0.)
write_json(p/f'profile{g}.json',dict(config=c,checks='passed',gradient=metrics,curve=a.curve,elapsed=time.monotonic()-s))
print("passed",g,time.monotonic()-s)
