"""Historical Gaussian-process prior over the 16 proposal options. No new target losses."""
import math
import random

import numpy as np

from scripts.simulate_prefix import REPORT
from scripts.transfer_qwen import PANELS, DEFAULT, propose
from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import file_sha


def select(panel):
    # Each historical panel contributes its centered six-member endpoint profile.
    path=REPORT/"replay-data.json"
    old=read(path)
    rows=old["runs"]
    x,y=[],[]
    for ids in old["panels"].values():
        losses=[rows[i]["loss"][-1] for i in ids]
        x.extend(rows[i] for i in ids)
        y.extend(np.subtract(losses,np.mean(losses)).tolist())
    menu=propose(panel)["menu"]
    options=[dict(lr=DEFAULT,schedule="cosine"),*menu.values()]
    def kernel(a,b):
        d=math.log(a["lr"]/b["lr"])/.6
        return .08**2*math.exp(-.5*d*d)*(1 if a["schedule"]==b["schedule"] else .5)
    def gram(u,v):
        return np.array([[kernel(a,b) for b in v] for a in u])
    train=gram(x,x)+np.eye(len(x))*.03**2
    cross=gram(options,x)
    mean=cross @ np.linalg.solve(train,np.array(y))
    cov=gram(options,options)-cross @ np.linalg.solve(train,cross.T)
    proposals=[]
    for j,option in enumerate(options[1:],1):
        m=float(mean[0]-mean[j])
        sd=math.sqrt(float(cov[0,0]+cov[j,j]-2*cov[0,j]))
        z=m/sd
        ei=m*.5*(1+math.erf(z/math.sqrt(2)))+sd*math.exp(-.5*z*z)/math.sqrt(2*math.pi)
        proposals.append(dict(option=option,expected_gain=m,sd=sd,ei=ei))
    choice=max(proposals,key=lambda r:r["ei"])["option"]
    check(choice in menu.values(),"Invalid proposal")
    return dict(choice=choice,menu=proposals,history=file_sha(path),code=file_sha(__file__))


def prospective(plan):
    results={}
    for panel in PANELS:
        proposal=select(panel)
        draw=random.Random(183170+ord(panel)).choice(list(propose(panel)["menu"].values()))
        for j,(name,option) in enumerate((("bayes",proposal["choice"]),("uniform",draw))):
            row=dict(plan["rows"][panel+"2"],**option)
            match=[k for k,r in plan["rows"].items() if r==dict(row,run_id=k)]
            check(len(match)<=1,"Duplicate proposal")
            row["run_id"]=match[0] if match else panel+str(7+j)
            results.setdefault(panel,{})[name]=dict(proposal=proposal if j==0 else dict(choice=draw),
                                                   row=row,reuse=bool(match))
    return results
