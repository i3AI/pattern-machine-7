import numpy as np
from pm7.integrated.r527.replay import encode,damaged

def forecasts(v,B,W):
    z,l,_,_=encode(v,B)
    return np.stack([np.clip(l+z@W,0,1),l]).reshape(2,28,28)

def state(v,B,W):
    r,l=forecasts(v[:-1],B,W);o=v[-1]
    features=np.stack([o,r,l,(o-r)**2,(o-l)**2,(l-r)**2,np.maximum(0,r-o)**2,abs(o-v[-2])],2)
    x=features.reshape(4,7,4,7,8).sum((1,3)).reshape(16,8)
    return np.column_stack([np.ones(16),x]),r,l

def reveal(v,actual,j):
    y,x=divmod(j,4);m=np.s_[7*y:7*y+7,7*x:7*x+7]
    revised=v.copy();revised[-1][m]=actual[m]
    return revised
def practice_pairs(practice,B,W,k):
    r=np.random.default_rng([528,k]);rows=[]
    for clip in practice:
        for t in range(5,23):
            v=damaged(clip[t-5:t+1],r);j=int(r.integers(16))
            x=state(v,B,W)[0][j]
            baseline=forecasts(v[1:],B,W)[0]
            revised=reveal(v,clip[t],j)
            after=forecasts(revised[1:],B,W)[0] if not np.array_equal(v,revised) else baseline
            rows.append([*x,((baseline-clip[t+1])**2-(after-clip[t+1])**2).sum()])
    return np.array(rows)

def decisions(x,beta,order):
    scores=np.stack([x@beta,x[:,5],x[:,4],x[:,6],x[:,8]])
    return order[scores[:,order].argmax(1)],scores
def test(v,actual,B,W,beta,order):
    x,r,l=state(v,B,W)
    actions,scores=decisions(x,beta,order)
    original=forecasts(v[1:],B,W)[0]
    outputs=[]
    for j in range(16):
        u=reveal(v,actual,j)
        outputs.append(original if np.array_equal(u,v) else forecasts(u[1:],B,W)[0])
    return np.array(outputs),original,actions,dict(features=x,scores=scores,replay=r,local=l,order=order)
