from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r599.compose import memories,compose
src=importlib.import_module('experiments.590.run')
old=json.loads((here.parent/'598'/'results.json').read_text())
def effect(y):
    a,b=y.T
    return np.tanh(a+b)-np.tanh(a-b)+a*b
def world(k):
    it=src.stream(k);R,(x,b,y),e,f,_,_=next(it)
    xs=[x];bs=[b];ys=[x[:,0,:2]];test=[]
    chosen=np.array(old[k]['chosen'])
    for j,((x,b,y),_) in enumerate(it):
        t=1024+512*j;a=16*np.arange(512)+chosen[t:t+512]
        z=x[:,0,:2].copy()
        if 4096<=t<10240 or t>=16384:z[:,0]=y[:,0]
        if t>=10240:z[:,1]=y[:,1]
        xs.append(x[a]);bs.append(b[a]);ys.append(z[a])
        if t>=16384:test.append((x,z))
    X=np.vstack(xs);B=np.vstack(bs)+e;z=np.vstack(ys);Y=z+f[:,:2]
    r=np.random.default_rng([599,k]);L=effect(z)+r.normal(0,.1,len(z))
    probe=np.vstack([X[16384:16494],np.vstack([a for a,b in test])[128*16:]])
    target=np.vstack([b for a,b in test])[128*16:]
    return X,B,Y,L,R,probe,target,r.normal(size=896)
def score(k,raw,paths,W,state,target,g,observed):
    o,code,risk,ids,whole=compose(raw,observed,target,W)
    true=effect(target);o[:,-1]=true
    p=o.reshape(-1,16,8).transpose(0,2,1);y=true.reshape(-1,16)
    pick=np.abs(p-g[:,None,None]).argmin(2);dist=(y-g[:,None])**2
    reg=dist[np.arange(len(g))[:,None],pick]-dist.min(1)[:,None]
    err=np.mean((p-y[:,None])**2,2)
    hidden=((code-target[:,None])**2).mean(2).reshape(-1,16,8).mean(1)
    loss=np.stack([err,reg,hidden],1);cost=loss.mean(0)
    return dict(seed=k,cost=cost,loss=loss,paths=paths,decoder=W,risk=risk,ids=ids,whole=whole,choices=pick,win=[cost[1,0]<cost[1,j] for j in [1,2,3]]),p,y,reg,code
def run(k):
    X,B,Y,L,R,probe,target,g=world(k)
    raw,paths,W,state=memories(X,B,Y,L,R,probe)
    row,p,y,reg,code=score(k,raw,paths,W,state,target,g,Y[16384:16494])
    samples=[]
    for i in (0,reg[:,0].argmax()):
        sl=slice(16*i,16*i+16);a=slice(110+16*i,126+16*i)
        samples.append(dict(t=16512+i,x=probe[a],early=state[a],bank=raw[a],goal=g[i],preds=p[i],actual=y[i],pair=target[sl],code=code[sl],choices=row['choices'][i],regret=reg[i]))
    row['samples']=samples
    return row
def estimate(rows):
    draws=np.random.default_rng([599,2]).integers(0,12,(50000,12))
    out=[]
    for i in range(0,len(rows),12):
        group=rows[i:i+12];a=np.array([r['cost'] for r in group])
        effects=[]
        for j in [0,5,6]:
            d=a-a[:,:,[j]]
            lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
            effects.append(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1))
        out.append(dict(cost=a.mean(0),effects=effects))
    return out
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

