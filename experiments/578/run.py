from pathlib import Path
import sys,json,importlib,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r578.read import new_reader
old=importlib.import_module('experiments.577.run')
def run(ref):
    k=ref['seed'];d=ref['d']
    data,clean,y,port=old.world(k,d)
    out,p,_,frames=old.learn(*data)
    np.testing.assert_allclose(out,ref['out'],atol=1e-11)
    l=2048;P=frames[l][0];x=p[l:]
    z=np.random.default_rng([576,k,d]).choice([-1.,1.],(3072,d))[l:]
    rng=np.random.default_rng([578,k,d]);Q=np.linalg.qr(rng.normal(size=(4,4)))[0]
    noise=rng.normal(0,.15,64)
    U=np.linalg.qr(np.random.default_rng([577,k,d]).normal(size=(12,12)))[0]
    rows=[]
    for j in [0,1]:
        u=z[:,4*j:4*j+4];r=np.zeros_like(u)
        for t in range(1,len(u)):r[t]=.94*r[t-1]+np.sqrt(1-.94**2)*u[t-1]
        target=((u@Q)*r).sum(1)/2
        a=data[2][l:l+64];labels=a*target[:64]+noise
        inputs=[x@P,out[l:,:1],x,x@data[-2],x@U[4*j:4*j+4].T,u]
        fits=[new_reader(v,a*labels) for v in inputs]
        estimates=np.column_stack([f[0] for f in fits]+[np.zeros(len(u)-79)])
        truth=target[79:,None]
        loss=np.stack([np.square(estimates-truth),abs(truth)-truth*np.where(estimates>=0,1,-1)],1)
        cost=[];samples=[]
        for left,right in [(0,433),(433,len(loss))]:
            cost.extend(loss[left:right].mean(0))
            for h in [left,left+loss[left:right,0,0].argmax()]:
                t=h+79
                samples.append(dict(t=t+l,sensor=data[0][t+l].reshape(2,d)[int(port[t+l])],early=x[t],actual=clean[t+l],read=data[1][t+l],prior=out[t+l,0],oldTarget=y[t+l],current=[v[t] for v in inputs],past=[v[t] for _,v in fits],pred=estimates[h],target=target[t]))
        cost=np.array(cost)
        rows.append(dict(seed=k,d=d,case=j,cost=cost,samples=samples,est=estimates,target=target,labels=labels,correlation=np.corrcoef(target[79:],y[l+79:])[0,1],win=[cost[2,0]<cost[2,h] for h in (1,2,3)]))
    return rows

def estimate(rows):
    draws=np.random.default_rng([578,2]).integers(0,12,(50000,12))
    out=[]
    for i in range(0,len(rows),12):
        group=rows[i:i+12];a=np.array([r['cost'] for r in group])
        effects=[]
        for j in [0,1,2,4,5]:
            d=a-a[:,:,[j]]
            lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
            effects.append(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1))
        out.append(dict(cost=a.mean(0),effects=effects))
    return out
if __name__=='__main__':
    pairs=[run(ref) for ref in json.loads((here.parent/"577/results.json").read_text())]
    rows=[r[j] for j in [0,1] for r in pairs]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

