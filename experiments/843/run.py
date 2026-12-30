import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r843.unit import *
sys.path.insert(0,str(here.parent/'842'))
import importlib.util
spec=importlib.util.spec_from_file_location("source842",here.parent/'842/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
def stream(k):
    _,wire,test,z,v,*_=prev.stream(k)
    ink=prev.digits(k)[:,1:13,1:13].reshape(-1,12)[30720:33792]
    prose=np.unpackbits(np.frombuffer((here.parent/'618/corpus.txt').read_bytes(),np.uint8,4608,417792+4608*k)).reshape(-1,12)
    x=np.vstack([ink,prose,ink]).reshape(-1,16,12)
    r=np.random.default_rng([843,k]);n=len(x)
    m=r.random(x.shape).argsort(2)<6
    with np.load(here.parent/f'842/raw{k}.npz') as old:
        ops=old['maps'][0].argmax(2)
    assert np.array_equal(ops,prev.compose(wire,test).argmax(2))
    return ops,x,m,r.integers(12,size=n),r.choice([-1,1],n),r.random((n,8)).argsort(1),r.binomial(1,.12,n).cumsum()%2,(z[:128],v[:128])
def run(k):
    args=stream(k)
    ops,x,m,pos,sign,order,rev,ref=args
    with np.load(here.parent/f'842/raw{k}.npz') as old:D=observe(old,*args)
    np.savez(here/f'raw{k}.npz',**D)
    val=D['truth']*sign[:,None,None]
    regret=val.max(2)-np.take_along_axis(val,D['choice'][:,:,None],2)[:,:,0]
    data=[];cost=[]
    def ex(i):
        return dict(i=i,pos=pos[i],sign=sign[i],rev=rev[i],view=np.where(m[i,:4],D['sensor'][i],-1),**{a:D[a][i] for a in ['P','truth','choice','flip','pose','F','S','last','oldflip']})
    for j in range(3):
        a=j*192
        for e in [regret,D['flip']!=rev[:,None]]:
            b=e[a:a+192]
            cost.append(b.mean(0));data.append([ex(a),ex(a+b[:,0].argmax())])
        cost.append(D['probes'][j+1]);data.append(data[-2])
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,entry=D['probes'][0],win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([843,1]).integers(0,12,(50000,12))
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(np.stack([r['cost'] for r in rows])))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
