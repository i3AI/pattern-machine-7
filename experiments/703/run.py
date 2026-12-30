from pathlib import Path
import numpy as np,sys,json,itertools
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parents[1]),str(here.parent/'681')]
from source import load
from pm7.integrated.r701.unit import Net,targets
def data(k):
    x=[np.frombuffer((here.parent/f).read_bytes(),np.uint8)[32768*k:32768*(k+1)] for f in ['618/corpus.txt','434/code.txt']]
    perm=np.random.default_rng([703,k]).permutation(16)
    a=np.array([z%8 for z in x]+[load()[0][k].reshape(-1)[:32768]//32],int).reshape(3,4,64,128)
    a[:,2]+=8
    return perm[a],perm
from pm7.integrated.r703.unit import fit,predict,truth
def run(k):
    order=list(itertools.permutations(range(3)))[k%6]
    x,perm=data(k)
    net=Net()
    cases=[None]*6
    scores=np.zeros((6,64,10))
    train=[]
    for v in range(4):
        for i in order:
            z=x[i,v]
            p=np.stack([net.step(b)[0][:,:,0] for b in z])
            if v==1:train.append((z,p))
            if v<2:continue
            y=truth(z)
            out=predict(model,z,p)
            e=(out-y[:,None])**2
            h=(v-2)*3+i
            scores[h]=e.reshape(64,105,10).mean(1)
            def sample(a):
                t,j=divmod(int(a),105)
                return dict(t=t,j=j+7,history=z[t,j:j+8],future=z[t,j+8:j+24],p=p[t,j:j+8],answer=y[a],out=out[a])
            cases[h]=[sample(43),sample(e[:,0].argmax())]
        if v==1:
            a,b=map(np.concatenate,zip(*train))
            model=fit(a,b,truth(a))
    cost=scores.mean(1)
    return dict(k=k,order=order,perm=perm,cost=cost,late=scores[:,32:].mean(1),data=cases,win=cost[:,0]<cost[:,1]),scores
def stats(a):
    idx=np.random.default_rng([703,1]).integers(0,12,(50000,12))
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(np.stack([r['cost'] for r in rows])))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
