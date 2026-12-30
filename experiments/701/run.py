from pathlib import Path
import numpy as np,sys,json,itertools
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parents[1]),str(here.parent/'681')]
from source import load
from pm7.integrated.r701.unit import Net,targets
def data(k):
    x=[np.frombuffer((here.parent/f).read_bytes(),np.uint8)[32768*k:32768*(k+1)] for f in ['618/corpus.txt','434/code.txt']]
    return np.array(x+[load()[0][k].reshape(-1)[:32768]],int).reshape(3,2,128,128)//16
def run(k):
    order=list(itertools.permutations(range(3)))[k%6]
    x=data(k)
    main=Net()
    sep=[Net() for _ in order]
    losses=np.zeros((3,2,128,2,8))
    cases=[None]*3
    gains=np.zeros((3,2,6))
    for v in range(2):
        for i in order:
            fresh=Net()
            worst=-1
            ex=[]
            for t,b in enumerate(x[i,v]):
                hist=main.hist
                p,w=main.step(b)
                s=sep[i].step(b)[0][:,:,0]
                f=fresh.step(b)[0][:,:,0] if v else s
                z=np.concatenate([p,s[:,:,None],f[:,:,None]],2)
                assert np.allclose(z.sum(-1),1) and z.min()>-1e-10
                y=targets(b)
                e=((z-y[:,:,None])**2).sum(-1)
                losses[i,v,t]=e.mean(0)
                if v and t<16:
                    gains[i]+=w.mean(0)/16
                    def save(j):
                        return dict(t=t,j=int(j),history=np.r_[hist,b][j+1:j+33],future=b[j+1:j+17],p=z[j],y=y[j],w=w[j])
                    if not t:ex=[save(50),None]
                    j=e[:,0,0].argmax()
                    if e[j,0,0]>worst:
                        worst=e[j,0,0];ex[1]=save(j)
            if v:cases[i]=ex
    cost=losses[:,1,:16].mean(1).reshape(6,8)
    return dict(k=k,order=order,cost=cost,full=losses.mean(2),data=cases,gains=gains,win=cost[:,0]<cost[:,1]),losses
def stats(a):
    idx=np.random.default_rng([701,1]).integers(0,12,(50000,12))
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(np.stack([r['cost'] for r in rows])))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
