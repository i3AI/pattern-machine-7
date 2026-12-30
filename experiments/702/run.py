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
from pm7.integrated.r702.unit import System
def run(k):
    order=list(itertools.permutations(range(3)))[k%6]
    x=data(k)
    net=System(k)
    losses=np.zeros((3,2,32,2,9))
    cases=[None]*3
    trace=[]
    for v in range(2):
        for i in order:
            fresh=Net()
            worst=-1
            for t,b in enumerate(x[i,v].reshape(32,4,128)):
                hist=net.pool.hist
                p,y,log=net.step(b,i,len(trace))
                trace.append(log)
                f=np.concatenate([fresh.step(z)[0][:,:,0] for z in b])
                z=np.concatenate([p,f[:,:,None]],2)
                assert np.allclose(z.sum(-1),1) and z.min()>-1e-10
                e=((z-y[:,:,None])**2).sum(-1)
                losses[i,v,t]=e.mean(0)
                if v:
                    def save(j):
                        q=int(j//112*128+j%112)
                        return dict(t=t,j=q,history=np.r_[hist,b.ravel()][q+1:q+33],future=b.ravel()[q+1:q+17],p=z[j],y=y[j],route=log)
                    if not t:cases[i]=[save(50),None]
                    j=e[:,0,0].argmax()
                    if e[j,0,0]>worst:
                        worst=e[j,0,0];cases[i][1]=save(j)
    cost=losses[:,1].mean(1).reshape(6,9)
    return dict(k=k,order=order,cost=cost,full=losses.mean(2),early=losses[:,1,:4].mean(1),late=losses[:,1,16:].mean(1),data=cases,trace=trace,win=cost[:,0]<cost[:,5]),losses
def stats(a):
    idx=np.random.default_rng([702,1]).integers(0,12,(50000,12))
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
