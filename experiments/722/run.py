from pathlib import Path
import numpy as np,sys,json,itertools
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parents[1]),str(here.parent/'681')]
from source import load
from pm7.integrated.r722.unit import Net,Ridge,E
def data(k):
    x=[np.frombuffer((here.parent/f).read_bytes(),np.uint8)[32768*k:32768*(k+1)] for f in ['618/corpus.txt','434/code.txt']]
    return np.array(x+[load()[0][k].reshape(-1)[:32768]],int).reshape(3,2,128,128)//16
def run(k):
    order=list(itertools.permutations(range(3)))[k%6];stream=data(k);net=Net()
    loss=np.zeros((2,3,128,7));cases=[None]*6
    for v in range(2):
        for i in order:
            fresh=Ridge(17,1);worst=-1
            for t,b in enumerate(stream[i,v]):
                hist=np.r_[net.sources[i].hist,b]
                p,h,cache=net.issue(i,b,fresh)
                y=E[b[np.arange(112)[:,None]+np.arange(9,17)]].mean(1)
                err=((p-y[:,None])**2).sum(2)
                loss[v,i,t]=err.mean(0)
                def ex(j):return dict(t=t,j=int(j),x=hist[j:j+16],future=b[j+9:j+17],p=p[j],h=h[j],y=y[j])
                if t==0:cases[3*v+i]=[ex(50),None]
                j=err[:,0].argmax()
                if err[j,0]>worst:worst=err[j,0];cases[3*v+i][1]=ex(j)
                net.learn(i,b,cache,y)
    cost=np.vstack([loss[0,order[-1],:16].mean(0),loss[1].mean((0,1)),loss[1].mean(1),loss[0,order[-1]].mean(0)])
    return dict(k=k,order=order,cost=cost,data=cases,win=cost[:,0]<cost[:,1]),loss
def stats(a):
    idx=np.random.default_rng([722,1]).integers(0,12,(50000,12))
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
