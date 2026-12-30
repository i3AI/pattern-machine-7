from pathlib import Path
import numpy as np,sys,json,itertools
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parents[1]),str(here.parent/'681')]
from source import load
from pm7.integrated.r723.unit import Net
def data(k):
    x=[np.frombuffer((here.parent/f).read_bytes(),np.uint8)[32768*k:32768*(k+1)] for f in ['618/corpus.txt','434/code.txt']]
    return np.array(x+[load()[0][k].reshape(-1)[:32768]],int).reshape(3,2,128,128)//16
def windows(b):
    u=np.stack([b[j:j+128] for j in range(0,29*32,32)])
    v=np.eye(16)[u].reshape(29,4,4,8,16).mean(3)
    return np.column_stack([v[:,[0,1,3]].reshape(29,192),(u[:,96:-1]==u[:,97:]).mean(1)])
def run(k):
    order=list(itertools.permutations(range(3)))[k%6];stream=data(k).reshape(3,2,16,1024)
    net=[Net(k,i) for i in range(3)]
    loss=np.empty((2,3,16,29,3,8));cases=[None]*6
    for v in range(2):
        for i in order:
            worst=[-1,-1]
            for t,b in enumerate(stream[i,v]):
                w=windows(b)
                if v:
                    for l,d in enumerate([2,8]):
                        p,codes=net[i].predict(w[:,:64],d)
                        e=(p-w[:,None,64:])**2
                        a=np.stack([e[:,:,:64].sum(2),e[:,:,64:128].sum(2),e[:,:,128]],1)
                        loss[l,i,t]=a
                        def ex(j):return dict(t=t,j=int(j),x=w[j,:64],code=[z[j] for z in codes],y=w[j,64:],p=p[j])
                        if t==0:cases[3*l+i]=[ex(0),None]
                        j=a[:,1,0].argmax()
                        if a[j,1,0]>worst[l]:worst[l]=a[j,1,0];cases[3*l+i][1]=ex(j)
                net[i].learn(w)
    means=loss.mean((2,3))
    cost=np.concatenate([means.mean(1,keepdims=True),means],1).reshape(-1,8)
    return dict(k=k,order=order,data=cases,cost=cost,win=cost[:,0]<cost[:,1]),loss
def stats(a):
    idx=np.random.default_rng([723,1]).integers(0,12,(50000,12))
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
