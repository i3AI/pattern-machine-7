from pathlib import Path
import json,numpy as np,sys
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r664.gate import Network,parameters
def world(k,w):
    r=np.random.default_rng([664,k,w])
    ends=np.cumsum(np.random.default_rng([664,k,w,2]).integers(128,161,7))
    n=ends[-1]*264
    a=r.uniform(.12,.45,w//2);a[:4]=[.26,.33,.26,.33]
    h=r.normal(size=(n,w//2,2));s=h[:,:,0]+1j*h[:,:,1]
    s[1:]*=np.sqrt(1-.985**2);R=.985*np.exp(1j*a)
    for t in range(1,n):s[t]+=R*s[t-1]
    M=np.linalg.qr(r.normal(size=(w,w)))[0]
    x=np.stack([s.real,s.imag],2).reshape(n,w)@M+.06*r.normal(size=(n,w))
    p=np.arange(ends[-1])[:,None]*264+np.arange(256)
    Y=np.stack([s[p+d,j].real for j in range(4) for d in [2,8]],2)
    Y[ends[2]:,:,:2]=Y[ends[2]:,:,4:6];Y[ends[4]:,:,2:4]=Y[ends[4]:,:,6:8]
    return x[p],Y[:,:,:4],ends
def metrics(p,y):
    e=(p-y[:,None])**2
    c=(p[:,:,2]>p[:,:,1]).astype(int)
    loss=np.maximum(y[:,1],y[:,2])[:,None]-np.where(c,y[:,2,None],y[:,1,None])
    return np.stack([e[:,:,:2].mean(2),e[:,:,2:].mean(2),loss],1),c
def trial(k,w):
    X,Y,end=world(k,w);par=parameters(100+k,w)
    u=[Network(par,i) for i in range(6)]
    trace=[];H=[];cases={}
    for t,(x,y) in enumerate(zip(X,Y)):
        j=int(np.searchsorted(end,t,side='right'));r=[0,1,0,0,1,1,0][j]
        change=t in end[[0,1,3,5]]
        vals,p=zip(*(m.predict(x) for m in u))
        p=np.stack(p,1)
        score,choice=metrics(p,y)
        H.append(score.mean(0))
        if t>=end[j]-32:
            for l in [0,int(np.argmax(score[:,2,0]))]:
                if j not in cases or score[l,2,0]>cases[j][0]:
                    item=dict(t=t,j=l,x=x[l],z=[v[-1][l] for v in vals],lower=vals[0][1][l],p=p[l],y=y[l],choice=choice[l])
                    cases[j]=(score[l,2,0],item if j not in cases else cases[j][1],item)
        trace.append([m.adapt(vals[i],y[:,2*r:2*r+2],p[:,i],r,change if i in (2,4) else False) for i,m in enumerate(u)])
    H=np.stack(H)
    a=np.stack([H[b-32:b].mean(0) for b in end])
    pooled=np.stack([(a[3,0]+a[5,1])/2,(a[3,1]+a[5,0])/2,(a[3,2]+a[5,2])/2])
    cost=np.vstack([pooled,*a,*[H[t:t+16].mean(0) for t in end[[1,3,5]]]])
    return dict(end=end,trace=trace,samples=[v for j in range(7) for v in cases[j][1:]],cost=cost),np.pad(H,((0,1120-len(H)),(0,0),(0,0)))
def run(k):
    data,H=zip(*(trial(k,w) for w in (24,96)))
    cost=np.vstack([a.pop('cost') for a in data])
    return dict(k=k,cost=cost,data=data,win=cost[:,0]<cost[:,1]),np.stack(H)
def stats(rows):
    idx=np.random.default_rng([664,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

