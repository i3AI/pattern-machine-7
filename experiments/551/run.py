from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r551.pair import network
def world(k,d):
    rng=np.random.default_rng([551,k,d])
    stiffness=rng.uniform(.04,.28,d)
    def step(q,v):
        v=.95*v-stiffness*q+.04*(np.roll(q,1)+np.roll(q,-1)-2*q)
        return q+v,v
    maps=rng.normal(size=(3,d,16))/np.sqrt(d)
    def show(q,v,t):return np.stack([q@maps[0],2.5*v@maps[1+int(t//512==1)]])
    q=np.zeros(d);v=np.zeros(d);y=[];oracle=[]
    for t in range(1536):
        q,v=step(q,v)
        drive=rng.normal(0,.09,d)
        q+=drive;v+=drive
        y.append(show(q,v,t)+rng.normal(0,.06,(2,16)))
        u,b=step(q,v);a=show(u,b,t)
        oracle.append([a,show(*step(*step(u,b)),t)])
    mask=np.ones((1536,2),bool)
    for i in range(24):mask[64*i+48:64*i+64,(k+i)%2]=False
    return np.array(y),mask,np.array(oracle)
def run(k,d):
    y,m,o=world(k,d)
    values=[];visible=[];examples={};worst={}
    for t,x,out in network(y,m):
        if t%64<=44 and t%64>=1:
            visible.append([[[((a-y[t+h,j])**2).mean() for a in (out[j][i][0],y[t,j])] for i,h in enumerate((1,3))] for j in (0,1)])
        if not 48<=t%64<=60:continue
        j=(k+t//64)%2
        for i,h in enumerate((1,3)):
            s,z,r,f,fr=out[1-j][i]
            p=np.vstack([r,fr,out[j][i][0],np.zeros(16),o[t,i,j]])
            v=((p-y[t+h,j])**2).mean(1)
            values.append([t,j,i,*v])
            e=dict(t=t,x=x,s=s,z=z,f=f,out=p,target=y[t+h,j],other=y[t+h,1-j])
            key=(j,i,t//512)
            if key not in examples:examples[key]=e
            if (j,i) not in worst or v[0]-v[1]>worst[j,i][0]:worst[j,i]=(v[0]-v[1],e)
    a=np.array(values)
    cost=[];samples=[]
    for j in (0,1):
        for i in (0,1):
            b=a[(a[:,1]==j)&(a[:,2]==i)]
            for g in [b,b[b[:,0]<512],b[(b[:,0]>=512)&(b[:,0]<1024)],b[b[:,0]>=1024],b[-52:-39],b[-39:]]:
                cost.append(g[:,3:].mean(0))
            samples.extend([examples[j,i,l] for l in range(3)]+[worst[j,i][1]])
    cost.extend(np.mean(visible,0).reshape(4,2))
    return dict(seed=k,d=d,cost=cost,values=a,visible=visible,samples=samples,win=[cost[i][0]<cost[i][1] for i in (0,6,12,18)])
def estimate(rows):
    draws=np.random.default_rng([551,2]).integers(0,12,(50000,12))
    def stat(v):return [v.mean(),*np.percentile(v[draws].mean(1),[2.5,97.5]),int(sum(v>0)),v.min(),int(v.argmin())]
    c=[np.array([r['cost'][i] for r in rows if r['d']==d]) for d in (3,9) for i in range(28)]
    def effects(b):return [[stat(a-x[:,b]) for a in x.T] for x in c]
    return dict(cost=[x.mean(0) for x in c],effects=effects(0),raw=effects(1))
if __name__=='__main__':
    rows=[run(k,d) for d in (3,9) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

