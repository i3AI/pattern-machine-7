from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r552.code import local,features,read
def world(k,d):
    rng=np.random.default_rng([551,k,d])
    stiffness=rng.uniform(.04,.28,d)
    def step(q,v):
        v=.95*v-stiffness*q+.04*(np.roll(q,1)+np.roll(q,-1)-2*q)
        return q+v,v
    maps=rng.normal(size=(3,d,16))/np.sqrt(d)
    def show(q,v,t):return np.stack([q@maps[0],2.5*v@maps[1+int(t//512==1)]])
    q=np.zeros(d);v=np.zeros(d);y=[];oracle=[];states=[]
    for t in range(1536):
        q,v=step(q,v)
        drive=rng.normal(0,.09,d)
        q+=drive;v+=drive
        states.append(np.r_[q,2.5*v])
        y.append(show(q,v,t)+rng.normal(0,.06,(2,16)))
        u,b=step(q,v);a=show(u,b,t)
        oracle.append([a,show(*step(*step(u,b)),t)])
    mask=np.ones((1536,2),bool)
    for i in range(24):mask[64*i+48:64*i+64,(k+i)%2]=False
    return np.array(y),mask,np.array(oracle),np.array(states)
def run(k,d,old):
    y,m,o,state=world(k,d)
    inputs=[local(y[:,j],m[:,j]) for j in (0,1)]
    visible=[];outputs=[];messages=[];bases=[]
    for j,(x,f) in enumerate(inputs):
        valid=m[:,j]&np.r_[False,m[:-1,j]]
        z,basis=features(x,f,state,valid)
        bases.append(basis);messages.append(z)
        outputs.append([read(z,valid,y[:,1-j],m[:,1-j],h) for h in (1,3)])
    examples={};worst={};values=[]
    for t in range(256,len(y)):
        if 1<=t%64<=44:
            visible.append([[[((a-y[t+h,j])**2).mean() for a in (inputs[j][1][t,i],y[t,j])] for i,h in enumerate((1,3))] for j in (0,1)])
        if not 48<=t%64<=60:continue
        j=(k+t//64)%2;u=1-j
        x,f=inputs[u]
        for i,h in enumerate((1,3)):
            p=np.vstack([outputs[u][i][t],inputs[j][1][t,i],np.zeros(16),o[t,i,j]])
            v=((p-y[t+h,j])**2).mean(1)
            values.append([t,j,i,*v])
            e=dict(t=t,x=x[t],f=f[t],state=state[t],other=y[t+1:t+6:2,u],
                z=messages[u][t],held=inputs[j][0][t],out=p,target=y[t+h,j])
            key=(j,i,t//512)
            if key not in examples:examples[key]=e
            if (j,i) not in worst or v[0]-v[4]>worst[j,i][0]:worst[j,i]=(v[0]-v[4],e)
    np.testing.assert_allclose(np.array(values)[:,[7,10,11,12]],np.array(old['values'])[:,[4,7,8,9]],atol=1e-11)
    np.testing.assert_allclose(visible,old['visible'],atol=1e-11)
    a=np.array(values)
    cost=[];samples=[]
    for j in (0,1):
        for i in (0,1):
            b=a[(a[:,1]==j)&(a[:,2]==i)]
            for g in [b,b[b[:,0]<512],b[(b[:,0]>=512)&(b[:,0]<1024)],b[b[:,0]>=1024],b[-52:-39],b[-39:]]:
                cost.append(g[:,3:].mean(0))
            samples.extend([examples[j,i,l] for l in range(3)]+[worst[j,i][1]])
    cost.extend(np.mean(visible,0).reshape(4,2))
    return dict(seed=k,d=d,cost=cost,values=a,visible=visible,samples=samples,bases=bases,win=[cost[i][0]<cost[i][1] for i in (0,6,12,18)])
def estimate(rows):
    draws=np.random.default_rng([552,2]).integers(0,12,(50000,12))
    def stat(v):return [v.mean(),*np.percentile(v[draws].mean(1),[2.5,97.5]),int(sum(v>0)),v.min(),int(v.argmin())]
    c=[np.array([r['cost'][i] for r in rows if r['d']==d]) for d in (3,9) for i in range(28)]
    def effects(b):return [[stat(a-x[:,b if x.shape[1]==10 else 0]) for a in x.T] for x in c]
    return dict(cost=[x.mean(0) for x in c],effects=effects(0),raw=effects(4),history=effects(2),simple=effects(3))
if __name__=='__main__':
    old=json.loads((here.parent/'551/results.json').read_text())
    rows=[run(r['seed'],r['d'],r) for r in old]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

