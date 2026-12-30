from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r561.advice import lifetime,blend
def world(k,d):
    r=np.random.default_rng([561,k,d]);K=r.uniform(.04,.28,d)
    A=r.normal(size=(d,16))/np.sqrt(d)
    B=r.normal(size=(d,4,16))/np.sqrt(d)
    roles=r.permutation(4)
    def motion(n):
        q=v=np.zeros(d);states=[]
        for t in range(n+64):
            v=.95*v-K*q+.04*(np.roll(q,1)+np.roll(q,-1)-2*q)+r.normal(0,.09,d)
            q=q+v
            if t>=64:states.append(np.r_[q@A,2.5*v@B.reshape(d,64)])
        return np.array(states)+r.normal(0,.06,(n,80))
    stream=[]
    for t in range(48):
        change=(roles==1)|((roles==2)&(t>=24))|((roles==3)&(t<=24))
        B[:,change]=r.normal(size=(d,int(change.sum()),16))/np.sqrt(d)
        stream.append((motion(32),motion(20)))
    return roles,stream
def masked(data,value=np.nan):
    for seen,fresh in data:
        x=fresh.copy();x[:12,16:]=value
        yield seen,x
def aggregate(v,roles):
    z=v[:,:,:,np.argsort(roles)]
    groups=[z[8:],z[8:24],z[24:32],z[32:]]
    return [a.mean((0,3))[p,i] for p in (0,1) for a in groups for i in (0,1)]+[z[32:,0,i,j].mean(0) for j in range(4) for i in (0,1)]
def run(k,d):
    roles,data=world(k,d)
    values=[];weights=[];features=[];coeff=[];examples={};worst={}
    for t,(f,w,probes,beta) in enumerate(lifetime(masked(data))):
        weights.append(w);features.append(f);coeff.append(beta.ravel())
        loss=np.empty((2,2,4,8))
        for i,h in enumerate((1,3)):
            for b,ids in enumerate((np.arange(1,9),np.arange(12-h,20-h))):
                raw=blend(probes[i][b],w[i])
                preds=np.concatenate([raw,np.zeros_like(raw[...,:1])],3)
                y=data[t][1][ids+h,16:].reshape(8,4,16)
                costs=((preds-y[...,None])**2).mean(2)
                loss[b,i]=costs.mean(0)
                if t<8 or b:continue
                for j in range(4):
                    n=int((costs[:,j,0]-costs[:,j,5]).argmax())
                    diff=costs[n,j,0]-costs[n,j,5]
                    e=dict(t=t,n=n,x=data[t][1][n:n+2,:16],out=preds[n,j].T,target=y[n,j],ret=blend(probes[i][1],w[i])[0,j].T,teach=data[t][1][12,16:].reshape(4,16)[j],rx=data[t][1][11-h:13-h,:16])
                    if t in (8,24,40):examples[i,j,t]=e
                    if (i,j) not in worst or diff>worst[i,j]:worst[i,j]=diff;examples[i,j,-1]=e
        values.append(loss)
    cost=aggregate(np.array(values),roles)
    return dict(seed=k,d=d,roles=roles,cost=cost,values=values,weights=weights,features=features,coeff=coeff,
        samples=[examples[i,j,t] for i in range(2) for j in range(4) for t in (8,24,40,-1)],win=[cost[i][0]<cost[i][5] for i in (0,1)])
def estimate(rows):
    draws=np.random.default_rng([561,2]).integers(0,12,(50000,12))
    def stat(v):return [v.mean(),*np.percentile(v[draws].mean(1),[2.5,97.5]),int(sum(v>0)),v.min(),int(v.argmin())]
    c=[np.array([r['cost'][i] for r in rows if r['d']==d]) for d in (3,9) for i in range(24)]
    def fx(i):return [[stat(a-x[:,i]) for a in x.T] for x in c]
    return dict(cost=[x.mean(0) for x in c],effects=fx(0),simple=fx(5))
if __name__=='__main__':
    rows=[run(k,d) for d in (3,9) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

