from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r556.bridge import *
def world(k,d):
    r=np.random.default_rng([556,k,d])
    stiffness=r.uniform(.04,.28,d)
    A,C=r.normal(size=(2,d,16))/np.sqrt(d)
    B=r.normal(size=(2*d,16))/np.sqrt(2*d)
    def sample(n):
        q=v=np.zeros(d);Y=[]
        for t in range(n):
            v=.95*v-stiffness*q+.04*(np.roll(q,1)+np.roll(q,-1)-2*q)+r.normal(0,.09,d)
            q=q+v
            Y.append(np.stack([q@A,2.5*v@C,np.r_[q,2.5*v]@B])+r.normal(0,.06,(3,16)))
        return np.array(Y).transpose(1,0,2)
    m=(np.arange(1024)//64+k)%2==0
    return sample(1024),sample(323),np.stack([m,~m])
times=np.arange(64,320)
def evaluate(Y,test,m):
    T,R,w=train(Y[2],np.where(m[:,:,None],Y[:2],np.nan),m)
    x=pair(test[2])[times]
    z=np.stack([small(x@w),small(x)])
    for j in range(2):
        u=1-j
        source=small(pair(test[u]))[times]
        for i,h in enumerate((1,3)):
            ids=np.flatnonzero(m[j]&(np.arange(1024)%64>0)&(np.arange(1024)%64<64-h))
            direct=fit(small(pair(Y[u]))[ids],Y[j,ids+h])
            a,p,bad=compose(source,T[u],R[j,i])
            out=np.concatenate([p,bad,z@R[j,i],(source@direct)[None],np.zeros_like(p[:1])])
            yield j,h,x,z,a,out,test[j,times+h],w
def run(k,d):
    Y,test,m=world(k,d);values=[];samples=[];mid=[]
    for j,h,x,z,a,p,target,w in evaluate(Y,test,m):
        loss=((p-target)**2).mean(2).T
        values.append(loss)
        mid.append(np.stack([((a-z)**2).mean((1,2)),(z**2).mean((1,2))]))
        for n in [0,128,int(np.argmax(loss[:,0]-loss[:,-1]))]:
            t=times[n]
            samples.append(dict(t=t,src=test[1-j,t-1:t+1],x=x[n].reshape(2,16),local=(x[n]@w).reshape(2,16),
                actual=test[2,[t+1,t+3]],z=z[:,n],a=a[:,n],out=p[:,n],target=target[n]))
    c=np.mean(values,1)
    return dict(seed=k,d=d,values=values,cost=c,samples=samples,mid=mid,win=c[:,0]<c[:,-1])
def estimate(rows):
    draws=np.random.default_rng([556,2]).integers(0,12,(50000,12))
    def stat(v):return [v.mean(),*np.percentile(v[draws].mean(1),[2.5,97.5]),int(sum(v>0)),v.min(),int(v.argmin())]
    c=[np.array([r['cost'][i] for r in rows if r['d']==d]) for d in (3,9) for i in range(4)]
    def fx(j):return [[stat(a-x[:,j]) for a in x.T] for x in c]
    return dict(cost=[x.mean(0) for x in c],effects=fx(0),raw=fx(1),direct=fx(6),mid=[np.mean([r['mid'] for r in rows if r['d']==d],0) for d in (3,9)])
if __name__=='__main__':
    rows=[run(k,d) for d in (3,9) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

