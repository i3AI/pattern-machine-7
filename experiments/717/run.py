import numpy as np,sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r717.unit import Net,E,pair,join,distribution
def plans(r,n,l,mask):
    x=r.integers(0,36,(n,1))
    for _ in range(l-1):
        p=mask[x[:,-1]]
        j=(p.cumsum(1)<=r.random((n,1))*p.sum(1)[:,None]).sum(1)
        x=np.column_stack([x,j])
    return x
def sign(a):
    return np.where(a%3==2,0,np.where(a<3,1,-1))
def world(k):
    r=np.random.default_rng([717,k])
    a=np.stack([r.permutation(36)%6 for _ in range(2)])
    b=a.copy()
    for j in [0,1,3,4]:b[0,r.choice(np.flatnonzero(a[0]==j),3,False)]=(j+3)%6
    m=np.zeros((36,36),bool)
    i,j=np.triu_indices(36);s=r.permutation(666)[:222]
    m[i[s],j[s]]=True;m|=m.T.copy()
    assert m.any(1).all() and (~m).any(1).all()
    law=r.permutation(36).reshape(6,6)%6
    q=np.random.default_rng([717,k,1])
    test=[(plans(q,4096,4,m),q.normal(size=(512,6))) for _ in range(2)]
    return r,a,b,m,law,[(x,g/np.linalg.norm(g,axis=1,keepdims=True)) for x,g in test]
def truth(a,c,x):
    h=a[c[:,None],x];u=sign(h)
    low=(h[:,::2]+h[:,1::2])%3
    return distribution(low,u[:,::2]*u[:,1::2])
def batch(r,a,m,law,short=False):
    rows=[]
    for n,l in [(72,1),(144,2),(144,4)][:2 if short else 3]:
        c=np.repeat([0,1],n);x=plans(r,2*n,l,~m)
        known=None
        if l==1:y=a[c,x[:,0]]%3
        else:
            known=truth(a,c,x)
            z=(known.cumsum(-1)<=r.random((len(x),l//2,1))).sum(-1)
            y=z[:,0] if l==2 else law[z[:,0],z[:,1]]
        y=np.where(r.random(len(x))<.12,r.integers(0,3 if l==1 else 6,len(x)),y)
        rows.append((c,x,y,known))
    return rows
def evaluate(net,i,x,g,b,law,old):
    c=np.full(len(x),i);known=truth(b,c,x)
    target=join(known)@E[law.ravel()]
    p,mid,q=net.issue(c,x,known,old)
    err=((p-(.88*target+.02)[:,None])**2).sum(-1)
    pick=(p.reshape(512,8,8,6)*g[:,None,None,:]).sum(-1).argmax(1)
    val=(target.reshape(512,8,6)*g[:,None,:]).sum(-1)
    regret=val.max(1)[:,None]-np.take_along_axis(val,pick,1)
    def sample(j):
        sl=slice(8*j,8*j+8)
        return dict(j=int(j),x=x[sl],g=g[j],p=p[sl],y=target[sl],z=known[sl],single=q[sl],mid=mid[sl],pick=pick[j],regret=regret[j],effect=b[i,x[sl]],val=val[j])
    active=sign(b[i])!=0
    f=known[:,:,3:].sum(2)*2-1
    s=mid[:,:,3:].sum(2)*2-1
    metrics=dict(mse=((s-f)**2)[f!=0].mean(),correct=(net.low[i].argmax(1)==b[i]%3).mean(),active=abs(net.v[i,active]).mean(),inactive=abs(net.v[i,~active]).mean(),v=net.v[i].copy(),labels=b[i])
    return [sample(0),sample(regret[:,0].argmax())],metrics,np.stack([regret,err.reshape(512,8,8).mean(1)])
def run(k):
    r,a,b,m,law,test=world(k);net=Net(k)
    for _ in range(128):net.learn(batch(r,a,m,law))
    old=net.v.copy();cases=[];metrics=[];s=[]
    for n in [0,4,28]:
        for _ in range(n):net.learn(batch(r,b,m,law,True))
        for i,(x,g) in enumerate(test):
            ex,t,v=evaluate(net,i,x,g,b if n else a,law,old)
            cases.append(ex);metrics.append(t);s.extend(v)
    scores=np.array(s);cost=scores.mean(1)
    return dict(k=k,data=cases,metrics=metrics,cost=cost,win=cost[:,0]<cost[:,1]),scores
def stats(a):
    idx=np.random.default_rng([717,1]).integers(0,12,(50000,12))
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
