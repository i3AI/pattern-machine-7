import numpy as np,sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r716.unit import Net,E,norm
def plans(r,n,l,mask):
    x=r.integers(0,36,(n,1))
    for _ in range(l-1):
        p=mask[x[:,-1]]
        j=(p.cumsum(1)<=r.random((n,1))*p.sum(1)[:,None]).sum(1)
        x=np.column_stack([x,j])
    return x
def world(k):
    r=np.random.default_rng([716,k])
    a=np.stack([r.permutation(36)%6 for _ in range(2)])
    b=a.copy()
    for j in range(6):b[0,r.choice(np.flatnonzero(a[0]==j),3,False)]=(j+1)%6
    m=np.zeros(1296,bool);m[r.permutation(1296)[:432]]=True;m=m.reshape(36,36)
    assert m.any(1).all() and (~m).any(1).all()
    table=r.permutation(36).reshape(6,6)%6,r.permutation(36).reshape(6,6)%6
    q=np.random.default_rng([716,k,1])
    test=[(plans(q,4096,4,m),q.normal(size=(512,6))) for _ in range(2)]
    return r,a,b,m,table,[(x,g/np.linalg.norm(g,axis=1,keepdims=True)) for x,g in test]
def effects(a,c,x,laws):
    e=a[c[:,None],x]
    if x.shape[1]==1:return e[:,0],None
    z=laws[0][e[:,::2],e[:,1::2]]
    if x.shape[1]==2:return z[:,0],None
    return laws[1][z[:,0],z[:,1]],z
def batch(r,a,m,laws,single=False):
    rows=[]
    for n,l in [(72,1),(144,2),(144,4)][:1 if single else 3]:
        c=np.repeat([0,1],n)
        x=plans(r,2*n,l,~m)
        y,u=effects(a,c,x,laws)
        z=np.where(r.random(len(x))<.12,r.integers(0,6,len(x)),y)
        rows.append((c,x,z) if l!=4 else (c,x,z,u))
    return rows
def evaluate(net,c,x,g,a,b,laws,frozen):
    y,z=effects(b,np.full(len(x),c),x,laws)
    p,small,mid=net.issue(c,x,z,frozen)
    truth=.88*E[y]+.02
    err=((p-truth[:,None])**2).sum(-1)
    changed=(a[c,x]!=b[c,x]).any(1)
    q=p.reshape(512,8,7,6)
    pred=(q*g[:,None,None,:]).sum(3)
    pick=pred.argmax(1)
    value=np.take_along_axis(g,y.reshape(512,8),axis=1)
    regret=value.max(1)[:,None]-np.take_along_axis(value,pick,axis=1)
    def sample(j):
        s=slice(j*8,j*8+8)
        return dict(j=int(j),x=x[s],g=g[j],p=p[s],y=y[s],z=z[s],single=small[s],mid=mid[s],pick=pick[j],regret=regret[j],effect=b[c,x[s]])
    dist=norm(net.low[c])
    metrics=dict(single=((dist-.88*E[b[c]]-.02)**2).sum(1).mean(),pair=((mid-.88*E[z]-.02)**2).sum(-1).mean(),correct=(dist.argmax(1)==b[c]).mean(),revised=(dist.argmax(1)[a[c]!=b[c]]==b[c,a[c]!=b[c]]).mean() if (a[c]!=b[c]).any() else None,subsets=[dict(n=int(i.sum()),mse=err[i].mean(0)) if i.any() else None for i in (changed,~changed)])
    scores=np.stack([regret,err.reshape(512,8,7).mean(1)])
    return [sample(0),sample(regret[:,0].argmax())],metrics,scores
def run(k):
    allcases=[];stats0=[];scores=[]
    for coupled in [True,False]:
        r,a,b,m,laws,test=world(k)
        if not coupled:laws=[np.add.outer(np.arange(6),np.arange(6))%6]*2
        net=Net()
        for _ in range(128):net.train(batch(r,a,m,laws))
        frozen=norm(net.low)
        for steps in (0,4,28):
            for _ in range(steps):
                c,x,y=batch(r,b,m,laws,True)[0];net.singles(c,x[:,0],y)
            for j,(x,g) in enumerate(test):
                ex,d,s=evaluate(net,j,x,g,a,b if steps else a,laws,frozen)
                allcases.append(ex);stats0.append(d);scores.extend(s)
    scores=np.array(scores);cost=scores.mean(1)
    return dict(k=k,cost=cost,data=allcases,metrics=stats0,win=cost[:,0]<cost[:,1]),scores
def stats(a):
    idx=np.random.default_rng([716,2]).integers(0,12,(50000,12))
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
