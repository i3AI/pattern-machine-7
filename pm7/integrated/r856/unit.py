import numpy as np
from pm7.integrated.r851.unit import update,predict

def live(old,x,m):
    w=old['fast'][0].copy();u=old['upper'][0].copy()
    t=old['tail'].copy();h=old['buf'].copy()
    last=old['last'][0].copy();s=old['prior'][0].copy();up=old['up'][0].copy()
    rows=[]
    for z,v in zip(x,m):
        q=np.concatenate([h[-2:].ravel(),[1],s,up])
        s=predict(u,q)
        f=[]
        for y,a in zip(z,v):
            b=np.concatenate([t[-2:].ravel(),[1],last,s])
            last=predict(w,b);f.append(last)
            update(w,b,np.where(a,y-.5-last,0))
            t[:-1]=t[1:];t[-1]=np.where(a,y-.5,0)
        rows.append((np.concatenate([h[-1],up,s,f[0]]),np.stack(f)+.5,s+.5))
        up=np.mean(f,0)
        n=v.sum(0);mean=np.where(v,z-.5,0).sum(0)/np.maximum(n,1)
        update(u,q,(mean-s)*(n>0))
        h[:-1]=h[1:];h[-1]=mean
    return dict(zip('state P S'.split(),map(np.stack,zip(*rows))),fast=w,upper=u,tail=t,buf=h,last=last,prior=s,up=up)

def fit(f,y,ix):
    a=f[ix];avg=a.mean(0);sd=np.maximum(a.std(0),1e-6)
    q=np.column_stack([(f-avg)/sd,np.ones(len(f))])
    w=np.linalg.solve(q[ix].T@q[ix]+np.eye(q.shape[1])*.01*len(ix),q[ix].T@y[ix])
    return q@w,w,avg,sd

def valid(a,b):
    ix=np.arange(a,b)
    return ix[ix%128!=127]

def ask(state,x,m,k):
    r=np.random.default_rng([856,k,2])
    z=np.where(m,x-.5,0)*2
    change=z[:,4:].mean(1)-z[:,:4].mean(1)
    norm=np.linalg.norm(change[:384],axis=1)
    ids=r.choice(np.flatnonzero(norm>0),32,replace=False)
    templates=change[ids]/norm[ids,None]
    y=np.maximum(0,change@templates.T)
    f=np.column_stack([state,np.ones(len(state))])
    q=f[384:768]
    weights=np.linalg.solve(q.T@q+.01*len(q)*np.eye(49),q.T@y[384:768])
    ans=np.maximum(0,f@weights)
    goal=np.roll(change,-1,axis=0)
    train=valid(768,959);test=valid(960,1151)
    def score(ix):
        p=fit(ans[:,ix],goal,train)[0]
        return np.square(p[test]-goal[test]).mean()
    chosen=[];scores=[score([])]
    for _ in range(4):
        best,j=min((score(chosen+[i]),i) for i in range(32) if i not in chosen)
        if best>=scores[-1]:break
        scores.append(best);chosen.append(j)
    practice=y[384:768]
    ac=np.diag(np.corrcoef(practice[1:].T,practice[:-1].T)[:32,32:])
    ids4=np.stack([chosen+[-1]*(4-len(chosen)),practice.var(0).argsort()[-4:],np.nan_to_num(ac).argsort()[-4:],r.choice(32,4,replace=False)])
    groups=[np.column_stack([ans,np.zeros(len(ans))])[:,a] for a in ids4]
    groups+=[state[:,j:j+12].reshape(-1,4,3).mean(2) for j in [24,36]]
    mean=z.mean(1);target=np.roll(mean,-1,axis=0)-mean
    train=valid(1152,1536)
    inputs=groups+[state]
    preds=np.stack([fit(g,target,train)[0] for g in inputs]+[np.zeros_like(mean)],1)
    pair=r.random((len(x),12)).argsort(1)[:,:2]
    return dict(pred=preds,pair=pair,channels=np.stack(groups,1),ids=ids,selected=ids4,templates=templates,weights=weights,ans=ans,scores=np.array(scores))

