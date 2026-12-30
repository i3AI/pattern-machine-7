from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.questions_v1 import train,predict,select,bias

def run(seed):
    g=np.random.default_rng(seed)
    def orth(n):return np.linalg.qr(g.normal(size=(n,n)))[0]@np.diag(g.choice([-1,1],n))
    mix=orth(12)
    M=np.zeros((12,12))
    M[:9,:3]=np.eye(3).repeat(3,0)+g.normal(0,.25,(9,3))
    M[9:,3:6]=np.eye(3)
    order=g.permutation(12)
    M=(M/np.linalg.norm(M,axis=1)[:,None])[order]
    private=order>=9
    sd=g.uniform(.5,2,12)
    def samples(n,m,prob,noise,shift=False):
        u=g.normal(size=(n,12))*(sd if shift else 1)
        x=u@mix+g.normal(0,.05,(n,12))
        j=g.choice(len(m),size=n,p=prob)
        a=g.choice([-1,1],size=n)
        y=a*(u*m[j]).sum(1)+g.normal(size=n)*noise[j]
        return x,j,a,y
    x,j,a,y=samples(12288,M,np.where(private,.15,.55/9),np.where(private,.02,.2))
    tr=(j[:4096],a[:4096],y[:4096]);v=(j[4096:8192],a[4096:8192],y[4096:8192])
    w=train(x[:4096],*tr,12)
    picks=select(bias(x[:8192])@w,tr,v)+[g.choice(12,3,replace=False).tolist()]
    U=np.linalg.svd(w[:-1]*np.sqrt(np.bincount(tr[0])/4096),full_matrices=False)[0][:,:3]
    def codes(q):
        p=bias(q)@w
        return [p[:,l] for l in picks]+[q@U,q]
    def readers(q,labels,n):
        return [train(z,*labels,n) for z in codes(q)]
    def apply(q,k,b,r):
        return np.stack([predict(z,k,b,W) for z,W in zip(codes(q),r)],1)
    old=readers(x[:4096],tr,12)
    s=slice(8192,None)
    out=apply(x[s],j[s],a[s],old)
    existing=((out-y[s,None])**2).mean(0)
    familiar=[]
    for i in range(12):
        h=np.flatnonzero(j[s]==i)[0]
        familiar.append(dict(x=x[s][h],control=i,action=a[s][h],truth=y[s][h],pred=out[h],candidate=a[s][h]*(bias(x[s][h:h+1])@w)[0,i]))
    scores=np.zeros((2,2,7));examples=[]
    for group in range(2):
        m=np.zeros((3,12));m[:,3*group:3*group+3]=orth(3)
        q,*labels=samples(128,m,None,np.full(3,.05))
        r=readers(q,labels,3)
        for shift in range(2):
            q,k,b,t=samples(2048,m,[.8,.1,.1] if shift else None,np.full(3,.05),shift)
            p=apply(q,k,b,r)
            loss=(p-t[:,None])**2
            scores[shift,group]=loss.mean(0)
            for i in [0,loss[:,0].argmax(),(loss[:,4]-loss[:,0]).argmax()]:
                examples.append(dict(x=q[i],control=k[i],action=b[i],truth=t[i],pred=p[i],loss=loss[i],codes=[z[0] for z in codes(q[i:i+1])]))
    avg=scores.mean(1)
    gates=[[r[0]<=.75*r[4],r[0]<=.75*r[1],r[0]<=.75*r[2],r[0]<=1.1*r[5]+.01,np.all(scores[i,:,0]<=scores[i,:,4]+.10)] for i,r in enumerate(avg)]
    return dict(seed=seed,private=private,picks=picks,counts=np.bincount(tr[0]),score=scores,existing=existing,examples=examples,familiar=familiar,gates=gates,passes=bool(np.all(gates)),helps=bool(existing[0]<=.9*existing[4]))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(35800,35820)],default=lambda x:x.tolist(),allow_nan=False))
