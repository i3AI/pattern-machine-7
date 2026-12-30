import numpy as np,json
from pathlib import Path
def freq(A):return (A+.5)/(A.sum(-1,keepdims=True)+6)
def ward(C):
    n,roles,d=C.shape
    counts=C.sum(2,keepdims=True)
    x=np.where(counts>0,C/np.maximum(1,counts),1/d).reshape(n,-1)
    w=np.maximum(counts.sum((1,2)),1e-9);m=np.arange(n);out={}
    while True:
        if len(w)<=5:out[len(w)]=m.copy()
        if len(w)==1:break
        dist=((x[:,None]-x[None])**2).sum(2)/(1/w[:,None]+1/w[None])
        dist[np.tril_indices(len(w))]=np.inf
        a,b=divmod(int(dist.argmin()),len(w));x[a]=(x[a]*w[a]+x[b]*w[b])/(w[a]+w[b]);w[a]+=w[b]
        x=np.delete(x,b,axis=0);w=np.delete(w,b);m[m==b]=a;m[m>b]-=1
    return out
def merge(C,g):
    A=np.zeros((g.max()+1,C.shape[-1]));np.add.at(A,g,C)
    return A
def models(C):
    L=ward(np.stack([C.sum(1),C.sum(0)],1));out={};M=C.reshape(-1,12)
    for k,g in L.items():
        pair=(g[:,None]*k+g).ravel();H=merge(M,pair);U=ward(H[:,None,:])
        out[k,0]=(freq(H),g,np.arange(k*k),pair)
        for j in range(1,min(5,k*k)+1):
            u=U[j];out[k,j]=(freq(merge(H,u)),g,u,u[pair])
    return out
def equiv(x,y):return np.array_equal(x[:,None]==x,y[:,None]==y)
def world(seed,k,m):
    r=np.random.default_rng([seed,k,m]);ids=r.permutation(24);t=ids%k;side=(ids//k)%2
    allowed=np.flatnonzero((side[:,None]==side).ravel());test=np.setdiff1d(np.arange(576),allowed)
    x,y=np.indices((k,k))
    rule={(1,1):x,(4,2):(x+y>=4).astype(int),(2,4):2*x+y,(3,3):np.maximum(x,y)}[k,m]
    labels=rule[t[:,None],t].ravel();lamps=r.permutation(12)[:m]
    truth=np.eye(12)[lamps[labels]]*.85+.15/12
    inputs=r.choice(allowed,4096);Y=np.where(r.random(4096)<.85,lamps[labels[inputs]],r.integers(12,size=4096))
    C=np.zeros((24,24,12));scores={};live=[];history=[]
    def choice(single):return min((v for v in scores if (v[1]==0)==single),key=lambda v:(scores[v],v))
    for i in range(0,4096,128):
        ix=inputs[i:i+128];z=Y[i:i+128]
        if i:
            M=models(C)
            if not scores:scores={key:0. for key in M}
            picked=choice(False);history.append(picked)
            for key,(P,g,u,rows) in M.items():
                loss=-np.log2(P[rows[ix],z]).sum();scores[key]+=loss
                if key==picked:live.append(loss)
        else:live.append(128*np.log2(12))
        np.add.at(C,(ix//24,ix%24,z),1)
    assert (C.reshape(-1,12)[test]==0).all()
    M=models(C);out={}
    for name,key in dict(select=choice(False),binary=(2,2),single=choice(True),known=(k,m)).items():
        P,g,u,rows=M[key];v=P[rows[test]]
        out[name]=dict(k=key[0],m=len(P),g=g,u=u,correct=equiv(g,t) and equiv(rows,labels),tv=abs(v-truth[test]).sum(1).mean()/2,outputs=v[:24])
    v=np.tile(freq(C.sum((0,1))),(len(test),1))
    out['direct']=dict(tv=abs(v-truth[test]).sum(1).mean()/2,outputs=v[:24])
    return dict(k=k,m=m,classes=t,rule=rule,lamps=lamps,test=test[:24],truth=truth[test[:24]],live=sum(live)/4096,history=history,scores=[[i,j,l] for (i,j),l in scores.items()],models=out)
if __name__=='__main__':
    (Path(__file__).with_name('results.json')).write_text(json.dumps([dict(seed=i,**{n:world(i,k,m) for n,k,m in [('null',1,1),('threshold',4,2),('ordered',2,4),('maximum',3,3)]}) for i in range(4800,4820)],default=lambda a:a.tolist()))
