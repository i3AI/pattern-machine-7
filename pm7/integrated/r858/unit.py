import numpy as np
from pm7.integrated.r851.unit import update,predict
def live(old,x,order):
    def clone(n):return np.stack([old[n]]*4)
    W,U,t,h,last,s,up,A,b,g,c,prev=[clone(n) for n in ('fast','upper','tail','buf','last','prior','up','w0','b0','g0','t0','last0')]
    rows=[];ones=np.ones((4,1));ar=np.arange(4)
    for i,z in enumerate(x):
        q=np.hstack([h[:,-2:].reshape(4,24),ones,s,up])
        s=predict(U,q);frames=[]
        for y,rank in zip(z,order[i]):
            f=np.hstack([t[:,-2:].reshape(4,24),ones,last,s])
            last=predict(W,f)
            mag=.25-last**2
            v=np.hstack([c.reshape(4,24),ones,prev,mag-.125])
            risk=np.clip(.125+np.einsum('mij,mj->mi',A,v),.0001,1)
            feat=np.stack([mag,np.ones_like(mag)],2)
            cal=np.clip(feat[2]@np.linalg.solve(g[2],b[2]),.0001,1)
            scores=risk.copy();scores[2]=cal
            scores[[0,2]]+=2*(rank<3)
            a=np.lexsort((np.broadcast_to(rank,scores.shape),-scores),axis=1).argsort(1)<6
            a[3]=rank<6
            if i>=1536:a[:]=rank<6
            err=np.where(a,y-.5-last,0)
            update(W,f,err);update(A,v,(err**2-risk)*a)
            g=.97*g+feat.transpose(0,2,1)@(feat*a[:,:,None])
            b=.97*b+np.einsum('mij,mi->mj',feat,err**2)
            c[:,0]=c[:,1];c[:,1]=np.where(a,err**2-.125,0)
            prev=risk-.125
            t[:,:-1]=t[:,1:];t[:,-1]=np.where(a,y-.5,0)
            frames.append((last+.5,risk,a,cal,t[:,-1].copy()))
        P,R,M,C,V=map(np.stack,zip(*frames))
        count=M.sum(0);mean=V.sum(0)/np.maximum(1,count)
        update(U,q,(mean-s)*(count>0))
        h[:,:-1]=h[:,1:];h[:,-1]=mean
        up=P.mean(0)-.5
        rows.append((P,R,M,C,s+.5))
    return dict(zip('P risk mask cal S'.split(),map(np.stack,zip(*rows))),fast=W,upper=U,tail=t,buf=h,last=last,prior=s,up=up,w0=A,b0=b,g0=g,t0=c,last0=prev)

