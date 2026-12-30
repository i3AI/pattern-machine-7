import numpy as np
from pm7.integrated.r851.unit import update,predict

def live(old,x,order):
    def clone(n):return np.stack([old[n][0]]*5)
    W,U,t,h,last,s,up,A,c,prev=[clone(n) for n in ('fast','upper','tail','buf','last','prior','up','w0','t0','last0')]
    B=np.zeros_like(A);hist=np.zeros_like(c);value=np.zeros_like(prev)
    rows=[];ones=np.ones((5,1))
    for i,z in enumerate(x):
        q=np.hstack([h[:,-2:].reshape(5,24),ones,s,up])
        s=predict(U,q);frames=[]
        for j,(y,rank) in enumerate(zip(z,order[i])):
            f=np.hstack([t[:,-2:].reshape(5,24),ones,last,s])
            last=predict(W,f)
            v=np.hstack([c.reshape(5,24),ones,prev,.125-last**2])
            risk=np.clip(.125+np.einsum('mij,mj->mi',A,v),.0001,1)
            b=np.hstack([hist.reshape(5,24),ones,value,risk])
            value=predict(B,b)
            scores=value.copy();scores[1]=risk[1];scores[2]=risk[2]*(W[2,:,12:24]**2).sum(0)
            scores[4]=0.
            scores[:,rank<3]=100
            a=np.lexsort((np.broadcast_to(rank,scores.shape),-scores),axis=1).argsort(1)<6
            err=np.where(a,y-.5-last,0)
            if j:
                diff=10*(((alt[:,:,rank<3]-y[rank<3])**2).mean(2)-(err[:,rank<3]**2).mean(1)[:,None])
                diff=np.where(purchased,diff,0)
                teacher=diff.copy()
                teacher[3,purchased[3]]=np.roll(diff[3,purchased[3]],1)
                update(B,pending,(teacher-value0)*purchased)
                hist[:,0]=hist[:,1];hist[:,1]=teacher
                frames[-1][-1]=diff
            else:
                hist[:,0]=hist[:,1];hist[:,1]=0
            pending=b;value0=value;purchased=a
            update(W,f,err);update(A,v,(err**2-risk)*a)
            c[:,0]=c[:,1];c[:,1]=np.where(a,err**2-.125,0)
            prev=risk-.125
            t[:,:-1]=t[:,1:];t[:,-1]=np.where(a,y-.5,0)
            if j<7:
                nextq=np.hstack([t[:,-2:].reshape(5,24),ones,last,s])
                full=np.einsum('mij,mj->mi',W,nextq)
                change=.175*err*((nextq*f).sum(1)[:,None]-f[:,12:24]*t[:,-1])/(1+(f*f).sum(1))[:,None]
                alt=np.clip(.5+full[:,None]-W[:,:,12:24].transpose(0,2,1)*t[:,-1,:,None]-np.eye(12)*change[:,:,None],0,1)
            frames.append([last+.5,risk,a,value,t[:,-1].copy(),np.zeros_like(value)])
        P,R,M,V,observed,G=map(np.stack,zip(*frames))
        count=M.sum(0);mean=observed.sum(0)/np.maximum(1,count)
        update(U,q,(mean-s)*(count>0))
        h[:,:-1]=h[:,1:];h[:,-1]=mean
        up=P.mean(0)-.5
        rows.append((P,R,M,V,G,s+.5))
    return dict(zip('P risk mask value gain S'.split(),map(np.stack,zip(*rows))),fast=W,upper=U,tail=t,buf=h,last=last,prior=s,up=up,w0=A,t0=c,last0=prev,B=B,hist=hist,previous=value)

