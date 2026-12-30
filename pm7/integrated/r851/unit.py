import numpy as np

def update(W,q,err):
    W+=err[...,None]*(.175*q/(1+(q*q).sum(-1,keepdims=True)))[...,None,:]

def predict(W,q):
    return np.clip(np.einsum('...ij,...j->...i',W,q),-.5,.5)

def probe(W,ref):
    out=[]
    for z,v in ref:
        q=np.column_stack([np.where(v,z-.5,0)[1:-1,-2:].reshape(-1,24),np.ones(len(z)-2)])
        out.append(((predict(W,q)+.5-z[2:,0])**2).mean())
    return out

def learn(old,x,m,ref):
    W=np.repeat(old['fast'][3,:1],2,0)
    past=np.zeros((18,12));past[-2:]=old['tail'][3]
    U=np.zeros((4,12,25));D=np.zeros((12,217))
    hist=np.zeros((3,2,12));stale=np.zeros(12)
    num=np.zeros((7,2));den=num.copy()
    records=[];probes=[probe(W[0],ref)]
    for i,(z,v) in enumerate(zip(x,m)):
        q=np.column_stack([np.vstack([hist.reshape(3,24),past[-2:].ravel()]),np.ones(4)])
        qd=np.r_[past.ravel(),1.]
        s=predict(U,q);d=predict(D,qd)
        msg=np.stack([s[0],s[1],d,s[3],s[2],stale,np.zeros(12)])
        stale=s[0].copy()
        t=np.tile(past[-2:],(2,1,1))
        roll=[]
        for _ in range(8):
            f=predict(W,np.column_stack([t.reshape(2,24),np.ones(2)]))
            roll.append(f);t[:,0]=t[:,1];t[:,1]=f
        base=np.stack([roll[0],np.mean(roll,0)],1)[[0,0,0,0,1,0,0]]
        alpha=np.clip(num/(den+.01),0,1);alpha[-1]=0
        delta=msg[:,None]-base
        p=.5+base+alpha[:,:,None]*delta
        records.append((p,alpha,msg,base,past.copy(),hist.copy(),W.copy(),U.copy(),D.copy()))
        seen=np.where(v,z-.5,0)
        actual=[]
        for a,b in zip(seen,v):
            f0=np.r_[past[-2:].ravel(),1.]
            y=predict(W,f0)
            actual.append(y)
            update(W[0],f0,(a-y[0])*b)
            past[:-1]=past[1:];past[-1]=a
        count=v.sum(0)
        mean=seen.sum(0)/np.maximum(1,count)
        update(U,q,(mean-s)*(count>0))
        update(D,qd,(mean-d)*(count>0))
        mask=np.stack([v[0],count>0])
        err=np.stack([seen[0],mean])-base
        num=.97*num+(delta*err*mask).sum(2)
        den=.97*den+(delta**2*mask).sum(2)
        hist[:,0]=hist[:,1]
        a,b=np.mean(actual,0)
        hist[:,1]=np.stack([a,mean,b])
        if i%128==127:probes.append(probe(W[0],ref))
    return dict(zip('P alpha msg base past hist W U D'.split(),map(np.stack,zip(*records))),fast=W,upper=U,direct=D,tail=past,buf=hist,num=num,den=den,probes=np.array(probes))

