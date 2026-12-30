from pm7.integrated.r826.unit import *
def fit(F,s,y,eligible):
    # Same ridge as 816 with 64 zero columns removed and four identical ones
    # collapsed to one column of twos. The 4 repeated rows cancel in the penalty.
    W=np.zeros((65,4))
    for j in range(4):
        mask=(s==j)&eligible
        if mask.any():
            a=F[mask]
            W[:,j]=np.linalg.solve(a.T@a+.01*len(a)*np.eye(65),a.T@y[mask])
    return W

class Adaptive(Loop):
    def deploy(self,Z,T,random,probe,F0,s0,train):
        (M,F,_),(L,G,_)=Z
        self.h=np.repeat(self.h[:1],6,axis=0)
        n=len(F)
        feats=np.column_stack([np.concatenate([F0,M.reshape(n,64)]),np.full(n+2048,2.)])
        selected=np.zeros((2048+n,6),int);selected[:2048]=s0[:,None]
        labels=np.zeros((2048+n,6));labels[:2048]=train[:,0,None];labels[:2048,3]=train[:,1]
        eligible=np.ones_like(labels,dtype=bool);eligible[2048:,2]=probe
        ranks=[];now=[];P=[];shadow=[];j=np.arange(6)
        for i in range(n):
            b=i+2048
            if i%64==0:
                sl=slice(b-512 if i else 0,b)
                new=np.stack([fit(feats[sl],selected[sl,m],labels[sl,m],eligible[sl,m]) for m in range(4)])
                if not i:frozen=new[0].copy()
                W=np.concatenate([new,frozen[None]])
            r=np.vstack([feats[b]@W,np.eye(4)[random[i]]])
            s=r.argmax(1)
            if probe[i]:s[[0,2,3,4]]=random[i]
            selected[b]=s
            h=.9*self.h
            p,v,u=self.forecast(h,M[i],F[i])
            y=T[i,0,s]
            self.h=self.observe(h,v,u,s,y)*.9**4
            future=self.forecast(self.h,L[i],G[i])[0]
            other=self.forecast(h*.9**4,L[i],G[i])[0]
            truth=T[i,1,s]
            labels[b]=((other[j,s]-truth)**2-(future[j,s]-truth)**2).mean((1,2))
            labels[b,3]=np.square(p[3,s[3]]-y[3]).mean()
            ranks.append(r);now.append(p);P.append(future);shadow.append(other)
        return dict(P=P,A=selected[2048:],R=ranks,now=now,shadow=shadow,labels=labels[2048:])

