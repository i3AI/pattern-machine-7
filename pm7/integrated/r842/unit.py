from pm7.integrated.r839.unit import vector,adjust,np

def association(x,y,m,n,cmd):
    maps=[];counts=[]
    for j in range(12):
        sel=cmd==j
        a=x[sel]-.5;b=y[sel]-.5
        u=m[sel]*1.;v=n[sel]*1.
        counts.append(v.T@u)
        def sums(z,w):return (v*z).T@(u*w)/np.maximum(counts[-1],1)
        c=sums(b,a)-sums(b,1)*sums(1,a)
        sd=np.sqrt(np.maximum(1e-12,(sums(b*b,1)-sums(b,1)**2)*(sums(1,a*a)-sums(1,a)**2)))
        maps.append(c/sd)
    return np.stack(maps),np.stack(counts)

def compose(m,pairs):return np.stack([m[b]@m[a] for a,b in pairs])
def planning(old,x,m,c,pairs,true):
    W=old['fast'].copy();U=old['slow'].copy()
    past=old['past'].copy();tail=old['tail'].copy()
    F=[];S=[];M=[];states=[]
    for b,v in zip(x,m):
        q=vector(past)
        prior=np.clip(U@q,-.5,.5)
        for y,h in zip(b,v):
            f=np.r_[tail.flatten(),1.]
            p=np.clip(.5+W@f,0,1)
            adjust(W,f,np.where(h,y-p,0.))
            tail[0]=tail[1];tail[1]=np.where(h,y-.5,0.)
        count=v.sum(0)
        mean=np.where(v,b-.5,0.).sum(0)/np.maximum(count,1)
        adjust(U,q,(mean-prior)*(count>0))
        past[0]=past[1];past[1]=mean
        F.append(np.clip(.5+W@np.r_[tail.flatten(),1.],0,1))
        S.append(np.clip(.5+U@vector(past),0,1))
        M.append(.5+mean);states.append(past.copy())
    f,s,a=map(np.stack,(F,S,M))
    mix=(f+s+a)/3
    hard=np.eye(12)[c.argmax(2)]
    soft=np.maximum(c,0);soft/=np.maximum(1e-10,soft.sum(2,keepdims=True))
    op=compose(hard,pairs)
    maps=np.stack([op,np.broadcast_to(hard[4:].mean(0),op.shape),np.broadcast_to(np.eye(12),op.shape),compose(soft,pairs),op,op,op,true])
    inp=np.stack([mix]*4+[(s+a)/2,(f+a)/2,a,mix],1)
    return dict(F=f,S=s,M=a,states=np.stack(states),fast=W,slow=U,past=past,tail=tail,maps=maps,inp=inp)

