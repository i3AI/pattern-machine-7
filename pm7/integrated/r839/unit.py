from pm7.integrated.r836.unit import np,vector,adjust,advance,Learner
def contexts(pred,last,noise):
    z=np.column_stack([np.stack([pred,last]),np.full(2,.2)])
    z/=np.linalg.norm(z,axis=1,keepdims=True)
    return np.vstack([z,noise,np.eye(13)[-1]])
def effective(W,z):
    return W[:,:,:25]+np.einsum('km,kimp->kip',z,W[:,:,25:].reshape(6,12,13,25))
def evaluate(W,Q,z):
    return np.clip(.5+Q@effective(W,z).transpose(0,2,1),0,1).transpose(1,0,2)
def pad(z):return np.vstack([z,np.zeros((2,13))])

def learn(W,start,x,m,probes,k):
    r=np.random.default_rng([839,k,1])
    noise=r.normal(size=(len(x)//16+180,13));noise/=np.linalg.norm(noise,axis=1,keepdims=True)
    U=np.zeros((12,25));past=np.zeros((2,12))
    W=np.repeat(np.pad(W,((0,0),(0,325)))[None],6,axis=0)
    buf=np.vstack([start,np.where(m,x-.5,0.)])
    Q=np.column_stack([buf[:-2],buf[1:-1],np.ones(len(x))])
    P=[];G=[];A=[];H=[];test=[];saved=[];upper=[];context=[];ix=len(x)//16
    for b in range(len(x)//16):
        q=vector(past)
        pred=np.clip(U@q,-.5,.5)
        z=pad(contexts(pred,past[-1],noise[b]))
        G.append(z);A.append(pred);H.append(past.copy())
        sl=slice(b*16,b*16+16)
        for i in range(sl.start,sl.stop):
            u=Q[i]
            f=np.concatenate([np.broadcast_to(u,(6,25)),(z[:,:,None]*u).reshape(6,325)],1)
            p=np.clip(.5+np.einsum('kij,kj->ki',W,f),0,1);P.append(p)
            err=np.where(m[i],x[i]-p,0.)
            rate=np.array([.35,.35,.35,.35,.35,.175])/(1+(f*f).sum(1))
            W+=err[:,:,None]*(rate[:,None]*f)[:,None]
        count=m[sl].sum(0)
        actual=np.where(m[sl],x[sl]-.5,0.).sum(0)/np.maximum(1,count)
        adjust(U,q,(actual-pred)*(count>0))
        past[0]=past[1];past[1]=actual
        if sl.stop%3072==0:
            saved.append(W.copy());upper.append(U.copy())
            for seq in probes[len(saved)-1]:
                for i in range(32,len(seq),16):
                    h=seq[i-32:i].reshape(2,16,12).mean(1)-.5
                    v=np.clip(U@vector(h),-.5,.5)
                    ctx=pad(contexts(v,h[-1],noise[ix]));ix+=1
                    f=np.column_stack([seq[i-2:i+14]-.5,seq[i-1:i+15]-.5,np.ones(16)])
                    test.append(evaluate(W,f,ctx));context.append(ctx)
    return dict(P=P,G=G,A=A,H=H,Q=Q,test=np.vstack(test).reshape(3,3,320,6,12),ctx=np.array(context).reshape(3,3,20,6,13),
                saved=saved,upper=upper,past=past,tail=buf[-2:])
