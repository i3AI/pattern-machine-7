import numpy as np
from pm7.integrated.r861.unit import replay

def encode(x,m,w,u):
    f=[]
    for a,b in [(0,768),(768,1024)]:
        d=replay(x[a:b],m[a:b],w,u,0)[2]
        f.append(np.where(m[a:b],x[a:b],d['P']).transpose(0,2,1,3).reshape(-1,2,12))
    return np.vstack(f)
def cca(a,b):
    def inv(x):
        s,q=np.linalg.eigh(x.T@x/len(x)+.01*np.eye(12))
        return (q/np.sqrt(s))@q.T
    p,q=inv(a),inv(b)
    l,_,r=np.linalg.svd(p@a.T@b@q)
    return np.stack([p@l[:,:4],q@r.T[:,:4]])
def aligned(a,b,p,q):
    l,_,r=np.linalg.svd((b@q).T@(a@p))
    return np.stack([p,q@l@r])
def reader(q,y,m):
    avg=q.mean(0);sd=np.maximum(q.std(0),1e-6)
    x=np.column_stack([(q-avg)/sd,np.ones(len(q))])
    ws=[]
    for i,v in enumerate(m.T):
        a=x[v]
        w=np.linalg.solve(a.T@a+.01*len(a)*np.eye(x.shape[1]),a.T@(y[v,i]-.5))
        ws.append(np.r_[w[:-1]/sd,w[-1]-avg@(w[:-1]/sd)])
    return np.stack(ws)
def study(f,x,m,p,seed):
    r=np.random.default_rng(seed)
    mu=f[:2048].mean(0)
    a,b=(f[:2048]-mu).transpose(1,0,2)
    pc=lambda t:np.linalg.eigh(t.T@t)[1][:,-4:]
    rand=lambda:np.linalg.qr(r.normal(size=(12,4)))[0]
    basis=np.stack([cca(a,b),aligned(a,b,pc(a),pc(b)),cca(a,np.roll(b,37,axis=0)),aligned(a,b,rand(),rand()),np.stack([pc(a),pc(a)[p]])])
    code=np.einsum('tsj,msji->tsmi',f-mu,basis)
    q=np.concatenate([code[:-1],code[1:]],3)
    full=np.concatenate([f[:-1],f[1:]],2)
    out=[];ws=[]
    train=np.arange(2048,6139);test=np.arange(6144,8187)
    for lag in [1,4]:
        y=x[train+1+lag,0];v=m[train+1+lag,0]
        pred=[];weights=[]
        for i in range(8):
            t=q[:,:,min(i,4)] if i<5 else q[:,:,0]
            if i==6:t=full
            w=reader(t[train,int(i==6)],x[train+1,0],m[train+1,0]) if i==5 else reader(t[train,int(i==6)],y,v)
            pred.append(np.clip(.5+t[test,int(i!=7)]@w[:,:-1].T+w[:,-1],0,1))
            weights.append(np.pad(w,((0,0),(0,25-w.shape[1]))))
        pred.append(np.broadcast_to((y*v).sum(0)/v.sum(0),y.shape[1:])[None].repeat(len(test),0))
        out.append(np.stack(pred,1));ws.append(np.stack(weights))
    return dict(pred=np.stack(out),weights=np.stack(ws),basis=basis,mu=mu,code=code)

