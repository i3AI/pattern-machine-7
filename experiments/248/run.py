from pathlib import Path
import numpy as np,runpy,json
here=Path(__file__).resolve().parent
streams=runpy.run_path(str(here.parent/'247/run.py'))['streams']
sig=lambda z:1/(1+np.exp(-z))
def init(n,rng,gru):
    def W(i,j):return rng.uniform(-np.sqrt(6/(i+j)),np.sqrt(6/(i+j)),(n,i,j))
    def layer(i,j):return [np.concatenate([W(i,j),np.zeros((n,1,j))],axis=1)]
    if gru:return [np.concatenate([layer(13,12)[0],layer(13,12)[0]],axis=2)]+layer(13,12)+layer(12,4)
    return layer(12,32)+layer(32,4)
def bias(x):return np.concatenate([x,np.ones_like(x[...,:1])],axis=-1)
def mv(x,W):return np.einsum('bi,bij->bj',x,W)
def outer(x,y):return x[:,:,None]*y[:,None,:]
def gru(X,h,theta,Y=None):
    A,B,C=theta;states=[];cache=[]
    for x in X.T:
        z=bias(np.column_stack([x,h]));r,u=np.split(sig(mv(z,A)),2,axis=1)
        v=bias(np.column_stack([x,r*h]));c=np.tanh(mv(v,B))
        if Y is not None:cache.append((h,r,u,c,z,v))
        h=u*h+(1-u)*c;states.append(h)
    H=np.stack(states,axis=1);O=bias(H);p=sig(O@C)
    if Y is None:return p,H
    e=np.zeros_like(p);e[:,11:-4]=(p[:,11:-4]-Y)/(Y.shape[1]*4)
    dC=O.transpose(0,2,1)@e;dH=e@C[:,:-1].transpose(0,2,1)
    dA=np.zeros_like(A);dB=np.zeros_like(B);dh=0
    for j in reversed(range(len(cache))):
        h,r,u,c,z,v=cache[j];dh=dh+dH[:,j]
        dc=dh*(1-u)*(1-c*c);du=dh*(h-c)*u*(1-u)
        dB+=outer(v,dc);dv=mv(dc,B[:,1:-1].transpose(0,2,1))
        dr=dv*h*r*(1-r);gate=np.column_stack([dr,du])
        dA+=outer(z,gate)
        dh=dh*u+dv*r+mv(gate,A[:,1:-1].transpose(0,2,1))
    return p,H,[dA,dB,dC]
def windows(X):return np.lib.stride_tricks.sliding_window_view(X,12,axis=1)
def flat(X,theta,Y=None):
    A,B=theta;V=bias(windows(X)[:,:-4]);h=np.tanh(V@A);Z=bias(h);p=sig(Z@B)
    if Y is None:return p
    e=(p-Y)/(Y.shape[1]*4)
    return p,[V.transpose(0,2,1)@((e@B[:,:-1].transpose(0,2,1))*(1-h*h)),Z.transpose(0,2,1)@e]
def verify():
    r=np.random.default_rng(110);X=r.choice([-1.,1.],(1,24));Y=r.integers(2,size=(1,9,4));h=np.zeros((1,12))
    for recurrent in (False,True):
        T=init(1,r,recurrent)
        def loss():
            if recurrent:p,_,D=gru(X,h,T,Y);p=p[:,11:-4]
            else:p,D=flat(X,T,Y)
            return -np.log(np.where(Y,p,1-p)).mean(),D
        _,D=loss()
        for t,d in zip(T,D):
            for j in r.choice(t.size,16,replace=False):
                x=t.flat[j];t.flat[j]=x+1e-5;a=loss()[0];t.flat[j]=x-1e-5;b=loss()[0];t.flat[j]=x
                assert abs((a-b)/2e-5-d.flat[j])<1e-7
def adam(T):
    M=[np.zeros_like(t) for t in T];V=[np.zeros_like(t) for t in T]
    def step(D,i):
        scale=np.maximum(1,np.sqrt(sum((d*d).sum((1,2),keepdims=True) for d in D)))
        for t,d,m,v in zip(T,D,M,V):
            g=d/scale;m*=.9;m+=.1*g;v*=.999;v+=.001*g*g
            t-=.01*(m/(1-.9**i))/(np.sqrt(v/(1-.999**i))+1e-8)
    return step
def targets(z):return np.lib.stride_tricks.sliding_window_view(z,16,axis=1)[:,:,12:]
def table(z):
    blocks=z.reshape(-1,64)
    h=(windows(blocks)[:,:-4]@(2**np.arange(11,-1,-1))).reshape(len(z),-1)
    y=targets(blocks).reshape(len(z),-1,4)
    p=None;rows=0;M={}
    for j in [4,8,12]:
        ix=h%(1<<j)+np.arange(len(z))[:,None]*(1<<j)
        n=np.bincount(ix.ravel(),minlength=len(z)*(1<<j));rows=rows+(n>0).reshape(len(z),-1).sum(1)
        v=np.column_stack([np.bincount(ix.ravel(),weights=y[:,:,k].ravel(),minlength=len(n)) for k in range(4)])
        p=(v+(.5 if j==4 else 4*p.reshape(len(z),-1,4)[:,np.arange(1<<j)%(1<<(j-4))].reshape(-1,4)))/(n[:,None]+(1 if j==4 else 4))
        M[j]=p.reshape(len(z),-1,4),rows
    return M
def run():
    data=[(s,k,z) for s in range(14700,14720) for k,z in streams(s)]
    z=np.array([v for s,k,v in data]);X=2.*z-1;n=len(z)
    rng=np.random.default_rng(14800);T=init(n,rng,True);W=init(n,rng,False)
    recur=adam(T);trainflat=adam(W);h=np.zeros((n,12))
    for j in range(192):
        sl=slice(64*j,64*j+64);Y=targets(z[:,sl])
        _,H,D=gru(X[:,sl],h,T,Y);h=H[:,-1]
        recur(D,j+1);trainflat(flat(X[:,sl],W,Y)[1],j+1)
    Z=z[:,12288:];V=X[:,12288:];Y=targets(Z)
    P,H=gru(V,h,T);idx=np.arange(0,Y.shape[1],12)
    models=dict(gru=P[:,11:-4],window=flat(V,W))
    R=np.empty((n,len(idx),4));state=np.zeros((n,12))
    for j in range(12):
        x=V[:,idx+j]
        if j==0:state=np.zeros((n,len(idx),12))
        Z0=bias(np.concatenate([x[:,:,None],state],axis=2))
        r,u=np.split(sig(Z0@T[0]),2,axis=2)
        c=np.tanh(bias(np.concatenate([x[:,:,None],r*state],axis=2))@T[1])
        state=u*state+(1-u)*c
    R=sig(bias(state)@T[2])
    chk,_=gru(V[:,:12],np.zeros_like(h),T)
    assert np.allclose(chk[:,-1],R[:,0])
    D=table(z[:,:12288]);q=windows(Z)[:,:-4]@(2**np.arange(11,-1,-1))
    for k,w in [('raw12',12),('recent',4)]:
        models[k]=D[w][0][np.arange(n)[:,None],q%(1<<w)]
    out=[]
    def loss(p,t):
        assert np.all((p>0)&(p<1))
        return -np.log2(np.where(t,p,1-p)).mean(0)
    for i,(s,k,v) in enumerate(data):
        if not i%4:out.append(dict(seed=s))
        ids=idx[:12]
        row=dict(inputs=windows(Z)[i,ids],truth=Y[i,ids],hidden=H[i,ids+11],before=np.vstack([h[i],H[i,ids[1:]-1]]),reset=state[i,:12],models={})
        for name,u in {**models,'reset':R}.items():
            p=u[i] if name=='reset' else u[i,idx]
            row['models'][name]=dict(prob=p[:12],paired=loss(p,Y[i,idx]),full=None if name=='reset' else loss(u[i],Y[i]),rows=int(D[12 if name=='raw12' else 4][1][i]) if name in ('recent','raw12') else 0)
        def avg(m,f):return row['models'][m][f][[0,3]].mean()
        row['uses']=bool(avg('gru','paired')+.02<=avg('reset','paired'))
        row['pass']=bool(row['uses'] and all(avg('gru',f)+.02<=min(avg('window',f),avg('raw12',f)) for f in ['paired','full']))
        out[-1][k]=row
    return out
if __name__=='__main__':
    verify()
    (here/'results.json').write_text(json.dumps(run(),default=lambda x:x.tolist(),allow_nan=False))
