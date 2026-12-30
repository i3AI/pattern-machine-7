from pathlib import Path
import numpy as np,json,importlib.util,math
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('m',here.parent/'070/run.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
N=32768;V=N+8192;L=V+16384
def history(x,d):
    return np.convolve(np.r_[np.zeros(d,int),x],2**np.arange(d),'valid')[:-1]
def fit(h,y):
    n=np.bincount(h,minlength=256);k=np.bincount(h,weights=y,minlength=256)
    a=m.select(n,k)
    c,trace=m.m.refine(a)
    T,conf=m.m.kernel(c)
    assert conf==0
    p=(np.bincount(a,weights=k)+.5)/(np.bincount(a,weights=n)+1)
    q=p[a[np.unique(c,return_index=True)[1]]]
    return a,c,T,q
def run(model,h,y):
    a,c,T,q=model
    z=c[h[0]];out=[]
    for b in y:
        out.append(q[z]);z=T[z,b]
    assert np.allclose(out,q[c[h]])
    return np.array(out)
def deep(h,y):
    n=[np.bincount(h,minlength=65536)];k=[np.bincount(h,weights=y,minlength=65536)]
    for _ in range(16):
        n.append(n[-1].reshape(2,-1).sum(0));k.append(k[-1].reshape(2,-1).sum(0))
    def visit(d,j):
        u=n[16-d][j];v=k[16-d][j]
        ev=math.lgamma(v+.5)+math.lgamma(u-v+.5)-math.lgamma(u+1)-math.log(math.pi)
        leaf=[(d,j,(v+.5)/(u+1))]
        if d==16:return ev,leaf
        if u<=1:return ev-math.log(2),leaf
        l,p=visit(d+1,j);r,q=visit(d+1,j+2**d)
        if l+r>ev:return l+r-math.log(2),p+q
        return ev-math.log(2),leaf
    z=np.zeros(65536);leaves=visit(0,0)[1]
    for d,j,v in leaves:z[j::2**d]=v
    return z,len(leaves)
def world(seed,control):
    rng=np.random.default_rng(seed);words=rng.choice(8,2,replace=False)
    prev=int(rng.integers(8))
    bits=np.zeros(L+32,int);prob=np.zeros(len(bits));event=np.zeros(len(bits),bool)
    stage=0
    for i,u in enumerate(rng.random(len(bits))):
        event[i]=stage==1
        prob[i]=[.125,.4 if control else .85 if prev in words else .25,0][stage]
        b=bits[i]=int(u<prob[i])
        if stage==1:prev=(2*prev+b)%8
        stage=stage+1 if b else 0
    h=history(bits,8)[32:];long=history(bits,16)[32:]
    y=bits[32:];prob=prob[32:];event=event[32:]
    assert np.array_equal(event,h%4==1)
    model=fit(h[:N],y[:N]);leaf=model[0][h]
    base=np.zeros(L);base[N:]=run(model,h[N:],y[N:])
    raw,size=deep(long[:N],y[:N])
    pred=dict(first=base,long=raw[long])
    def route(idxs,name,gate=True):
        z=base.copy();active=np.zeros(L,bool);detail=[]
        for k in np.unique(idxs):
            if k<0:continue
            idx=np.where(idxs==k)[0];n=int((idx<N).sum())
            if n<32:continue
            u=y[idx];hh=history(u,8)
            mod=fit(hh[8:n],u[8:n])
            q=run(mod,hh[n:],u[n:]);ii=idx[n:];sel=ii<V
            gain=float((((base[ii]-u[n:])**2-(q-u[n:])**2)[sel]).sum())
            use=not gate or gain>=2
            if use:z[ii]=q;active[ii]=True
            detail.append(dict(leaf=int(k),n=n,states=len(mod[-1]),gain=gain,use=bool(use)))
        pred[name]=z
        return active,detail
    active,info=route(leaf,'repeat')
    _,clock=route(np.arange(L)%8,'clock')
    _,given=route(event.astype(int)-1,'given',False)
    idx=np.where(event)[0];u=y[idx];hh=history(u,3);n=int((idx<N).sum())
    q=(np.bincount(hh[3:n],weights=u[3:n],minlength=8)+.5)/(np.bincount(hh[3:n],minlength=8)+1)
    z=base.copy();z[idx]=q[hh];pred['table']=z
    check=np.arange(L)>=V;opp=event&check
    demo=np.r_[np.where(opp)[0][:6],V,V+1]
    def stats(p):
        return dict(error=((p[check]-y[check])**2).mean(),distance=((p[opp]-prob[opp])**2).mean(),
            samples=p[demo].round(6).tolist())
    return dict(models={k:stats(p) for k,p in pred.items()},firstStates=len(model[-1]),longLeaves=size,
        info=info,clock=clock,given=given,precision=float((active&opp).sum()/max(1,(active&check).sum())),
        recall=float((active&opp).sum()/opp.sum()),opportunities=int(opp.sum()),words=words.tolist(),
        examples=[dict(t=int(i),bits=y[i-128:i].tolist(),context=int(leaf[i]),active=bool(active[i]),actual=int(y[i]),
            target=prob[i],opportunity=bool(event[i]),events=y[:i][leaf[:i]==leaf[i]][-8:].tolist(),
            bursts=y[:i][event[:i]][-8:].tolist()) for i in demo])
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([dict(seed=i,shared=world(i,False),control=world(i,True)) for i in range(1380,1400)]))
