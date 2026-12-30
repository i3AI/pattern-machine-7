from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
identity=runpy.run_path(str(here.parent/'190/run.py'))['identity']
lags=[1,2,4,8,16,32]
p=np.array([[.005,.005,.01,.31],[.005,.10,.26,.31]])
x=np.arange(32);bits=(x[:,None]>>np.arange(4,0,-1))%2
def stream(seed):
    r=np.random.default_rng(seed);n=131072;N=n+65536;u=r.integers(2,size=N)
    z=np.vstack([r.integers(2,size=4),r.random((N,4))<p[u]]).cumsum(0)%2
    z=z@np.array([16,8,4,2])+r.integers(2,size=N+1)
    def count(h,i,j):
        idx=(z[i:j-h+1]*2+u[i:j-h+1])*32+z[i+h:j+1]
        return np.bincount(idx,minlength=2048).reshape(32,2,32)
    return {h:(count(h,0,n),count(h,n,N)) for h in lags+[3,12]},dict(start=z[:33],buttons=u[:32])
def pool(T,m):
    H=np.eye(m.max()+1)[m]
    return np.stack([H.T@v@H for v in T.transpose(1,0,2)],1)
def norm(T):return T/np.maximum(1,T.sum(-1,keepdims=True))
def candidates(data,m,passive=False):
    rows=[]
    for h in lags:
        T,V=data[h];g=identity(norm(pool(T,m)))[m];k=g.max()+1
        A=pool(T,g);W=pool(V,g);F=norm(A+.5)
        base=norm(A.sum(0 if passive else 1,keepdims=True)+.5)
        gain=(W*np.log(F/base)).sum()/W.sum()/np.log(max(k,2))
        rows.append(dict(h=h,n=k,score=gain,valid=bool(1<k<m.max()+1 and gain>0),mapping=g))
    return rows
def chain(data,passive=False):
    cur=x;trace=[];maps=[]
    for _ in range(4):
        rows=candidates(data,cur,passive);best=max((t for t in rows if t['valid']),key=lambda t:t['score'],default=None)
        trace.append(dict(rows=rows,chosen=0 if best is None else best['h']))
        if not best:break
        cur=best['mapping'];maps.append(cur)
    return maps,trace
def evaluate(data,m,h,i):
    H=np.eye(m.max()+1)[m];T=data[h][0];pay=bits[:,i]
    F=norm(np.stack([H.T@v for v in T.transpose(1,0,2)],1));q=F@pay
    opt=.5+(pay[:,None]-.5)*(1-2*p[:,i])*(1-2*p[:,i].mean())**(h-1)
    pi=q[m].argmax(1);reg=opt.max(1)-opt[x,pi]
    return dict(n=len(H.T),mapping=m,q=q,optimal=opt,accuracy=(reg==0).mean(),regret=reg.mean(),forecast=F)
def run(seed):
    data,demo=stream(seed);active,trace=chain(data);passive,pt=chain(data,True)
    direct=[]
    for t in sorted(trace[0]['rows'],key=lambda t:-t['score']):
        if t['valid'] and not any(np.array_equal(t['mapping'],g) for g in direct):direct.append(t['mapping'])
    out=dict(seed=seed,demo=demo,trace=trace,passive=pt,models={})
    for k,seq in dict(active=active,direct=direct,passive=passive,raw=[x],given=[2*bits[:,1]+bits[:,2]]).items():
        f=seq[0] if seq else x;s=seq[1] if len(seq)>1 else f
        out['models'][k]=dict(depth=len(seq),fast=evaluate(data,f,3,2),slow=evaluate(data,s,12,1))
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(10300,10320)],default=lambda x:x.tolist(),allow_nan=False))
