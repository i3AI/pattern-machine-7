from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.response_v1 import Response,basis,forecast,bind,fit

def run(seed):
    g=np.random.default_rng(seed)
    n=16384
    u=g.uniform(-1,1,(n,3));k=1+.6*u
    bg=g.normal(size=(n,5));v=g.normal(size=5)
    bg[-4096:]+=3*v/np.linalg.norm(v)
    x=np.column_stack([u,bg])@np.linalg.qr(g.normal(size=(8,8)))[0]+g.normal(0,.04,(n,8))
    f=g.uniform(-1,1,(n,2));f[-4096:]=g.uniform(.6,1,(4096,2))
    y=np.stack([(k[:,j:j+2]*f).sum(1) for j in range(2)],1)+g.normal(0,.05,(n,2))
    R=[Response(),Response()];K=[Response(3),Response(3)]
    early=[]
    def systems(j):
        active=R[:j+1]
        return [(R,basis(active),x),(R,fixed if j else basis(active),x),(R,basis(active[-1:]),x),(R,basis(active,True),x),(R,np.eye(8),x),(K,np.eye(3),k)]
    for j in range(2):
        for block in range(16):
            start=4096*j+256*block
            sl=slice(start,start+256)
            if j and block in (1,15):
                early.append([np.mean((forecast(r[j],a,z[sl],f[sl])-y[sl,j])**2) for r,a,z in systems(j)])
            # A barrier between blocks waits through the last delayed observation.
            R[j].add(x[sl],f[sl],y[sl,j]);K[j].add(k[sl],f[sl],y[sl,j])
            current=systems(j)
            weights=[[r[i].solve(a) for i in range(j+1)] for r,a,z in current]
        if j==0:
            fixed=current[0][1]
            before=np.stack([bind(z[8192:]@a,f[8192:])@w[0] for (_,a,z),w in zip(current,weights)],1)
    for (_,a,z),w in zip(current,weights):
        for j in range(2):
            sl=slice(4096*j,4096*(j+1))
            assert np.allclose(w[j],fit(bind(z[sl]@a,f[sl]),y[sl,j]),atol=1e-9)
    after=np.stack([bind(z[8192:]@a,f[8192:])@np.stack(w,1) for (_,a,z),w in zip(current,weights)],1)
    assert np.allclose(before[:,1],after[:,1,0])
    a=current[0][1];change=np.linalg.norm(a@a.T-fixed@fixed.T)**2/2
    pred=np.concatenate([before[:,:,None],after],2)
    truth=y[8192:][:,[0,0,1]]
    loss=(pred-truth[:,None])**2
    score=loss.reshape(2,4096,6,3).mean(1)
    gates=[]
    for r,h,c,m,b,_ in score:
        gates.append([r[1]<=1.25*b[1]+.002,r[2]<=1.25*b[2]+.002,r[1]<=1.25*r[0]+.002,r[2]<=.5*h[2],r[2]<=.5*m[2],r[1]<=.5*c[1]])
    examples=[]
    for s in [0,4096]:
        for t in [s,s+loss[s:s+4096,0,1].argmax(),s+loss[s:s+4096,0,2].argmax()]:
            i=t+8192
            examples.append(dict(t=i,x=x[i],force=f[i],codes=[z[i]@a for _,a,z in current],first=x[i]@fixed,pred=pred[t],truth=truth[t],loss=loss[t]))
    return dict(seed=seed,score=score,early=early,gates=gates,change=change,passes=bool(np.all(gates) and change>=.25),retains=bool(np.all(np.array(gates)[:,2])),examples=examples)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(35200,35220)],default=lambda x:x.tolist(),allow_nan=False))
