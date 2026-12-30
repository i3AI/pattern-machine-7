from pathlib import Path
import sys,numpy as np,json
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.remote_v1 import augment,products,remote,fit

from pm7.exchange_v1 import Exchange

def run(seed):
    g=np.random.default_rng(seed)
    n=8192+576+6144
    def rot(d):return np.linalg.qr(g.normal(size=(d,d)))[0]@np.diag(g.choice([-1,1],size=d))
    def sensor():
        u=g.uniform(-1,1,(n,2))
        x=np.column_stack([u,g.normal(size=(n,6))])@rot(8)+g.normal(0,.025,(n,8))
        return u,x
    u,x=sensor();v,z=sensor()
    sound=g.normal(size=(n,4))
    core=(sound@rot(4)[:,:2])*(1+.6*u)
    echo=(sound@rot(4)[:,:2])*(1-.6*u)
    blocks=np.arange(8192).reshape(32,256)
    train=[blocks[j::2].ravel() for j in range(2)]
    practice=[np.arange(8192,8448),np.arange(8448,8704),np.arange(8704,8768)]
    tests=np.arange(8768,n).reshape(3,2048)
    y=g.normal(0,.03,n)
    for j in range(3):
        main,weak=rot(2),rot(2)
        for i in [practice[j],tests[j]]+([train[j]] if j<2 else []):
            y[i]+=(core[i]*((1+.6*v[i])@main.T)).sum(1)+.1*(echo[i]*(v[i]@weak.T)).sum(1)
    a=products(augment(x),sound)
    b=augment(z)
    nets=[Exchange(seed,m) for m in ['Return','Shuffle','Fixed']]
    for i,block in enumerate(blocks):
        for net in nets:net.practice(a[block],b[block],y[block],i%2)
    assert all(net.local.n==8192 and all(r.n==4096 for r in net.rooms) for net in nets)
    M=np.linalg.qr(np.column_stack([fit(a[i],y[i]) for i in train]))[0]
    weights=[remote(a[i],b[i],y[i])[1].reshape(36,9) for i in train]
    center=np.linalg.svd(np.column_stack(weights),full_matrices=False)[0][:,:2]
    codes=[a@net.U for net in nets]+[a@M,a@center,core]
    scores=[];examples=[];old=[];deployed=[]
    for j,(tr,te) in enumerate(zip(practice,tests)):
        w=[fit(products(b[tr],c[tr]),y[tr]) for c in codes]
        pred=np.stack([products(b[te],c[te])@coef for c,coef in zip(codes,w)],1)
        loss=(pred-y[te,None])**2
        scores.append(loss.mean(0))
        if j<2:
            old.append((te,w[0],pred[:,0]))
            live=np.stack([net.predict(a[te],b[te],j) for net in nets],1)
            deployed.append(((live-y[te,None])**2).mean(0))
            initial=products(a[te],b[te])@weights[j].ravel()
        for k in [0,loss[:,0].argmax(),(loss[:,3]-loss[:,0]).argmax()]:
            t=te[k]
            examples.append(dict(t=t,sound=sound[t],x=x[t],z=z[t],codes=[c[t] for c in codes],pred=pred[k],truth=y[t],loss=loss[k],live=live[k] if j<2 else None,full=initial[k] if j<2 else None))
    retained=all(np.array_equal(products(b[te],codes[0][te])@w0,p) for te,w0,p in old)
    s=np.array(scores)
    t=s[2]
    gates=[*list(s[:,0]<=1.5*s[:,4]+.02),t[0]<=.5*t[1],t[0]<=.5*t[2],t[0]<=.75*t[3],retained]
    return dict(seed=seed,score=s,examples=examples,deployed=deployed,gates=gates,passes=bool(all(gates)),live=bool(np.all(np.array(deployed)[:,0]<=1.5*s[:2,0]+.02)))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(35700,35720)],default=lambda x:x.tolist(),allow_nan=False))
