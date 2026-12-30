from pathlib import Path
import sys,numpy as np,json
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.remote_v1 import augment,products,remote,fit

def run(seed):
    g=np.random.default_rng(seed)
    n=8192+64+4096
    def rot(d):return np.linalg.qr(g.normal(size=(d,d)))[0]@np.diag(g.choice([-1,1],size=d))
    def sensor():
        u=g.uniform(-1,1,(n,2))
        x=np.column_stack([u,g.normal(size=(n,6))])@rot(8)+g.normal(0,.025,(n,8))
        return u,x
    u,x=sensor();v,z=sensor()
    sound=g.normal(size=(n,4))
    core=(sound@rot(4)[:,:2])*(1+.6*u)
    echo=(sound@rot(4)[:,:2])*(1-.6*u)
    practice=[slice(0,8192),slice(8192,8256)]
    tests=[slice(8256,10304),slice(10304,n)]
    y=g.normal(0,.03,n)
    for tr,te in zip(practice,tests):
        main,weak=rot(2),rot(2)
        for i in (tr,te):
            y[i]+=(core[i]*((1+.6*v[i])@main.T)).sum(1)+.1*(echo[i]*(v[i]@weak.T)).sum(1)
    a=products(augment(x),sound)
    b=augment(z)
    tr=practice[0]
    U,w=remote(a[tr],b[tr],y[tr])
    R=np.linalg.qr(g.normal(size=(36,2)))[0]
    M=np.linalg.qr(np.column_stack([fit(a[tr],y[tr]),g.normal(size=36)]))[0]
    codes=[a@U,core,a@R,a@M]
    joint=products(a,b)
    first=joint@w
    assert np.allclose(first,np.einsum('ij,jk,ik->i',a,w.reshape(36,9),b))
    errors=[];examples=[]
    for j,(tr,te) in enumerate(zip(practice,tests)):
        predictors=[products(c,b) for c in codes]+[joint,a]
        weights=[fit(m[tr],y[tr]) for m in predictors]
        preds=[m[te]@coef for m,coef in zip(predictors,weights)]
        preds.append(first[te]+joint[te]@fit(joint[tr],y[tr]-first[tr]) if j else first[te])
        if not j:
            original=weights[0].copy();old=preds[0].copy()
        p=np.stack(preds,1)
        loss=(p-y[te,None])**2
        errors.append(loss.mean(0))
        for k in [0,loss[:,0].argmax(),(loss[:,4]-loss[:,0]).argmax()]:
            t=te.start+k
            examples.append(dict(t=t,sound=sound[t],x=x[t],z=z[t],codes=[c[t] for c in codes],pred=p[k],truth=y[t],loss=loss[k],first=first[t]))
    retained=np.array_equal(old,products(a[tests[0]]@U,b[tests[0]])@original)
    r,s=errors
    gates=[r[0]<=1.5*r[4]+.02,s[0]<=1.5*s[1]+.02,*list(s[0]<=.5*s[2:]),retained]
    return dict(seed=seed,score=errors,examples=examples,gates=gates,passes=bool(all(gates)),retained=bool(retained))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(35600,35620)],default=lambda x:x.tolist(),allow_nan=False))
