from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('prev438',here.parent/'438/run.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
from pm7.integrated.r439.schedules import schedule,mix,states,rows
from pm7.integrated.r434.network import Rule,inputs
N=4096
plans=[(d,p) for d in (32,64,128) for p in range(0,d,d//4)]
def orth(r):
    q,a=np.linalg.qr(r.normal(size=(8,8)))
    return q*np.sign(np.diag(a))
def stream(seed,last):
    change=orth(np.random.default_rng([seed,438]))
    r=np.random.default_rng([seed,439])
    for d in (128,32,80,0,64):
        y=r.normal(size=(N,8))
        ends=[]
        if d:
            ends=list(range(int(r.integers(1,d)),N,d))
            q=orth(r);y*=np.sqrt(.19)
            for k in range(N):
                if (k-ends[0])%d==0:q=q@change
                y[k]+=.9*(last@q);last=y[k]
        last=y[-1]
        yield y,ends

def inherit(r):
    e=r['examples'][0];last=np.array(e['x'][1:]);u=np.array(e['states'][0])
    m=Rule(9,8);delta=0
    for i,(y,_) in enumerate(old.blocks(r['seed'],last)):
        x=inputs(last,y)
        error=((x[:,1:]@(u@m.w)-y)**2).mean()
        delta=max(delta,abs(error-r['log'][i][4]))
        s,_=states(x,y)
        m.add(u.T@u,u.T@s,8);u=rows(s);last=y[-1]
    assert delta<1e-10
    return last,m.w,delta
def run(r):
    last,w,delta=inherit(r)
    visits=list(stream(r['seed'],last))
    y=np.vstack([v for v,t in visits]);x=inputs(last,y)
    ref=np.vstack([schedule(x[i*N:(i+1)*N],v,w,t) for i,(v,t) in enumerate(visits)])
    p=np.stack([schedule(x,y,w,list(range(k,len(y),d))) for d,k in plans]+[np.zeros_like(y)])
    chosen,g=mix(p,y)
    pred=np.stack([*p,p.mean(0),ref,chosen])
    loss=((pred-y)**2).reshape(16,5,-1,8,8).mean((3,4)).transpose(1,2,0)
    weight=g.mean(2).T.reshape(5,-1,13)
    scores=loss.mean(1)
    a=scores[[0,1,4]].mean(0)
    checks=[a[-1]<=.8*a[13],a[-1]<=.8*a[:12].min(),max(scores[[0,1,4],-1])<.65,a[-1]<=1.5*a[14]+.05]
    examples=[dict(t=t,x=x[t],y=y[t],pred=pred[:,t],weights=g[:,t//8]) for i in range(5) for t in (N*i,N*i+512,N*(i+1)-8)]
    return dict(seed=r['seed'],delta=delta,initial=last,w=w,offsets=[e[0] if e else 0 for _,e in visits],
                loss=loss,weight=weight,scores=scores,examples=examples,checks=checks,passes=all(checks),
                white=scores[3,-1]<=1.05*scores[3,12],unseen=scores[2,-1]<.65)
if __name__=='__main__':
    data=json.loads((here.parent/'438/results.json').read_text())
    out=[run(r) for r in data]
    (here/'results.json').write_text(json.dumps(out,default=lambda x:x.tolist(),allow_nan=False))
