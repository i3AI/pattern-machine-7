import sys,json,runpy,numpy as np
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.phase_v1 import Phase,fit
from pm7.conditional_v1 import Reader,bind
world=runpy.run_path(str(here.parent/'348/run.py'))['world']

def encode(train,x):
    lo=Phase(train,4)
    hi=Phase(lo.read(train),2)
    return hi.read(lo.read(x))

def run(seed):
    x,y,_,_,_,age=world(seed)
    d=(-1)**(seed%2+(age[1:]==0).cumsum())
    d=np.r_[(-1)**(seed%2),d]
    n=len(x)
    t=np.arange(12288,n)
    h=encode(x[:4096],x[t-1])
    train=x[4096:12288]
    u=encode(train,x)
    pair=np.column_stack([x[:-1],x[1:]])
    v=encode(train.reshape(-1,16),np.vstack([pair,pair[:,np.r_[8:16,:8]]]))
    ix=t[:,None]+np.arange(-16,0)
    p=ix[:,::2]
    assert np.array_equal(pair[p[0]],x[ix[0]].reshape(8,16))
    assert np.array_equal(pair[p[0,::-1]][:,np.r_[8:16,:8]],x[ix[0,::-1]].reshape(8,16))
    a,b=np.triu_indices(8,1)
    def trace(r):
        m=r[:,:-1].transpose(0,2,1)@r[:,1:]/15
        return (m[:,a,b]-m[:,b,a])/2
    ctx=[v[p].mean(1),u[ix].mean(1),pair[p].mean(1),trace(x[ix]),d[t,None],v[p[:,::-1]+len(pair)].mean(1)]
    assert np.allclose(ctx[3][:5],-trace(x[ix[:5,::-1]]))
    z=[bind(h,c) for c in ctx]
    preds=[]
    for i in range(5):
        model=Reader()
        pred=[];rev=[]
        last=0
        for start in range(256,len(t),256):
            tr=slice(last,start-6)
            assert t[tr][-1]+6<t[start]
            model.update(z[i][tr],y[t[tr]])
            last=start-6
            if start>=8192:
                pred.append(model.predict(z[i][start:start+256]))
                if i==0:rev.append(model.predict(z[5][start:start+256]))
        preds.append(np.vstack(pred))
        if i==0:reverse=np.vstack(rev)
    P=np.stack(preds+[reverse],1)
    test=t[8192:]
    target=y[test]
    loss=((P-target[:,None])**2).sum(2)
    probes=[]
    for c in ctx[:5]:
        X=np.column_stack([c,np.ones(len(c))])
        probes.append(X[8192:]@fit(X[:8192],d[t[:8192]]))
    correct=np.sign(np.stack(probes,1))==d[test,None]
    groups=np.searchsorted([16,64],age[test],side='right')
    errors=[];counts=[];examples=[];acc=[];balance=[]
    for j in range(3):
        rows=np.flatnonzero(groups==j)
        counts.append(len(rows));balance.append(np.mean(d[test[rows]]==1))
        errors.append(loss[rows].mean(0));acc.append(correct[rows].mean(0))
        for i in [rows[0],rows[loss[rows,0].argmax()],rows[(loss[rows,5]-loss[rows,0]).argmax()]]:
            k=8192+i
            examples.append(dict(t=test[i],history=x[ix[k]],state=h[k],ctx=[c[k] for c in ctx],age=age[test[i]],pred=P[i],truth=target[i],loss=loss[i]))
    total=loss.mean(0)
    r,s,w,f,g,l=errors[-1]
    gates=[acc[-1][0]>=.9,r<=1.25*f+.02,r<=.5*s,r<=.5*w,l>=2*r,total[0]<=1.25*total[3]+.02]
    return dict(seed=seed,counts=counts,balance=balance,score=errors,total=total,accuracy=acc,examples=examples,gates=gates,passes=bool(all(gates)),probe=bool(gates[0]),reverse=bool(gates[4]))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(34900,34920)],default=lambda x:x.tolist(),allow_nan=False))
