from pathlib import Path
import numpy as np,sys,json,runpy
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.lifetime_v2 import Lifetime
base=runpy.run_path(str(here.parent/'330/run.py'))
def run(i):
    generators=[base['signs'],base['phase']]
    streams=[f(i+j*100000) for j,f in enumerate(generators)]
    order=[i%2,1-i%2]*2
    vis=[(w,0 if j<2 else 12288,12288 if j<2 else 16384) for j,w in enumerate(order)]
    def combine(k):
        return np.concatenate([streams[w][k].swapaxes(0,1)[a:b] if k==0 else streams[w][k][a:b] for w,a,b in vis])
    X=combine(0).swapaxes(0,1)
    A,G,E,U=[combine(k) for k in (1,2,4,6)]
    Q=np.linalg.qr(np.random.default_rng([i,330]).normal(size=(2,8,6)))[0]
    main=[Lifetime(Q,m,i) for m in ('live','replay','twice')]
    private=[Lifetime(Q),Lifetime(Q)]
    stats=[];examples=[];t=0
    if i==33100:
        s,y,_=base['process'](X[:,:12288],A[:12288],G[:12288],i)
    for w,start,stop in vis:
        reset=Lifetime(Q)
        errors=[];records=[]
        for u in range(start,stop,64):
            def step(m,x,a,g,j):
                b=max(0,j-80)
                return m.step(x[:,b:j+64],a[b:j],g[b:j])
            result=[step(m,X,A,G,t) for m in main+[reset]]
            result.append(step(private[w],*streams[w][:3],u))
            z,near,pred=[np.stack(col) for col in zip(*result)]
            if t<12288:
                assert np.array_equal(pred[0],pred[4]) and np.array_equal(pred[0],pred[3])
                if i==33100:
                    assert np.allclose(s[0,:,t:t+64],near[0]) and np.allclose(y[0,t:t+64].sum(1),pred[0])
            assert main[1].net.t==main[2].net.t
            ix=t+np.arange(64)
            pick=np.where((pred*U[ix]).sum(-1)>=0,1,-1)
            val=(E[ix]*U[ix]).sum(1)
            loss=abs(val)-val*pick
            actual=X[:,np.minimum(ix+1,len(A)-1)]
            mse=((near-actual)**2).mean((1,3))
            errors.append(np.stack([loss,mse]))
            if u==start or u==stop-64:
                for j in ([0,loss[0].argmax(),(loss[0]-loss[1]).argmax()] if u==start else [0]):
                    records.append(dict(t=t+j,x=X[:,t+j],actual=actual[:,j],goal=U[t+j],truth=E[t+j],msg=z[:,:,j],near=near[:,:,j],pred=pred[:,j],pick=pick[:,j],loss=loss[:,j]))
            t+=64
        v=np.concatenate(errors,2)
        stats.append([v[:,:,:64].mean(2),v[:,:,-2064:-16].mean(2)])
        examples.extend(records)
    W=np.array(stats)
    R,S=W[2:,0].transpose(1,0,2)
    L,M=W[:,1].transpose(1,0,2)
    gates=np.stack([(L<=.12).all(0),(M<=1.1*M[:,4,None]).all(0),(R<=R[:,4,None]+.1).all(0),(R<=R[:,3,None]-.15).all(0),(S<=1.15*S[:,4,None]).all(0)],1)
    return dict(seed=i,order=order,windows=W,examples=examples,gates=gates,passes=gates.all(1),private=bool(max(*R[:,4],*L[:,4])<=.12),credit=bool(gates[1].all() and R[:,1].mean()+.05<=R[:,2].mean()))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(33100,33120)],default=lambda x:x.tolist(),allow_nan=False))
