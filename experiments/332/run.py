from pathlib import Path
import numpy as np,sys,json,runpy
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.router_v1 import Bank,Scale,Router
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
    banks=[Bank(Q) for _ in range(4)]
    scale=Scale(Q)
    rng=np.random.default_rng([i,332])
    routers=[Router(False),Router(True)]
    stats=[];examples=[];t=0;accuracy=[]
    for w,start,stop in vis:
        reset=Bank(Q)
        errors=[];records=[];matches=[]
        for u in range(start,stop,64):
            x,a,g=X[:,t:t+64],A[t:t+64],G[t:t+64]
            votes=[m.choose(x,t) for m in routers]
            labels=[p for p,_ in votes]+[np.full(64,rng.integers(2)),np.full(64,w),np.zeros(64,int)]
            matches.append(np.array(labels[:2])==(w!=order[0]))
            result=[m.predict(x,a,g,k) for m,k in zip(banks+[reset],labels)]
            result.insert(2,scale.predict(X,A,G,t,labels[0]))
            z,near,pred=[np.stack(col) for col in zip(*result)]
            ix=t+np.arange(64)
            pick=np.where((pred*U[ix]).sum(-1)>=0,1,-1)
            val=(E[ix]*U[ix]).sum(1)
            loss=abs(val)-val*pick
            actual=X[:,np.minimum(ix+1,len(A)-1)]
            mse=((near-actual)**2).mean((1,3))
            errors.append(np.stack([loss,mse]))
            if u==start or u==stop-64:
                for j in ([0,loss[0].argmax(),(loss[0]-loss[1]).argmax()] if u==start else [0]):
                    records.append(dict(t=t+j,labels=[label[j] for label in labels[:3]],scores=[sc[j] for _,sc in votes],x=X[:,t+j],actual=actual[:,j],goal=U[t+j],truth=E[t+j],msg=z[:,:,j],near=near[:,:,j],pred=pred[:,j],pick=pick[:,j],loss=loss[:,j]))
            t+=64
        v=np.concatenate(errors,2)
        accuracy.append(np.concatenate(matches,1).mean(1))
        stats.append([v[:,:,:64].mean(2),v[:,:,-2064:-16].mean(2)])
        examples.extend(records)
    W=np.array(stats)
    R,S=W[2:,0].transpose(1,0,2)
    L,M=W[:,1].transpose(1,0,2)
    gates=np.stack([(L<=.12).all(0),(M<=1.1*M[:,4,None]).all(0),(R<=R[:,4,None]+.1).all(0),(R<=R[:,5,None]-.15).all(0),(S<=1.15*S[:,4,None]).all(0)],1)
    if i==33200:
        old=runpy.run_path(str(here.parent/'331/run.py'))['run'](i)
        assert np.array_equal(W[:,:,:,[4,5]],np.array(old['windows'])[:,:,:,[4,3]])
        for seq in [True,False]:
            aa,bb=Router(seq),Router(seq)
            for j in range(0,12289,64):
                x=X[:,j:j+64]
                y=x.copy()
                if j==12288:y[:,2:]*=-1
                left=aa.choose(x,j)
                right=bb.choose(y,j)
                assert all(np.array_equal(u[:2],v[:2]) for u,v in zip(left,right))
    return dict(seed=i,order=order,windows=W,examples=examples,accuracy=accuracy,recruit=[m.recruit for m in routers],gates=gates,passes=gates.all(1),private=bool(max(*R[:,4],*L[:,4])<=.12),advantage=bool(R[:,1].mean()+.05<=R[:,0].mean()))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(33200,33220)],default=lambda x:x.tolist(),allow_nan=False))
