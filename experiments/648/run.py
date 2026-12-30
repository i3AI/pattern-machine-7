from pathlib import Path
import numpy as np,json,sys,importlib
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r646.laws import Recognize
def source(k):
    r=np.random.default_rng([648,k]);g=4
    groups=np.array([r.permutation(256)%4 for _ in range(2)])
    refs=np.array([r.choice(256,32,replace=False) for _ in range(2)])
    def matrix():return np.linalg.qr(r.normal(size=(4,4,4)))[0]*r.choice([-1,1],(4,1,4))
    F=matrix();new=matrix();R=np.stack([np.tile(np.eye(4),(4,1,1)),matrix()])
    law=np.zeros((5672,4),int);phase=np.zeros_like(law)
    for j in (0,2,3):
        law[1664:,j]=np.cumsum(r.random(5672-1664)<.008)%2
    law[48:,1]=law[:-48,0]
    W=r.normal(size=(5672,4,4));W/=np.linalg.norm(W,axis=2,keepdims=True)
    reset=r.random((5672,4))<.04
    for t in range(1,5672):
        W[t,~reset[t]]=(W[t-1,:,None]@np.where(law[t,:,None,None],new,F))[:,0][~reset[t]]
    X=np.stack([r.normal(size=(5672,256,4)),r.choice([-1.,1.],(5672,256,4))])
    S=(W[None,:,:,None,:]@R[:,None])[:,:,:,0,:]
    Y=np.stack([(X[j]*S[j][:,groups[j]]).sum(2) for j in range(2)])+.1*r.normal(size=(2,5672,256))
    I=np.array([[r.choice(256,8,replace=False) for t in range(5664)] for j in range(2)])
    return groups,refs,R,X,Y,I,law,phase,np.stack([F,new])
from pm7.integrated.r648.higher import Higher,read
def probe(rng,t,a,g,R,law,M):
    d=1-a
    start=rng.normal(size=(4,4));start/=np.linalg.norm(start,axis=1,keepdims=True)
    x=rng.normal(size=(256,4));q=rng.normal(size=(256,4)) if d==0 else rng.choice([-1.,1.],(256,4))
    y=(x*(start[:,None]@R[a])[:,0][g[a]]).sum(1)+.1*rng.normal(size=256)
    w=(start[:,None]@M[law[t+33],np.arange(4)])[:,0]
    reset=rng.random(4)<.04;z=rng.normal(size=(4,4));z/=np.linalg.norm(z,axis=1,keepdims=True)
    w[reset]=z[reset]
    target=(q*(w[:,None]@R[d])[:,0][g[d]]).sum(1)+.1*rng.normal(size=256)
    return x,y,q,target
def groups(scores,law):
    t=np.arange(3584,5632,4);v=scores[(t-1536)//4]
    changed=law[t,1]!=law[t+33,1]
    ans=np.array([v[:,1].mean(0),v[:,2:].mean((0,1)),v[:,0].mean(0),v[changed,1].mean(0),v[~changed,1].mean(0)])
    return np.vstack([ans,ans[0]-ans[1]]),int(changed.sum())
def run(k):
    g,refs,R,X,Y,I,law,_,M=source(k);u=Recognize(refs)
    live=np.random.default_rng([648,k,1]).integers(2,size=5632);live[1536:]=k%2
    rng=np.random.default_rng([648,k,2]);hist=[];cases={};trace=[];errors=[]
    upper=[Higher(k),Higher(k)]
    for t,a in enumerate(live):
        d=1-a;J=I[a,t];j=g[a,refs[a]];labels=law[t,j];x=X[a,t]
        st=u.issue(a,x,J,Y[a,t,J],labels)
        _,idx,ok=u.ties[a].routing()
        pred=(st[1,0].reshape(32,4)[idx]*X[a,t+1]).sum(1)*ok
        errors.append(np.square(pred-Y[a,t+1]).mean())
        h=upper[a]
        if t==0 or a!=live[t-1]:h.hist=[]
        if len(u.hist)>=2 and u.hist[-1][0]==u.hist[-2][0]==a:
            F=u.mem[a].predictors(u.F[a],labels)[0,0]
            record=h.encode(F,*[v.reshape(32,4) for _,v in u.hist[-2:]])
            if t>=1536 and t%4==0:
                xx,y,q,target=probe(rng,t,a,g,R,law,M)
                truth=[R[a,j].transpose(0,2,1)@M[law[t+l,j],j]@R[a,j] for l in (0,33)]
                rules=np.concatenate([h.forecast(record),truth])
                out,s=read(u,a,xx,y,q,rules)
                loss=np.square(out-target)@np.eye(4)[g[d]]/64
                hist.append(loss.T)
                if t>=3584:
                    case=int(law[t,1]!=law[t+33,1]);diff=loss[0,1]-loss[1,1]
                    if case not in cases or diff>cases[case][0]:
                        item=dict(t=t,x=xx,y=y,q=q,target=target,pred=out,s=s,rules=rules)
                        cases[case]=(diff,item if case not in cases else cases[case][1],item)
            h.add(record)
        elif t>=1536 and t%4==0:
            # First query may follow a gap, using the current predictor and no prior pair.
            xx,y,q,target=probe(rng,t,a,g,R,law,M)
            F=u.mem[a].predictors(u.F[a],labels)[0,0]
            record=h.encode(F,np.zeros((32,4)),np.zeros((32,4)))
            truth=[R[a,j].transpose(0,2,1)@M[law[t+l,j],j]@R[a,j] for l in (0,33)]
            out,s=read(u,a,xx,y,q,np.concatenate([h.forecast(record),truth]))
            hist.append((np.square(out-target)@np.eye(4)[g[d]]/64).T)
        trace.append(u.mem[a].selected.copy())
        u.update(a,x,Y[a,t],labels)
    hist=np.stack(hist);avg,n=groups(hist,law)
    return dict(k=k,cost=avg,count=n,law=law,slots=trace,refgroup=g[k%2,refs[k%2]],group=g[1-k%2],liveError=np.mean(errors[3584:]),win=avg[:,0]<avg[:,1],samples=[v for j in [0,1] for v in cases[j][1:]]),hist
def stats(rows):
    idx=np.random.default_rng([648,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

