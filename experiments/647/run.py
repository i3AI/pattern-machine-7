from pathlib import Path
import numpy as np,json,sys,importlib
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r646.laws import Recognize
def source(k):
    r=np.random.default_rng([647,k]);g=4
    groups=np.array([r.permutation(256)%4 for _ in range(2)])
    refs=np.array([r.choice(256,32,replace=False) for _ in range(2)])
    def matrix():return np.linalg.qr(r.normal(size=(4,4,4)))[0]*r.choice([-1,1],(4,1,4))
    F=matrix();new=matrix();R=np.stack([np.tile(np.eye(4),(4,1,1)),matrix()])
    law=np.zeros((4104,4),int);phase=np.zeros_like(law)
    for j in range(3):
        t=r.integers(1664,1856);v=1
        while t<4104:
            law[t:,j]=v%2;phase[t:t+32,j]=1 if v==1 else 2 if v%2 else 3
            t+=r.integers(160,288);v+=1
    W=r.normal(size=(4104,4,4));W/=np.linalg.norm(W,axis=2,keepdims=True)
    reset=r.random((4104,4))<.04
    for t in range(1,4104):
        W[t,~reset[t]]=(W[t-1,:,None]@np.where(law[t,:,None,None],new,F))[:,0][~reset[t]]
    X=np.stack([r.normal(size=(4104,256,4)),r.choice([-1.,1.],(4104,256,4))])
    S=(W[None,:,:,None,:]@R[:,None])[:,:,:,0,:]
    Y=np.stack([(X[j]*S[j][:,groups[j]]).sum(2) for j in range(2)])+.1*r.normal(size=(2,4104,256))
    I=np.array([[r.choice(256,8,replace=False) for t in range(4096)] for j in range(2)])
    return groups,refs,R,X,Y,I,law,phase,np.stack([F,new])
from pm7.integrated.r647.choice import evaluate
def probe(rng,a,g,R,law,mat,t):
    d=1-a;start=rng.normal(size=(2,4,4));start/=np.linalg.norm(start,axis=2,keepdims=True)
    x=rng.normal(size=(256,4));w=(start[:,:,None,:]@R[a])[:,:,0]
    y=(x*w[:,g[a]]).sum(2)+.1*rng.normal(size=(2,256))
    q=rng.normal(size=(256,4)) if d==0 else rng.choice([-1.,1.],(256,4))
    weights=rng.normal(size=256)/16;goal=rng.normal()
    state=start.copy();out=[]
    for h in range(1,9):
        state=(state[:,:,None,:]@mat[law[t+h],np.arange(4)])[:,:,0]
        reset=rng.random(4)<.04;z=rng.normal(size=(4,4));z/=np.linalg.norm(z,axis=1,keepdims=True)
        state[:,reset]=z[reset]
        if h in (1,8):
            val=(state[:,:,None,:]@R[d])[:,:,0]
            out.append(((q*val[:,g[d]]).sum(2)+.1*rng.normal(size=256))@weights)
    return x,y,q,weights,goal,np.stack(out)
def groups(trace):
    return [np.ones(len(trace),bool),trace[:,0],trace[:,1]]
def run(k):
    g,refs,R,X,Y,I,law,phase,mat=source(k);u=Recognize(refs)
    live=np.random.default_rng([647,k,1]).integers(2,size=4096);live[1536:]=k%2
    rng=np.random.default_rng([647,k,2]);hist=[];cases={};trace=[];peak=0
    for t,a in enumerate(live):
        x=X[a,t];J=I[a,t];label=law[t,g[a,refs[a]]]
        st=u.issue(a,x,J,Y[a,t,J],label)
        _,idx,ok=u.ties[a].routing()
        now=(st[0,0].reshape(32,4)[idx]*x).sum(1)*ok
        peak=max(peak,np.delete((now-Y[a,t])**2,J).mean())
        if t>=1536 and t%4==0:
            xx,y,q,w,goal,target=probe(rng,a,g,R,law,mat,t)
            pred,estimates,F,proj=evaluate(u,a,label,st,xx,y,q,w,goal)
            decision=np.square(pred-goal).argmin(2)
            loss=(target-goal)**2
            regret=np.take_along_axis(loss,decision,1)-loss.min(1,keepdims=True)
            hist.append(np.stack([regret,regret>0,np.square(pred-target[:,None]).mean(2)]))
            flags=[(phase[t]==j).any() for j in [1,2]];trace.append(flags)
            for j,flag in enumerate([True,*flags]):
                if not flag:continue
                diff=regret[1,0]-regret[1,3]
                if j not in cases or diff>cases[j][0]:
                    item=dict(t=t,x=xx,y=y,q=q,weights=w,goal=goal,pred=pred,target=target,decision=decision,regret=regret,slots=u.mem[a].selected.copy(),projection=proj,states=estimates)
                    cases[j]=(diff,item if j not in cases else cases[j][1],item)
        u.update(a,x,Y[a,t],label)
    hist=np.stack(hist);trace=np.array(trace);bins=groups(trace)
    avg=np.stack([hist[ix,l,h].mean(0) for l in range(3) for h in range(2) for ix in bins])
    return dict(k=k,cost=avg,count=[int(ix.sum()) for ix in bins],peak=peak,win=avg[:,0]<avg[:,3],samples=[v for j in range(3) for v in cases[j][1:]]),hist
def stats(rows):
    idx=np.random.default_rng([647,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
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

