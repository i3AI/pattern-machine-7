from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from stream import flight,sound,panel,N
from pm7.common_v1 import Outcome,products
from pm7.residual_v1 import directions,message
from pm7.correspondence_v1 import relative
from pm7.phase_v1 import fit

def run(seed):
    rng=np.random.default_rng([seed,375])
    def sequence(n):
        change=rng.random(n)<.025;change[0]=True
        return rng.random(n)[np.maximum.accumulate(np.where(change,np.arange(n),0))]
    w=np.concatenate([sequence(n) for n in (4096,8192,8192,4096)])
    f=slice(0,4096);d=slice(4096,12288);a=slice(12288,20480);b=slice(20480,N)
    worlds=[]
    for j,fn in enumerate([flight,sound,panel]):
        p,q,Y=fn(np.random.default_rng(seed+100000*j))
        assert len(np.unique(p,axis=0))==N
        y=Y[:,0]+w[:,None]*(Y[:,1]-Y[:,0])
        def learn(target):
            m=Outcome();m.update(p[f],q[f],target[f])
            return m.W.reshape(405,-1)[m.active],m.active
        W,live=learn(y)
        x=products(p,q)[:,live]
        r=y-x@W
        params=directions(x[d],r[d],rng)
        known=np.stack([x@learn(t)[0] for t in [Y[:,0],Y[:,1]]],1)
        def encode(i):
            z=np.column_stack([message(x[i],r[i],params),relative(known[i],y[i])])
            return np.column_stack([np.lib.stride_tricks.sliding_window_view(z,8,axis=0).mean(2),w[i][7:]])
        worlds.append((x,y,encode(a),encode(b),p,q,known,x@W))
    scores=[];examples=[];corr=[]
    for j in range(3):
        x,y,_,_,p,q,_,_=worlds[j]
        _,sy,h,z,P,Q,known,base=worlds[(j+1)%3]
        corr.append(np.corrcoef(z.T)[-1,:-1]**2)
        z=(z-h.mean(0))/h.std(0);h=(h-h.mean(0))/h.std(0)
        X=x[a][7:];Z=x[b][7:];train=y[a][7:];target=y[b][7:]
        pred=[]
        def cross(m,u):return np.column_stack([m,m*u[:,None]])
        for i in range(5):
            W=fit(cross(X,h[:,i]),train)
            pred.append(cross(Z,z[:,i])@W)
            if i==0:off=cross(Z,np.roll(z[:,i],1024))@W
        pred=np.stack([*pred,Z@fit(X,train),off],1)
        loss=((pred-target[:,None])**2).sum(2)
        scores.append(loss.mean(0))
        def obs(p,q,t):
            return dict(x=p[t].reshape(9,5)[:-1,-1],action=p[t,-5:-1],other=q[t,:-1])
        def example(i):
            t=int(i+20487)
            return dict(t=t,src=obs(P,Q,t),dst=obs(p,q,t),observed=sy[t],base=base[t],known=known[t],hidden=w[t],codes=[*z[i],None,z[i-1024,0]],pred=pred[i],truth=target[i],loss=loss[i])
        examples.append([example(i) for i in [0,100,500,2000,loss[:,0].argmax()]])
    v=np.array(scores)
    gates=np.column_stack([v[:,0]<=.85*v[:,5],v[:,0,None]<=.9*v[:,[2,1,6]],v[:,0]<=1.5*v[:,3]+.001])
    return dict(seed=seed,score=scores,corr=corr,examples=examples,gates=gates,passes=bool(gates.all()),lag=bool(gates[:,0].all()),known=bool((v[:,3]<=.85*v[:,5]).all()))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(37500,37520)],default=lambda x:x.tolist(),allow_nan=False))
