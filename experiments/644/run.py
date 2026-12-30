from pathlib import Path
import numpy as np,json,sys,importlib
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r644.ground import Machine
def source(k):
    r=np.random.default_rng([643,k]);g=4
    groups=np.array([r.permutation(256)%4 for _ in range(2)])
    refs=np.array([r.choice(256,32,replace=False) for _ in range(2)])
    def matrix():return np.linalg.qr(r.normal(size=(4,4,4)))[0]*r.choice([-1,1],(4,1,4))
    F=matrix();R=np.stack([np.tile(np.eye(4),(4,1,1)),matrix()])
    W=r.normal(size=(3080,4,4));W/=np.linalg.norm(W,axis=2,keepdims=True)
    reset=r.random((3080,4))<.04
    for t in range(1,3080):
        W[t,~reset[t]]=(W[t-1,:,None]@F)[:,0][~reset[t]]
    X=np.stack([r.normal(size=(3080,256,4)),r.choice([-1.,1.],(3080,256,4))])
    S=(W[None,:,:,None,:]@R[:,None])[:,:,:,0,:]
    Y=np.stack([(X[j]*S[j][:,groups[j]]).sum(2) for j in range(2)])+.1*r.normal(size=(2,3080,256))
    I=np.array([[r.choice(256,8,replace=False) for t in range(3072)] for j in range(2)])
    return groups,refs,R,X,Y,I
def run(k):
    g,refs,R,X,Y,I=source(k);u=Machine(refs)
    live=np.random.default_rng([643,k,1]).integers(2,size=3072)
    live[1536:2048]=1;live[2048:2560]=0
    hist=[];cases={}
    for t,a in enumerate(live):
        x=X[a,t];J=I[a,t];v=u.correct(a,x,J,Y[a,t,J]);loss=[]
        for j,d in enumerate([a,1-a]):
            q=X[d,[t,t+1,t+8]];target=Y[d,[t,t+1,t+8]]
            pred,z=u.forecast(a,d,v,q)
            e=(pred-target[:,None])**2;cost=e.mean(2)
            if not j:cost[0]=np.delete(e[0],J,axis=1).mean(1)
            loss.append(cost)
            block=t//512
            if (block in (0,2,5) and j==0) or (block in (3,4) and j==1):
                diff=cost[0,0] if block==0 else cost[1,0]-cost[1,3]
                if block not in cases or diff>cases[block][0]:
                    item=dict(t=t,q=q,target=target,pred=pred,x=x[J],y=Y[a,t,J],I=J,live=int(a),v=v,prior=u.hist[-1][1] if t else np.zeros(128))
                    cases[block]=(diff,item if block not in cases else cases[block][1],item)
        hist.append(loss)
        u.learn(a,x,Y[a,t])
    hist=np.stack(hist)
    avg=np.concatenate([hist[t:t+512,int(t in (1536,2048))].mean(0) for t in (0,1024,1536,2048,2560)])
    return dict(k=k,cost=avg,peak=hist[:,0,0,0].max(),arg=int(hist[:,0,0,0].argmax()),win=avg[:,0]<avg[:,3],samples=[v for j in [0,2,3,4,5] for v in cases[j][1:]]),hist
def stats(rows):
    idx=np.random.default_rng([644,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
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

