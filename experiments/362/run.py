from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.motor_v1 import Motor,rotate

def run(seed):
    g=np.random.default_rng(seed)
    n=6400
    def circle(k):
        theta=g.uniform(0,2*np.pi,k)
        return np.stack([np.cos(theta),np.sin(theta)],1)
    goal=np.repeat(circle(n//32),32,axis=0)
    random=.5*circle(n)
    probe=g.random(n)<.2
    probe[:256]=True
    noise=g.normal(0,.04,(n,2));sensor=g.normal(0,.02,(n+1,2))
    angle=np.interp(np.arange(n+1),[0,1280,3328,4352,n],[0,0,np.pi,np.pi,0])
    ref=np.stack([np.cos(angle),np.sin(angle)],1)
    logs=[];metrics=[]
    for mode in ['Act','Probe','Mix','Fixed','Known']:
        agent=Motor(mode)
        x=np.zeros(2);y=sensor[0]
        trace=[];rows=[]
        for t in range(n):
            estimate=agent.estimate(y,ref[t] if mode=='Known' else None)
            a=random[t] if t<256 else agent.command(estimate,goal[t],random[t] if probe[t] else None)
            assert a@a<=.2500001
            nextx=.94*x+a+noise[t]
            nexty=rotate(nextx,*ref[t+1])+sensor[t+1]
            if t>=256:
                cost=((nextx-goal[t])**2).sum()
                rows.append([cost,((x-estimate)**2).sum(),a@a,float(cost<=.04)])
                trace.append(np.r_[x,y,estimate,a,nextx,agent.c,agent.s])
            agent.learn(t,y,a,nexty,t<256 or (mode in ('Probe','Mix') and probe[t]))
            x,y=nextx,nexty
        metrics.append(rows);logs.append(trace)
    L=np.array(metrics);X=np.array(logs)
    assert np.allclose(X[:,1:,:2],X[:,:-1,8:10])
    assert np.allclose(X[4,:,4:6]-X[4,:,:2],np.einsum('ni,nij->nj',sensor[256:n],np.stack([ref[256:n],np.column_stack([-ref[256:n,1],ref[256:n,0]])],2)))
    scores=[];examples=[]
    for start,end in [(0,1024),(1024,3072),(3072,4096),(4096,6144),(1024,6144)]:
        s=L[:,start:end].mean(1)
        s[:,3]=L[:,start:end,3].reshape(5,-1,32)[:,:,24:].mean((1,2))
        scores.append(s)
        if start==1024 and end==6144:continue
        idx=L[0,start:end,0].reshape(-1,32).mean(1)
        for j in (0,idx.argmax()):
            k=start+j*32
            examples.append(dict(t=k+256,goal=goal[k+256],probe=probe[k+256:k+288],angle=angle[k+256:k+288],trace=X[:,k:k+32],loss=L[:,k:k+32]))
    a,b,c,f,k=scores[-1]
    gates=[a[0]<=k[0]+.06,a[0]<=.25*f[0],a[3]>=.8,a[0]<=1.1*min(b[0],c[0])+.005,a[1]<=.05]
    return dict(seed=seed,score=scores,examples=examples,gates=gates,passes=bool(all(gates)),helps=[bool(t[0]<=.9*a[0] and t[1]<=a[1]) for t in [b,c]])
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(36200,36220)],default=lambda x:x.tolist(),allow_nan=False))
