from pathlib import Path
import json,numpy as np,sys,base64,zlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r660.actor import Actor
from concurrent.futures import ProcessPoolExecutor
def stream(k):
    d=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,196)
    p=24*9216+12*2900+4350*k
    bits=np.unpackbits(np.frombuffer((here.parent/'434/code.txt').read_bytes()[p:p+4350],np.uint8)).reshape(2,5800,3)-.5
    img=pix[k,np.random.default_rng([651,k]).permutation(3072)[2379:2557]].ravel()[:34800].reshape(2,5800,3)/255-.5
    a,b=(bits,img) if k%2==0 else (img,bits)
    r=np.random.default_rng([660,k])
    return np.stack([a[0],b[0],a[1],b[1]]),r.permutation([1,2,3]),r.integers(3,size=(4,1920)),r.choice([-.5,.5],(4,1920,4))
def simulate(k,check=False):
    tape,cmd,R,G=stream(k)
    actors=[Actor(i) for i in range(4)]
    H=[];trace=[];cases={};scores=np.zeros((4,2,2,3))
    for j,x in enumerate(tape):
        pos=np.zeros(5,int)
        for agent in actors:agent.seen.fill(0)
        for t in range(1920):
            if t==960:cmd=np.roll(cmd,1)
            edge=-1 if 960<=t<1600 else t//80%2
            act=np.full(5,R[j,t],int);query=G[j,t]
            if t%10==0:
                for agent in actors:agent.fit()
            X=x[pos[:,None]+np.arange(4),0]
            if edge<0:
                act[:4],p,y,b=map(list,zip(*(agent.choose(X[i],query) for i,agent in enumerate(actors))))
                allc=x[pos[:,None,None]+cmd[None,:,None]+np.arange(4),2]
                loss=((allc-query)**2).mean(-1);paid=loss[np.arange(5),act]
                h=paid-loss.min(1);H.append([h,paid])
                phase=int(t>=1056);key=j,phase
                if key not in cases or h[0]>cases[key][0]:
                    item=dict(t=t,x=X,pred=p,y=y,b=b,act=act,goal=query,target=allc,pos=pos.copy(),cmd=cmd,slot=[int(v.sensors[0].m.i) for v in actors])
                    cases[key]=(h[0],item if key not in cases else cases[key][1],item)
            trace.append(act.copy());pos+=cmd[act]
            for i,agent in enumerate(actors):
                visible=[0] if edge<0 else ([0,1,2] if edge==0 and i==3 else [edge,edge+1])
                obs={d:x[pos[i]:pos[i]+4,d] for d in visible}
                value=agent.learn(t,X[i] if 0 in obs else None,act[i],obs,edge)
                if i==0 and edge>=0:scores[j,int(t>=1600),edge]+=value
    H=np.stack(H).reshape(4,640,2,5)
    cost=np.stack([H[[j for j in range(4) if (k+j)%2==d and j>=start],a:z,h].mean((0,1)) for h in range(2) for a,z,start in [(96,640,0),(0,96,0),(96,640,2)] for d in range(2)])
    return dict(k=k,trace=trace,edges=scores,cost=cost,win=cost[:,0]<cost[:,4],samples=[a for j in range(4) for l in range(2) for a in cases[j,l][1:]]),H
def run(k):return simulate(k)
def stats(rows):
    idx=np.random.default_rng([660,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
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

