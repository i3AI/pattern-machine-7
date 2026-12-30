from pathlib import Path
import json,numpy as np,sys,base64,zlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r659.driver import Driver
from concurrent.futures import ProcessPoolExecutor
def stream(k):
    d=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,196)
    p=24*9216+2900*k
    bits=np.unpackbits(np.frombuffer((here.parent/'434/code.txt').read_bytes()[p:p+2900],np.uint8)).reshape(2,5800,2)-.5
    img=pix[k,np.random.default_rng([651,k]).permutation(3072)[2260:2379]].ravel()[:23200].reshape(2,5800,2)/255-.5
    a,b=(bits,img) if k%2==0 else (img,bits)
    r=np.random.default_rng([659,k])
    return np.stack([a[0],b[0],a[1],b[1]]),r.permutation([1,2,3]),r.integers(3,size=(4,1920)),r.choice([-.5,.5],(4,1920,4))
def simulate(k,replace=False):
    D=Driver();tape,cmd,R,G=stream(k)
    H=[];samples={};trace=[];gaps=[];index=np.arange(6)
    for j,x in enumerate(tape):
        pos=np.zeros(6,int);gap=[]
        for t in range(1920):
            if t==960:cmd=np.roll(cmd,1)
            hidden=960<=t<1600
            if t%10==0:D.solve()
            obs=x[pos[:,None]+np.arange(4),0];goal=G[j,t]
            act,p,raw=D.issue(obs,goal,R[j,t],t<640)
            allb=x[pos[:,None,None]+cmd[None,:,None]+np.arange(4),1]
            loss=((allb-goal)**2).mean(2);paid=loss[index,act]
            H.append([paid-loss.min(1),paid])
            phase=int(np.searchsorted([640,960,1056,1600,1696],t,side='right'))
            key=j,phase;diff=paid[0]-loss[0].min()
            if key not in samples or diff>samples[key][0]:
                item=dict(t=t,x=obs,y=allb,p=p,act=act,goal=goal,raw=raw,slots=[int(v.m.i) for v in D.view],pos=pos.copy(),cmd=cmd)
                samples[key]=(diff,item if key not in samples else samples[key][1],item)
            pos+=cmd[act];trace.append(act);y=x[pos[:,None]+np.arange(4),0];b=allb[index,act].copy()
            if hidden:b[:5]=7 if replace else 0
            w=D.learn(obs,act,y,b,hidden,t)
            if w is not None and t>=1613:gap.append(w)
        gaps.append(np.mean(gap,0))
    H=np.array(H).reshape(4,1920,2,6)
    cost=np.stack([H[[j for j in range(4) if (j+k)%2==d and (l!=6 or j>=2)],a:b,h].mean((0,1)) for h in range(2) for l,(a,b) in enumerate([(0,640),(640,960),(960,1056),(1056,1600),(1600,1696),(1696,1920),(1056,1600)]) for d in range(2)])
    return dict(k=k,cost=cost,win=cost[:,0]<cost[:,2],gaps=gaps,trace=trace,samples=[a for j in range(4) for l in range(6) for a in samples[j,l][1:]]),H
def run(k):return simulate(k)
def stats(rows):
    idx=np.random.default_rng([659,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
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

