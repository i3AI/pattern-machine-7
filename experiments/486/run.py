import sys,json,copy
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parents[1]),str(here.parent/'434')]
import motion
from pm7.integrated.r486.scaled import Learner
ages=[2048,8192,32768];sizes=[128,2048];seeds=list(range(48600,48616))
def world(seed):
    m=motion.world(seed)[1].reshape(-1,8)[:17408]
    b=np.frombuffer((here.parent/'434/code.txt').read_bytes(),np.uint8,17408,163840+17408*(seed-48600))
    c=np.unpackbits(b[:,None],axis=1)*2.-1
    def visits(a,b,k):
        return np.stack([a.reshape(-1,k,8),b.reshape(-1,k,8)],1).reshape(-1,8)
    s=np.vstack([visits(m[:16384],c[:16384],1024),visits(m[16384:],c[16384:],512)])
    mask=np.repeat(np.random.default_rng([seed,486]).random((8704,8)).argsort(1).argsort(1)>=2,4,axis=0)
    draw=np.random.default_rng([seed,486,1]).integers(0,np.arange(1,len(s)+1))
    return s,mask,draw
def cost(age,size):
    m=min(size,age-4)
    return m*(m+1)//2+max(0,age-4-m)*size
def probe(model,x,s,mask,draw):
    model=copy.deepcopy(model);age=model.age
    loss=[];examples=[]
    for i in range(2048):
        p,trace=model.step(x[:,32768+i],draw[:,age+i-4])
        err=(p-s[:,32768+i,None,None])**2
        loss.append(np.where(mask[:,32768+i,None,None],0,err).sum(-1)/2)
        if i%512 in [0,63,511]:
            tr=np.stack(trace,1).reshape(2,len(x),6,8).swapaxes(0,1)
            examples.append((i,p,tr))
    loss=np.stack(loss,1).reshape(len(s),4,512,2,4)
    return [dict(age=age,size=model.capacity,scans=cost(age,model.capacity),visits=v.mean(1),early=v[:,:64].mean(1),
        examples=[dict(i=i,truth=s[j,32768+i],mask=mask[j,32768+i],p=p[j],trace=tr[j]) for i,p,tr in examples]) for j,v in enumerate(loss)]
def run(size):
    s,mask,draw=map(np.stack,zip(*(world(seed) for seed in seeds)))
    x=np.where(mask,s,np.nan)
    model=Learner(len(s),size);out=[]
    for i in range(32768):
        model.step(x[:,i],draw[:,max(0,i-4)])
        if model.age in ages:
            out.append(probe(model,x,s,mask,draw))
            print(size,model.age,flush=True)
    return list(zip(*out))
def analyze(rows):
    v=np.array([[ [q['visits'] for q in batch] for batch in r['scores']] for r in rows])
    b=np.array([[ [q['early'] for q in batch] for batch in r['scores']] for r in rows])
    z=(v[:,:,:,0:2,1]+v[:,:,:,2:,1])/2
    early=b[:,:,:,2:,1]
    gain=lambda a,b:100*(1-a/b)
    mem=gain(z[...,0],z[...,2])
    cap=gain(z[:,1,:,:,0],z[:,0,:,:,0])
    diff=mem[:,1]-mem[:,0]
    idx=np.random.default_rng([486,2]).integers(0,len(rows),(50000,len(rows)))
    out={}
    def record(key,a):
        d=np.column_stack([a,a.mean(1)])
        ci=np.percentile(d[idx].mean(1),[2.5,97.5],axis=0)
        out[key]=np.stack([d.mean(0),*ci,(d>0).sum(0),d.min(0)],1)
    record('interaction',diff[:,-1]-diff[:,0])
    for t in range(3):
        record('capacity'+str(t),cap[:,t])
        record('gap'+str(t),diff[:,t])
        record('early'+str(t),gain(early[:,1,t,:,0],early[:,0,t,:,0]))
        for j in range(2):
            for k,name in enumerate(['Late','Pair','Flat'],1):
                record(name+str(j)+str(t),gain(z[:,j,t,:,0],z[:,j,t,:,k]))
    for j in range(2):
        for k in range(4):
            record('age'+str(j)+str(k),z[:,j,0,:,k]-z[:,j,-1,:,k])
    return out
if __name__=='__main__':
    encode=lambda x:x.tolist()
    if len(sys.argv)>1:
        size=int(sys.argv[1]);path=Path(sys.argv[2]);path.write_text(json.dumps(run(size),default=encode,allow_nan=False))
    else:
        import os
        files=os.getenv('PM7_PARTS')
        results=[json.loads((Path(files)/str(c)).read_text()) if files else run(c) for c in sizes]
        rows=[dict(seed=seed,scores=[r[j] for r in results]) for j,seed in enumerate(seeds)]
        stats=analyze(rows)
        for row in rows:
            a=np.array([[v['visits'] for v in q] for q in row['scores']])
            z=a[:,-1,:,1].reshape(2,2,2,4).mean(1)
            row.update(capacity=bool((1-z[1,:,0]/z[0,:,0]).mean()>0),feedback=bool((1-z[1,:,0]/z[1,:,1]).mean()>0))
        (here/'results.json').write_text(json.dumps(rows,default=encode,allow_nan=False))
        (here/'estimates.json').write_text(json.dumps(stats,default=encode,allow_nan=False,indent=1))
