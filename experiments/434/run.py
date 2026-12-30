import sys,json,numpy as np
from pathlib import Path
from motion import world
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r434.network import Machine

def stream(seed):
    x,y,states,phase,mat,_=world(seed)
    offset=16384*(seed-43200)
    code=np.frombuffer((here/'code.txt').read_bytes()[offset:offset+32768],np.uint8)
    bits=np.unpackbits(code[:,None],axis=1).reshape(512,64,8).astype(float)*2-1
    r=np.random.default_rng([seed,434])
    signs=2*((r.permutation(16)[:,None]>>np.arange(4))&1)-1
    latent=r.normal(size=(16385,8)).view(complex)
    latent[1:]*=np.sqrt(1-.94**2)
    for i,v in enumerate(np.repeat(.94*np.exp(.75j*signs),1024,axis=0)):latent[i+1]+=latent[i]*v
    back=2*np.tanh(latent[1:].view(float).reshape(256,64,8)@mat/2)
    return x[0,0,1:],[y,bits[:256],back,bits[256:]],phase

def readout(x,y,xt):
    return xt@np.linalg.solve(x.T@x+.001*len(x)*np.eye(x.shape[1]),x.T@y)

def run(seed,original):
    initial,visits,phase=stream(seed);machine=Machine(initial)
    logs=[];rows=[];examples=[];sizes=[];counts=[]
    for j,visit in enumerate(visits):
        sizes.append(len(visit));q=[]
        for i,y in enumerate(visit):
            record=i in (0,128,len(visit)-1)
            p,h,nll,a,b,demo=machine.block(y,record)
            if record:examples.append(dict(visit=j,t=i,**demo))
            logs.append([j,i,*((p-y)**2).mean((1,2)),*((h-y.reshape(8,8,8).mean(1))**2).mean((1,2)),nll.mean()])
            if i>=len(visit)-128:q.append(np.column_stack([a,b]))
        rows.append(np.vstack(q))
        counts.append([len(u.reader.bank.models) for u in (machine.fast,machine.slow)])
    l=np.array(logs);parts=[l[l[:,0]==j,2:] for j in range(4)]
    old=np.array(original['log'])[:,2];delta=np.max(abs(parts[0][:,1]-old))
    ix=np.concatenate([np.flatnonzero(phase==j)[1:3] for j in range(15,26)])
    novel=parts[0][ix,:2].mean(0)
    s=np.array([r[-128:].mean(0) for r in parts]);early=np.array([r[:16].mean(0) for r in parts])
    after=s[2:]
    gates=[delta<=1e-10,novel[0]<=1.05*novel[1],all(after[:,1]<after[:,5]),all(after[:,0]<=1.20*s[:2,0]+.005),all(after[:,6]<=.98*after[:,8]),any(after[:,0]<=.99*np.minimum(after[:,1],after[:,2])) and all(after[:,0]<=1.01*after[:,1]),all(after[:,3]<=1.05*after[:,1])]
    tr=np.vstack(rows[:2]);test=np.vstack(rows[2:])
    qp=np.stack([readout(tr[:,:k],tr[:,17:],test[:,:k]) for k in (9,17)],1)
    qe=((qp-test[:,None,17:])**2).mean(2).reshape(2,-1,2).mean(1)
    extra=any(qe[:,1]<=.95*qe[:,0]) and all(qe[:,1]<=1.02*qe[:,0])
    return dict(seed=seed,sizes=sizes,counts=counts,delta=delta,novel=novel,score=s,early=early,gates=gates,passes=bool(all(gates)),feedback=bool(gates[5]),slow=bool(gates[4]),extra=bool(extra),question=qe,queries=[dict(x=test[i,:17],target=test[i,17:],pred=qp[i]) for i in (0,1024)],examples=examples,log=l)
if __name__=='__main__':
    prior=json.loads((here/'baseline.json').read_text())
    rows=[]
    for p in prior:
        r=run(p['seed'],p)
        print(r['seed'],r['delta'],r['gates'],flush=True)
        rows.append(r)
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
