import numpy as np,sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
import base64,zlib
def stream(k):
    data=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(data['pixels'])),np.uint8).reshape(12,3072,14,14)
    img=pix[k,np.random.default_rng([682,k]).permutation(3072),:,3:11].reshape(-1,8)/255-.5
    code=(here.parent/'434/code.txt').read_bytes()[38080*k:38080*(k+1)]
    bits=np.unpackbits(np.frombuffer(code,np.uint8)).reshape(-1,8)-.5
    return np.vstack([np.stack([bits[:34816].reshape(34,1024,8),img[:34816].reshape(34,1024,8)],1).reshape(-1,8),bits[34816:34820]]).reshape(-1,32)
from pm7.integrated.r743.unit import Learner,views
names=['Explore','Greedy','Random','Tutor','Local']
phases=[range(40,44),range(44,48),range(60,68)]
def draws(k):
    r=np.random.default_rng([743,k])
    return r.integers(2,size=(68,256)),r.random((68,256)),r.integers(2,size=(68,256))
def run(k):
    rand,coin,probe=draws(k);nets=[Learner(v) for v in names]
    cases=[[None,None],[None,None]];worst=[-1,-1];actions=[];counts=[];loss=[];saved=[]
    for t,x in enumerate(stream(k)[:-1].reshape(68,256,32)):
        mean,v=views(x);target=v[5:];q=int(44<=t<60)
        ps=[];acts=[]
        for net in nets:
            a=net.plan(t,q,rand[t],coin[t]);acts.append(a)
            seen=v[np.arange(256),a]
            ps.append([net.predict(mean,v[np.arange(256),probe[t]],probe[t]),net.predict(mean,seen,a)])
            net.learn(mean,v if net.name=='Tutor' else seen,a)
        counts.append([l.m[:,:,0,0].copy() for l in nets]);actions.append(acts)
        p=np.array(ps).transpose(1,2,3,0,4)
        err=((p-target[None,:,:,None])**2).mean(-1)
        loss.append(err.mean(1));saved.append(p.astype('float32'))
        if t in phases[1]:
            d=t%2
            def ex(j):
                return dict(t=t,j=int(j),past=mean[j:j+4],mean=mean[j+4],both=v[j+4],act=np.array(acts)[:,j+4],probe=probe[t,j+4],p=p[:,j],y=target[j])
            if t<46:cases[d][0]=ex(0)
            j=err[0,:,1,0].argmax()
            if err[0,j,1,0]>worst[d]:cases[d][1]=ex(j);worst[d]=err[0,j,1,0]
    scores=np.array(loss)
    cost=np.stack([scores[list(ts)[d::2],i,int(l==1)].mean(0) for l,ts in enumerate(phases) for d in range(2) for i in range(2)])
    np.save(here/f'pred{k}.npy',np.stack(saved))
    return dict(k=k,data=cases,cost=cost,win=cost[:,0]<cost[:,1],counts=counts,actions=actions),scores
def stats(a):
    idx=np.random.default_rng([743,1]).integers(0,12,(50000,12))
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(np.stack([r['cost'] for r in rows])))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
