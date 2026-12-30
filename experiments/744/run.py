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
from pm7.integrated.r744.unit import Learner,views
names=['Timely','Stale','Greedy','Random','Cycle','Explore']
def draws(k):
    r=np.random.default_rng([744,k])
    q,h,rand,probe=r.integers(2,size=(4,68,256))
    return zip(q,h,rand,probe,r.random((68,256)))
def run(k):
    nets=[Learner(s) for s in names];cases=[[None,None] for _ in range(4)];worst=np.full(4,-1.)
    saved=[];actions=[];scores=[[] for _ in range(4)]
    for t,(x,(q,h,rand,probe,coin)) in enumerate(zip(stream(k)[:-1].reshape(68,256,32),draws(k))):
        mean,v=views(x);j=np.arange(4,252);dest=j+1+3*h[j];y=v[dest,q[j]]
        ps=[];acts=[];votes=[]
        for net in nets:
            a,d,u=net.plan(t,q,h,rand,coin);acts.append(a);votes.append([d,u])
            seen=v[np.arange(256),a]
            ps.append([net.predict(mean,seen,a,q,h),net.predict(mean,v[np.arange(256),probe],probe,q,h)])
            net.learn(mean,seen,a)
        acts=np.array(acts);p=np.array(ps).transpose(1,2,0,3)
        saved.append(p.astype('float32'));actions.append(np.stack([acts,*np.array(votes).transpose(1,0,2)]))
        if t<44:continue
        e=np.concatenate([((p-y[None,:,None])**2).mean(-1),(acts[:,dest].T!=q[j,None])[None]])
        for l in [0,1]:
            i=2*(t%2)+l;sel=np.flatnonzero(h[j]==l)
            scores[i].append(e[:,sel])
            def ex(z):
                g=j[z]
                return dict(t=t,j=int(g),past=mean[g-4:g],mean=mean[g],both=v[g],act=acts[:,g],probe=probe[g],p=p[:,z],y=y[z],target=q[g],later=acts[:,dest[z]],votes=np.array(votes)[:,:,g])
            if t<46:cases[i][0]=ex(sel[0])
            z=sel[e[0,sel,0].argmax()]
            if e[0,z,0]>worst[i]:cases[i][1]=ex(z);worst[i]=e[0,z,0]
    np.save(here/f'pred{k}.npy',np.stack(saved));np.save(here/f'votes{k}.npy',np.stack(actions))
    scores=np.stack([np.concatenate(a,1).mean(1) for a in scores]).reshape(12,6)
    return dict(k=k,data=cases,cost=scores,win=scores[:,0]<scores[:,1]),scores
def stats(a):
    idx=np.random.default_rng([744,1]).integers(0,12,(50000,12))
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
