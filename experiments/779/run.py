import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r779.unit import Network
names=['Shared','Separate','Shift','Mean','Private','Dense']
def source(k):
    data=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(data['pixels'])),np.uint8).reshape(12,3072,14,14)
    idx=np.random.default_rng([750,k]).permutation(3072)[1680:2640]
    ink=np.pad(pix[k,idx].reshape(3,4480,14)/255,((0,0),(0,0),(1,1)))
    start=131072+17920*k
    txt=(here.parent/'618/corpus.txt').read_bytes()[start:start+17920]
    bits=np.unpackbits(np.frombuffer(txt,np.uint8)).reshape(2,4480,16)
    return np.vstack([ink[0],bits[0],ink[1],bits[1],ink[2]]),np.array(data['indices'])[k,idx]
keys=['pred','base','centered','messages','sent','feedback','down']
def inputs(k):
    x,_=source(k);u=x.reshape(-1,4,4);v=k%4
    return u[:,[(v+1)%4,(v+3)%4]],u[:,[v,(v+2)%4,v,(v+2)%4]].transpose(1,0,2)
def targets(y,I):
    return np.stack([a[I+d] for a,d in zip(y,[1,1,4,4])])
def run(k):
    X,y=inputs(k);net=Network(k);logs=[]
    for i in range(0,len(X),64):
        x=X[i:i+64];p,state,a=net.issue(x,y[:,i:i+64])
        h,g=net.learn(x,state,targets(y,np.arange(max(0,i-4),i+60)))
        logs.append((p,state[1],state[2],state[3],a,h,g))
    vals=[np.concatenate(v,axis=d) for v,d in zip(zip(*logs),[2,1,0,2,1,1,2])]
    for key,val in zip(keys,vals):np.save(here/f'{key}{k}.npy',val)
    p,b,c,z,a,h,g=vals
    scores=[];data=[]
    for phase in range(5):
        for j,d in enumerate([1,4]):
            I=np.arange(4480*phase,4480*(phase+1)-d)
            sl=slice(2*j,2*j+2)
            e=((p[:,sl][:,:,I]-y[sl][:,I+d])**2).mean((1,3)).T
            scores.append(e.mean(0))
            def ex(i):
                t=I[i]
                return dict(t=int(t),x=X[t],local=y[sl,t],base=b[sl,t],true=y[sl,t+d].ravel(),pred=p[:,sl,t].reshape(6,8),z=z[:,:,t],a=a[:,t],center=c[t],d=d)
            data.append([ex(0),ex(e[:,0].argmax())])
    cost=np.stack(scores)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,4]),cost
def stats(a):
    idx=np.random.default_rng([779,1]).integers(0,12,(50000,12))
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
