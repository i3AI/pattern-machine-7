from pathlib import Path
import numpy as np,sys,json,importlib.util
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
spec=importlib.util.spec_from_file_location('prior',here.parent/'483/run.py')
prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
from pm7.integrated.r484.neighborhood import predict,features,read
tails=np.array([np.arange(t+1024,t+2045) for t in range(0,8192,2048)])
early=np.array([np.arange(t,t+128) for t in (4096,6144)])
train=tails[:2].ravel()
def setup(seed):
    s=prior.world(seed)[0]
    u=np.pad(s,((0,0),(2,3),(0,0)))
    h=np.concatenate([u[:,i:i+8192] for i in (0,1)],2)
    v=np.stack([u[:,i:i+8192] for i in range(1,6)],2)
    y=np.concatenate([s,v[:,:,1:].mean(2)],2)
    a=np.abs(np.diff(v,axis=2)).mean(2)
    slots=np.arange(8192)
    slots[512:]=np.random.default_rng([seed,484]).integers(0,slots[512:]+1)
    return h,np.concatenate([y,y*y],2),a,np.tile(slots,(2,1))
def decisions(t,b,q):
    saves=1-t[:,2:,0,:]/t[:,2:,0,1,None]
    tests=[]
    for j in [0,2]:
        tests.append([*(saves[0,:,j]>=.05),*(saves[0,:,j]-saves[1,:,j]>=.03),*(t[0,:,:,j]<t[0,:,:,1]).ravel(),*(b[0,:,:,j]<=1.15*b[0,:,:,1]+.01).ravel()])
    a=q[:,0,None];c=q[:,1:3]
    transfer=[*(a[:,0]<=.95*q[:,6]),((a<=.95*c).all(1)).any(),*((a<=1.02*c+.005).all(1)),*(a[:,0]<=1.1*q[:,5]+.005)]
    return dict(tests=tests,transfer=transfer,local=all(tests[0]),linear=all(tests[1]),passed=all(tests[0]+transfer))
def run(seeds):
    H,Y,A,S=[np.concatenate(v) for v in zip(*(setup(seed) for seed in seeds))]
    out=predict(H,Y,S);rows=[]
    for k,seed in enumerate(seeds):
        i=2*k;r=slice(i,i+2);h=H[i];p=out[i,:,0];a=A[i]
        f=np.concatenate([out[r,:,:,:16],np.tile(H[r,:,None,8:],(1,1,1,2))],2).reshape(2,8192,4,2,8)
        loss=((f-Y[r,:,None,:16].reshape(2,8192,1,2,8))**2).mean(-1).swapaxes(2,3)
        t=loss[:,tails].mean(2);b=loss[:,early].mean(2)
        codes=features(h,p,train,seed)
        ans=np.stack([read(x,a,train) for x in codes],1)
        q=((ans-a[:,None])**2).mean(-1)[tails[2:]].mean(1)
        samples=[dict(t=l,input=h[l],target=Y[i,l],pred=out[i,l],code=codes[0][l],truth=a[l],answer=ans[l]) for l in tails[2:,::128].ravel()]
        rows.append(dict(seed=seed,tail=t,early=b,q=q,samples=samples,**decisions(t,b,q)))
    return rows
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps(run(range(43200,43220)),default=lambda v:v.tolist(),allow_nan=False))
