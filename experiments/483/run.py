from pathlib import Path
import numpy as np,json,sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]));sys.path.insert(0,str(here.parent/'434'))
import motion
from pm7.integrated.r483.reciprocal import stream
names=['Pair','Fast','Delay','Late','Flat','Current','Copy']
def world(seed):
    m=motion.world(seed)[1].reshape(-1,8)[:4096]
    c=np.frombuffer((here.parent/'434/code.txt').read_bytes(),np.uint8,4096,65536+4096*(seed-43200))
    c=2.*np.unpackbits(c[:,None],axis=1)-1
    s=np.concatenate([m[:2048],c[:2048],m[2048:],c[2048:]])
    rng=np.random.default_rng([seed,483])
    mask=np.repeat(rng.random((2048,8)).argsort(1).argsort(1)>=2,4,axis=0)
    shuffled=np.vstack([rng.permutation(b,axis=0) for b in np.split(s,64)])
    return np.stack([s,shuffled]),mask

def score(loss):
    seg=loss.reshape(2,4,2048,2,7)
    means=seg.mean(2);tail=seg[:,:,1024:].mean(2);start=seg[:,2:,:128].mean(2)
    life=(means[:,:2]+means[:,2:])/2
    gain=1-life[:,:,:,0]/life[:,:,:,5]
    gates=[*(gain[0]>=.05).ravel(),*(gain[0,:,0]-gain[1,:,0]>=.03),*(tail[0,:,:,0]<=1.05*tail[0,:,:,1]+.005).ravel(),*(start[0,:,:,0]<=1.15*start[0,:,:,1]+.01).ravel()]
    def ok(a,b):return any(a<=.98*b) and all(a<=1.02*b+.005)
    z=life[0,:,1]
    controls=z[:,[1,2]]
    feedback=any((z[:,0,None]<=.98*controls).all(1)) and (z[:,0,None]<=1.02*controls+.005).all()
    return dict(life=life,tail=tail,start=start,gain=gain,gates=gates+[feedback],passed=all(gates) and feedback,history=ok(z[:,0],z[:,3]))
def run(seeds):
    w=[world(seed) for seed in seeds]
    s=np.concatenate([g for g,m in w]);mask=np.repeat(np.stack([m for g,m in w]),2,0)
    x=np.where(mask,s,np.nan);examples=[]
    def log(i,p,a,slow,fast,weight):
        if i%256==0 or i%2048 in (1,3,127,2047):examples.append((i,np.stack([slow,fast,weight],1),np.stack([p,a],1)))
    loss=[]
    for i,(p,a) in enumerate(stream(x,log)):
        diff=np.stack([p,a],1)-s[:,i,None,None]
        loss.append((diff**2*(~mask[:,i,None,None])).sum(3)/2)
    e=np.stack(loss,1)
    return [dict(seed=seed,examples=[dict(i=i,current=s[2*k:2*k+2,i],visible=mask[2*k,i],trace=b[2*k:2*k+2],pred=o[2*k:2*k+2]) for i,b,o in examples],**score(e[2*k:2*k+2])) for k,seed in enumerate(seeds)]
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps(run(range(43200,43220)),default=lambda x:x.tolist(),allow_nan=False))
