import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r778.unit import Network
names=['Activity','Hold','Zero','Probe','Told']
phases=[(42+64*j,66+64*j) for j in range(5)]+[(194,202)]
def stream(k):
    r=np.random.default_rng([778,k]);u=np.linalg.qr(r.normal(size=(4,4)))[0][0]
    s=r.normal(size=(2,3));s/=np.linalg.norm(s,axis=1,keepdims=True)
    for b in range(322):
        phase=(b-2)//64
        x=r.normal(size=(4,64,4));x[:,:,1:]=0
        v=np.eye(4)[[0]*4]
        if phase<0:x*=0
        if phase==1:x[:2]=0
        if phase==3:
            x[:2,:,0]=0;x[:2,:,1:]=r.normal(size=(2,64,3))
            v[:2,0]=0;v[:2,1:]=s
        h=(x*v[:,None]).sum((0,2))
        y=r.normal(size=(64,4));y+=(.4*h-.4*(y@u))[:,None]*u
        yield x,y,u,v
keys=['pred','send','relay','messages','sent','reply','feedback']
def run(k):
    data=[];scores=[];net=Network(k);logs=[];loss=[];examples=[]
    for b,(x,y,v,truth) in enumerate(stream(k)):
        out=[z[[2,1,0,3,4]] for z in net.block(b,x,y,truth)]
        logs.append(out)
        p,L,R,z,a,reply,down=out
        e=p-y;err=np.stack([(e@v)**2,(e**2).mean(-1)])
        loss.append(err.mean(-1))
        def ex(t):return dict(b=b,t=int(t),x=x[:,t],true=y[t],axis=v,pred=p[:,t],z=z[:,:,t],a=a[:,t],reply=reply[:,t],down=down[:,:,t])
        examples.append([ex(0),ex(err[0,0].argmax()),ex(err[1,0].argmax())])
    for key,val in zip(keys+['loss'],[*zip(*logs),loss]):np.save(here/f'{key}{k}.npy',val)
    loss=np.array(loss)
    for b,end in phases:
        for j in range(2):
            scores.append(loss[b:end,j].mean(0))
            def err(o):
                e=o['pred'][0]-o['true']
                return (e@o['axis'])**2 if not j else (e**2).mean()
            data.append([examples[b][0],max([z[j+1] for z in examples[b:end]],key=err)])
    cost=np.stack(scores)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([778,1]).integers(0,12,(50000,12))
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
