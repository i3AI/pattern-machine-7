import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r776.unit import Tree
sizes=[4,8]
names=['Relay','NoLeaf','NoRelay','Fixed','Short','Dense']
phases=[(64,96),(160,192),(224,256),(96,104)]
def stream(k,n):
    r=np.random.default_rng([776,k,n])
    U=np.linalg.qr(r.normal(size=(n,n,n)))[0]
    V=np.linalg.qr(r.normal(size=(n,n)))[0];sign=r.choice([-1,1],size=(2,n))
    for b in range(256):
        j=int(b>=96);v=V[j]
        x=r.normal(size=(n,64,n));y=r.normal(size=(64,n))
        if b<192:
            h=np.einsum('nti,ni,n->t',x,U[:,j],sign[j])/np.sqrt(n)
            y+=(.8*h-.4*(y@v))[:,None]*v
        yield x,y,v
keys=['pred','leaf','relay','head','short','dense','messages','sent','reply','feedback']
def run(k):
    data=[];scores=[]
    for n in sizes:
        tree=Tree(n,k);logs=[];loss=[];examples=[]
        for b,(x,y,v) in enumerate(stream(k,n)):
            out=tree.step(x,y);logs.append(out)
            p,L,R,H,J,B,z,a,reply,down=out
            e=p-y;err=np.stack([(e@v)**2,(e**2).mean(-1)])
            loss.append(err.mean(-1))
            def ex(t):return dict(b=b,t=int(t),x=x[:,t],true=y[t],axis=v,pred=p[:,t],z=z[:,:,t],a=a[:,t],reply=reply[:,t],down=down[:,:,t])
            examples.append([ex(0),ex(err[0,0].argmax()),ex(err[1,0].argmax())])
        for key,val in zip(keys+['loss'],[*zip(*logs),loss]):np.save(here/f'{key}{n}_{k}.npy',val)
        loss=np.array(loss)
        for b,end in phases:
            for j in range(2):
                scores.append(loss[b:end,j].mean(0))
                def err(o):
                    e=o['pred'][0]-o['true']
                    return (e@o['axis'])**2 if not j else (e**2).mean()
                data.append([examples[b][0],max([z[j+1] for z in examples[b:end]],key=err)])
    cost=np.stack(scores)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,2]),cost
def stats(a):
    idx=np.random.default_rng([776,1]).integers(0,12,(50000,12))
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
