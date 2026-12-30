from pathlib import Path
import numpy as np,sys,importlib,json
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r619.message import message
from pm7.integrated.r614.private import private
def data(k):
    if k==12:
        _,_,z,_,perm,m=importlib.import_module('experiments.618.run').source()
        return z,perm,m,[np.arange(8191,32767).reshape(3,2,-1)[:,d].flatten() for d in range(2)]
    a,b,_,perm=importlib.import_module('experiments.615.run').data(k)
    def join(x,y):return np.concatenate([x[:1536],y[:1152],x[1536:],y[1152:]])
    def pad(x):return np.concatenate([x,x[-1:]])
    t=np.arange(1152,2303);dom=np.where(t//192%2,2,(t//384+k)%2)
    groups=[np.arange(2752,3200),np.arange(3264,4224)]+[t[(dom==d)&(t%192<191)]+3073 for d in range(3)]
    return join(a[0],b[0]),perm,join(pad(a[2]),pad(b[2]))[:-1],groups
def run(k):
    z,perm,m,groups=data(k)
    base=np.stack([np.einsum('ij,ijd->id',b,o) for b,o in private(z,perm)])
    blocks,P=zip(*message(z,base,m,k));pred=np.concatenate(blocks)
    err=((pred-z[1:,None,None])**2).mean(-1)
    loss=np.take_along_axis(err,m[:,None,None,4:],axis=3).mean(3)
    samples=[]
    for g in groups:
        i=g[(loss[g,1,0]-loss[g,1,4]).argmax()]
        for t in (g[0],i):
            j=m[t,4:][np.argmax(err[t,1,0,m[t,4:]]-err[t,1,4,m[t,4:]])]
            v=m[t,:4]
            samples.append(dict(t=t,j=j,prev=z[t],v=v,seen=z[t+1,v],base=base[t],target=z[t+1,j],pred=pred[t,:,:,j],codes=np.einsum('id,ikdu->iku',z[t+1,v]-base[t,v],P[t//128][v])))
    windows=[loss[g].reshape(12,1024,2,5).mean(1) for g in groups] if k==12 else []
    return dict(k=k,cost=[loss[g].mean(0) for g in groups],windows=windows,samples=samples),loss
if __name__=='__main__':
    rows,loss=zip(*(run(k) for k in range(13)))
    np.save(here/'scores.npy',np.concatenate(loss))
    (here/'results.json').write_text(json.dumps(rows,default=lambda v:v.tolist(),allow_nan=False))
