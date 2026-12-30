from pathlib import Path
import sys,numpy as np,json
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r618.archive import run_stream,controls
def source():
    x=[np.frombuffer(p.read_bytes()[:131072],np.uint8).reshape(4,-1,8) for p in [here/'corpus.txt',here.parent/'434'/'code.txt']]
    byte=np.stack(x,1).reshape(-1,8);bits=2.*np.unpackbits(byte[...,None],axis=2)-1
    r=np.random.default_rng([618,0])
    A=np.stack([np.linalg.qr(r.normal(size=(8,8)))[0] for _ in range(8)])
    perm=np.array([np.r_[r.permutation(6),6,7] for _ in range(8)])
    mask=np.stack([r.permutation(8) for _ in byte[1:]])
    return byte,bits,np.einsum('tij,ijd->tid',bits,A),A,perm,mask
def run():
    byte,bits,z,A,perm,m=source()
    p,b,o,edge,w=map(np.stack,zip(*run_stream(z,perm,m)))
    out=controls(z,bits,byte,A,m,p[:,1])
    pred=np.concatenate([np.einsum('tmij,idj->tmid',p,A),out],1)
    y=bits[1:];bad=(pred>=0)!=(y[:,None]>0)
    val=np.stack([((pred-y[:,None])**2).mean(-1),bad.mean(-1),bad.any(-1)],1)
    hidden=np.take_along_axis(val,m[:,None,None,4:],axis=-1)
    scores=hidden.mean(-1);t=np.arange(1,len(byte))
    windows=[];samples=[];cost=[];use=[]
    for d in range(2):
        groups=[np.where(t//4096==d)[0]]+[np.arange(i,i+1024)-1 for i in range(8192,32768,1024) if i//4096%2==d]
        windows.append([scores[g].mean(0) for g in groups])
        g=np.concatenate(groups[1:]);cost.append(scores[g].mean(0));use.append(np.stack([np.bincount(w[g,i],minlength=8) for i in range(8)]))
        for v in [-np.arange(len(g)*4).reshape(-1,4),hidden[g,0,0]-hidden[g,0,1]]:
            a,j=np.unravel_index(v.argmax(),v.shape);i=g[a];s=m[i,4+j]
            samples.append(dict(t=i+1,site=s,prev=byte[i],visible=m[i,:4],seen=byte[i+1,m[i,:4]],target=byte[i+1,s],bits=y[i,s],pred=pred[i,:,s],prob=b[i,s],opts=o[i,s]@A[s].T,peers=edge[i,s],received=w[i,m[i,:4]]))
    windows=np.array(windows)
    return dict(cost=cost,windows=windows,usage=use,samples=samples,win=(windows[:,1:,0,0]<windows[:,1:,0,1]).mean(1)),scores
if __name__=='__main__':
    row,s=run()
    (here/'results.json').write_text(json.dumps([row],default=lambda a:a.tolist(),allow_nan=False))
    np.save(here/'scores.npy',s)
