import importlib.util,json
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('m',here.parent/'057/run.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def maps(x):
    a=np.arange(48)
    first=m.groups(x,48)[0]
    second=m.groups(m.collapse(first[x]),first.max()+1)[0][first]
    C=np.bincount(x[:-1]*48+x[1:],minlength=48**2).reshape(48,48)+1/48
    P=C/C.sum(1,keepdims=True)
    codes=dict(raw=a,first=first,second=second,pooled=a*0)
    for h in [1,4,16,64]:
        F=np.linalg.matrix_power(P,h)
        R=F/np.linalg.norm(F,axis=1,keepdims=True)
        c=a.copy()
        for i,j in zip(*np.where(np.triu(R@R.T>=.5,1))):c[c==c[j]]=c[i]
        codes[str(h)]=np.unique(c,return_inverse=True)[1]
    return codes
def task(rng,p,codes,source):
    B=100
    y=rng.integers(2,size=(B,48))[:,codes[source]]
    places=rng.random((B,3,4)).argsort(2)+4*np.arange(3)[None,:,None]
    members=rng.random((B,12,4)).argsort(2)
    symbols=np.argsort(p,kind='stable')[4*places.reshape(B,12,1)+members]
    pick=symbols.reshape(B,3,4,4)[:,:,:2].reshape(B,6,4)
    query=symbols.reshape(B,3,4,4)[:,:,2:].reshape(B,24)
    known=np.take_along_axis(pick[:,:,0],rng.random((B,6)).argsort(1),1)
    other=pick[:,:,1:].reshape(B,18)
    keys=np.column_stack([known,query,other])
    assert np.all(np.sort(keys)==np.arange(48))
    target=np.take_along_axis(y,keys,1)
    pred={};loss={}
    for name,c in codes.items():
        match=c[keys][:,:,None]==c[known][:,None,:]
        match[:,np.arange(6),np.arange(6)]=False
        n=match.sum(2)
        pred[name]=np.where(n,(match*target[:,None,:6]).sum(2)/np.maximum(n,1),.5)
        loss[name]=((pred[name][:,:6]-target[:,:6])**2).mean(1)
    choices={}
    for tag,menu in [('repeat',['raw','first','second','pooled']),('flat',['raw','1','4','16','64','pooled'])]:
        unique={tuple(codes[k]):k for k in menu[::-1]}
        menu=sorted(unique.values(),key=lambda k:(-len(set(codes[k])),menu.index(k)))
        idx=np.argmin([loss[k] for k in menu],axis=0)
        choices[tag]=[menu[i] for i in idx]
        stack=np.stack([pred[k] for k in menu])
        pred[tag]=stack[idx,np.arange(B)]
        pred[tag+'Mix']=stack.mean(0)
    def score(v):
        err=(v-target)**2
        return dict(new=err[:,6:30].mean(),seen=err[:,30:].mean(),examples=v[:3,6:].round(5).tolist())
    return dict(scores={k:score(v) for k,v in pred.items()},choices=choices,keys=keys[:3].tolist(),target=target[:3].tolist())
def world(seed):
    rng=np.random.default_rng(seed)
    perm=rng.permutation(48);p=perm//4
    j=np.arange(12)
    T=.75*np.eye(12)+.25*(.8/3*((j[:,None]//4==j//4)&(j[:,None]!=j))+.05*((j[:,None]//4+1)%3==j//4))
    z=np.zeros(32769,int);z[0]=rng.integers(12)
    cdf=T.cumsum(1)
    for i,r in enumerate(rng.random(32768),1):z[i]=np.searchsorted(cdf[z[i-1]],r)
    x=np.argsort(perm)[4*z+rng.integers(4,size=len(z))]
    assert np.array_equal(p[x],z)
    codes=dict(**maps(x),place=p,region=p//4)
    return dict(seed=seed,maps={k:v.tolist() for k,v in codes.items()},tasks={k:task(rng,p,codes,k) for k in ['region','place','raw']})
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([world(i) for i in range(1140,1160)]))
