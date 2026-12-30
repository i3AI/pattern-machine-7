from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'134/run.py'))
alg=runpy.run_path(str(here.parent/'132/run.py'))
group,freq=alg['group'],alg['freq']
def division(X,labels,Y):
    n,w=X.shape;M=np.zeros((16,16));support=0
    for i in range(w):
        keys=np.delete(X,i,axis=1)@(16**np.arange(w-1))+labels*16**(w-1)
        _,inv,counts=np.unique(keys,return_inverse=True,return_counts=True)
        js=np.flatnonzero(counts[inv]>1)
        if not len(js):continue
        _,ix=np.unique(inv[js],return_inverse=True)
        C=np.zeros((ix.max()+1,16,16));np.add.at(C,(ix,X[js,i],Y[js]),1)
        support+=int(((C.sum(2)>0).sum(1)>1).sum())
        C-=C.sum(2,keepdims=True)*C.sum(1,keepdims=True)/C.sum((1,2),keepdims=True)
        A=C.transpose(1,0,2).reshape(16,-1);M+=A@A.T
    v=np.linalg.eigh(M)[1][:,-1];g=(v>0).astype(int)
    return g^g[0] if M.any() else np.zeros(16,int),support
def world(seed,w,b):
    r=np.random.default_rng([seed,w]);t=b['classes'];g=b['code'][0];u=b['labels']['repeat'];assert np.array_equal(t,g)
    alias=np.array([np.where(t==k)[0] for k in range(2)])
    h=np.zeros(16,int)
    for row in alias:h[row]=r.permutation([0,1]*4)
    pos=r.choice(w,2,replace=False);powers=16**np.arange(w);weights=2**np.arange(w)
    ids=r.choice(16**w,1024,replace=False);test=(ids[:,None]//powers)%16
    def draw(paired):
        a=[]
        while len(a)<4096:
            n=3000;z=r.integers(16,size=(n,w))
            if paired:
                j=r.integers(w,size=n);i=np.arange(n);v=z.copy();old=z[i,j];row=alias[g[old]]
                v[i,j]=row[(row!=old[:,None])].reshape(n,7)[i,r.integers(7,size=n)]
                sel=~np.isin(z@powers,ids)&~np.isin(v@powers,ids)
                a.extend(np.stack([z[sel],v[sel]],1).reshape(-1,w))
            else:a.extend(z[~np.isin(z@powers,ids)])
        return np.vstack([a[:4096],test])
    patches=[draw(False),draw(True)]
    assert ((patches[1][:4096:2]!=patches[1][1:4096:2]).sum(1)==1).all()
    flip=r.random(4096)<.15;ind=r.integers(8,size=4096)
    dist=np.array([b['outputs']['repeat'][np.where(u[b['inputs']['repeat']]==i)[0][0]] for i in [0,1]])
    out=dict(pos=pos,h=h,test=test[:16])
    for mode,X in zip(['independent','paired'],patches):
        assert not np.isin(X[:4096]@powers,ids).any()
        center=t[X[:,w//2-1:w//2+2]];label=u[center@[4,2,1]];a,c,d=center.T;usual=a^(c&d)
        active=h[X[:,pos[0]]]^h[X[:,pos[1]]]
        for kind,change in [('active',active),('inert',np.zeros(len(X),int))]:
            favored=usual^change;v=alias[favored[:4096]^flip,ind]
            z,support=division(X[:2048],label[:2048],v[:2048])
            def fit(code,compress):
                if code is None:raw=label;idx=np.arange(2)
                else:
                    raw=label*2**w+code[X]@weights;C=np.zeros((2**(w+1),16))
                    np.add.at(C,(raw[:2048],v[:2048]),1)
                    idx=group(C) if compress else np.arange(len(C))
                rows=idx[raw];M=np.full((len(idx),16),.5);np.add.at(M,(rows[:2048],v[:2048]),1)
                loss=0.
                for j,y in zip(rows[2048:4096],v[2048:]):
                    loss-=np.log2(M[j,y]/M[j].sum());M[j,y]+=1
                return loss,freq(M-.5)[rows[4096:]],rows[4096:4112]
            methods=dict(unsplit=fit(None,False),split=fit(z,True),counts=fit(z,False),given=fit(h,True))
            pick=min(['unsplit','split'],key=lambda k:methods[k][0]);methods['select']=methods[pick]
            models={};goal=np.arange(2)[None,:,None]
            def values(P):return np.where(goal==1,P[:,None,:],1-P[:,None,:])-[0,.15]
            actual=values(.15+.7*np.stack([usual[4096:],favored[4096:]],1));best=actual.argmax(2).astype(bool)
            truth=(.15+.7*(favored[4096:,None]==t))/8;passive=dist[label[4096:]]
            for k,(loss,P,rows) in methods.items():
                act=values(np.column_stack([passive[:,g==1].sum(1),P[:,g==1].sum(1)])).argmax(2)
                pay=np.take_along_axis(actual,act[:,:,None],2)[...,0]
                models[k]=dict(tv=abs(P-truth).sum(1).mean()/2,regret=(actual.max(2)-pay).mean(),loss=loss,outputs=P[:16],inputs=rows,act=act[:16],take=act[best].mean() if best.any() else None,waste=act[~best].mean())
            out[mode+kind]=dict(code=z,pick=pick,support=support,agreement=max((z==h).mean(),(z!=h).mean()),models=models,passive=passive[:16],truth=truth[:16],optimal=best[:16].astype(int),practice=X[:2],observed=v[:2])
    return out
def run(seed):
    b=base['run'](seed)
    return dict(seed=seed,classes=b['classes'],upper=b['labels']['repeat'],small=world(seed,3,b),large=world(seed,5,b))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(4200,4220)],default=lambda a:a.tolist()))
