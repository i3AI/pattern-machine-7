from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'134/run.py'));alg=runpy.run_path(str(here.parent/'132/run.py'))
group,freq=alg['group'],alg['freq']
def division(old,new,v,g,restricted):
    M,N=np.zeros((2,16,16));z=np.zeros(16,int)
    for C,x in [(M,v),(N,1)]:
        np.add.at(C,(old,new),x);np.add.at(C,(new,old),x)
    for block in ([np.where(g==k)[0] for k in range(2)] if restricted else [np.arange(16)]):
        a=M[np.ix_(block,block)];n=N[np.ix_(block,block)]
        c=(np.linalg.eigh(a-n*(a.sum()/n.sum()))[1][:,-1]>0).astype(int)
        z[block]=c^c[0]
    return z
def run(seed):
    b=base['run'](seed);r=np.random.default_rng(seed+9000);t=b['classes'];g=b['code'][0];u=b['labels']['repeat']
    alias=np.array([np.where(t==k)[0] for k in range(2)])
    h=np.zeros(16,int)
    for row in alias:h[row]=r.permutation([0,1]*4)
    pos=r.choice(5,2,replace=False);powers=16**np.arange(5);weights=2**np.arange(5)
    ids=r.choice(16**5,1024,replace=False);test=(ids[:,None]//powers)%16
    candidates=r.integers(16,size=(2200,5));valid=candidates[~np.isin(candidates@powers,ids)][:2048];assert len(valid)==2048
    flip=r.random(4096)<.15;ind=r.integers(8,size=4096)
    dist=np.array([b['outputs']['repeat'][np.where(u[b['inputs']['repeat']]==i)[0][0]] for i in [0,1]])
    out=dict(seed=seed,pos=pos,h=h,code=g,classes=t,test=test[:16],upper=u)
    i=np.arange(1600);uniform=r.integers(5,size=len(i));a0=r.integers(16,size=(len(i),5));offset=r.integers(1,16,size=len(i))
    allvalid=~np.isin(a0@powers,ids)
    for site in range(5):
        q=a0.copy();q[:,site]=(q[:,site]+offset)%16
        allvalid &= ~np.isin(q@powers,ids)
    ix=np.flatnonzero(allvalid)[:1024]
    informed=r.choice(pos,size=len(i))
    for name in ['uniform','adaptive','ordinary','informed']:
        a=a0.copy();j=uniform.copy()
        if name=='adaptive':j[ix[256:]]=chosen
        if name=='ordinary':j[ix[256:]]=plain
        if name=='informed':j[ix[256:]]=informed[ix[256:]]
        v=a.copy();old=a[i,j];v[i,j]=(old+offset)%16
        X=np.vstack([np.stack([a[ix],v[ix]],1).reshape(-1,5),valid,test])
        assert ((X[:2048:2]!=X[1:2048:2]).sum(1)==1).all()
        first=old[ix];second=v[ix,j[ix]]
        label=u[g[X[:,1:4]]@[4,2,1]];a,c,d=t[X[:,1:4]].T;usual=a^(c&d)
        active=h[X[:,pos[0]]]^h[X[:,pos[1]]];favored=usual^active
        Y=alias[favored[:4096]^flip,ind]
        pred=(dist[label[:4096]][:,g==1].sum(1)>.5).astype(int)
        if name=='uniform':
            def rates(y):
                changed=y[:512:2]!=y[1:512:2]
                return np.array([changed[j[ix[:256]]==k].mean() for k in range(5)])
            scores=rates(g[Y]^pred);naive=rates(g[Y])
            chosen=int(scores.argmax());plain=int(naive.argmax())
            out.update(scores=scores,naive=naive,chosen=chosen,plain=plain)
        outputs=dict(surprise=g[Y]^pred)
        proposals=dict(unsplit=None);diag={}
        for k,y in outputs.items():
            scores=2*(y[:2048:2]==y[1:2048:2]).astype(int)-1
            proposals[k]=division(first,second,scores,g,name=='within')
            diag[k]=np.bincount(j[ix],minlength=5)
        def fit(code):
            if code is None:rows=label
            else:
                raw=label*32+code[X]@weights;C=np.zeros((64,16))
                np.add.at(C,(raw[:2048],Y[:2048]),1);rows=group(C)[raw]
            M=np.full((2,16),.5);np.add.at(M,(rows[:2048],Y[:2048]),1);loss=0.
            for j0,y0 in zip(rows[2048:4096],Y[2048:]):
                loss-=np.log2(M[j0,y0]/M[j0].sum());M[j0,y0]+=1
            return loss,(M/M.sum(1,keepdims=True))[rows[4096:]],rows[4096:4112]
        models={};goal=np.arange(2)[None,:,None]
        def values(P):return np.where(goal==1,P[:,None,:],1-P[:,None,:])-[0,.15]
        actual=values(.15+.7*np.stack([usual[4096:],favored[4096:]],1));best=actual.argmax(2)
        truth=(.15+.7*(favored[4096:,None]==t))/8;passive=dist[label[4096:]]
        for k,z in proposals.items():
            loss,P,rows=fit(z);use=k=='given' or loss<models.get('unsplit',dict(loss=-1))['loss']
            rawTV=abs(P-truth).sum(1).mean()/2
            if k=='unsplit':default=P,rows
            if not use:P,rows=default
            act=values(np.column_stack([passive[:,g==1].sum(1),P[:,g==1].sum(1)])).argmax(2)
            pay=np.take_along_axis(actual,act[:,:,None],2)[...,0]
            def agree(m):return max((z[m]==h[m]).mean(),(z[m]!=h[m]).mean())
            models[k]=dict(tv=abs(P-truth).sum(1).mean()/2,rawTV=rawTV,regret=(actual.max(2)-pay).mean(),loss=loss,outputs=P[:16],inputs=rows,act=act[:16],code=z,use=use,agreement=agree(slice(None)) if z is not None else None,local=np.mean([agree(g==i) for i in [0,1]]) if z is not None else None)
        out[name]=dict(models=models,passive=passive[:16],truth=truth[:16],optimal=best[:16],practice=X[512:514],observed=Y[512:514],diagnostic=diag,expected=pred[512:514])
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(4400,4420)],default=lambda a:a.tolist(),allow_nan=False))
