from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'134/run.py'))
alg=runpy.run_path(str(here.parent/'132/run.py'))
split,freq=alg['split'],alg['freq']
pairs=[(0,1),(0,2),(1,2)]
def run(seed):
    b=base['run'](seed);t=b['classes'];g=b['code'][0];u=b['labels']['repeat']
    r=np.random.default_rng(seed+9500);alias=np.array([np.where(t==k)[0] for k in range(2)])
    h=np.zeros(16,int)
    for row in alias:h[row]=r.permutation([0,1]*4)
    pos=int(r.integers(3));left,right=pairs[pos]
    X=r.permutation(np.indices((16,16,16)).reshape(3,-1).T)
    a,c,d=t[X].T;true=a^(c&d);active=h[X[:,left]]^h[X[:,right]]
    bits=g[X]@[4,2,1];labels=u[bits]
    color=np.array([b['outputs']['repeat'][np.where(u[b['inputs']['repeat']]==i)[0][0]] for i in [0,1]])
    passive=color[labels[2048:]];flips=r.random(2048)<.15;ind=r.integers(8,size=2048)
    out=dict(seed=seed,classes=t,code=g,upper=u,h=h,pos=pos,test=X[2048:2080],ordinary=passive[:32],targets=alias[:,0])
    for name,change in [('inert',np.zeros(len(true),int)),('active',active)]:
        nextclass=true^change;observed=alias[nextclass[:2048]^flips,ind]
        def division(i,j):
            C=np.zeros((16,32,16))
            np.add.at(C,(X[:1024,i],X[:1024,j]*2+labels[:1024],observed[:1024]),1)
            exp=C.sum(0)/np.maximum(C.sum((0,2))[:,None],1)
            return split((C-C.sum(2,keepdims=True)*exp).reshape(16,-1))
        def fit(z):
            M=np.full((int(z.max())+1,16),.5)
            np.add.at(M,(z[:1024],observed[:1024]),1)
            loss=0.
            for row,v in zip(z[1024:2048],observed[1024:]):
                loss-=np.log2(M[row,v]/M[row].sum());M[row,v]+=1
            return loss,(M/M.sum(1,keepdims=True))[z[2048:]],z[2048:2080]
        codes=[[division(i,j),division(j,i)] for i,j in pairs]
        results={'unsplit':fit(labels),'bits':fit(bits),'given':fit(4*labels+2*h[X[:,left]]+h[X[:,right]])}
        for j,(i,k) in enumerate(pairs):
            l,v=codes[j];results['pair'+str(j)]=fit(4*labels+2*l[X[:,i]]+v[X[:,k]])
            results['single'+str(j)]=fit(16*labels+X[:,j])
        pick=min(['unsplit','pair0','pair1','pair2'],key=lambda k:results[k][0]);single=min(['single0','single1','single2'],key=lambda k:results[k][0])
        results.update(select=results[pick],single=results[single],known=results['pair'+str(pos)])
        results['direct']=(None,np.repeat(freq(np.bincount(observed,minlength=16)[None]),2048,0),np.arange(2048,2080))
        truth=(.15+.7*(nextclass[2048:,None]==t))/8
        goal=np.arange(2)[None,:,None]
        def utility(probs):return np.where(goal==1,probs[:,None,:],1-probs[:,None,:])-[0,.15]
        actual=utility(.15+.7*np.stack([true[2048:],nextclass[2048:]],1))
        models={}
        for k,(s,p,z) in results.items():
            assert np.allclose(p.sum(1),1)
            vals=utility(np.column_stack([passive[:,g==1].sum(1),p[:,g==1].sum(1)]))
            choice=vals.argmax(2);rew=np.take_along_axis(actual,choice[:,:,None],2).mean()
            models[k]=dict(tv=abs(p-truth).sum(1).mean()/2,regret=actual.max(2).mean()-rew,reward=rew,loss=s,outputs=p[:32],inputs=z,choices=choice[:32])
        out[name]=dict(pick=pick,single=single,codes=codes,models=models,truth=truth[:32],optimal=actual.argmax(2)[:32],accuracy=[max((v==h).mean(),(v!=h).mean()) for v in codes[pos]])
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(4100,4120)],default=lambda a:a.tolist()))
