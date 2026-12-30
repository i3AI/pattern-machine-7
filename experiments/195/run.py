from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
a=runpy.run_path(str(here.parent/'193/run.py'));b=a['a']['b']
def run(seed):
    out,P,freq,true,r,S,encode,one,up=a['train'](seed)
    n=len(P);N=384;family=np.repeat([0,1,0],128);ix=np.arange(12)
    stock=ix%4;station=ix//4
    g=np.stack([r.integers(2,size=4)[station if t else stock] for t in family],1)
    perm=np.stack([r.permutation(12) for _ in family]);support=perm[:,:6];held=perm[:,6:]
    labels=g.T[np.arange(N)[:,None],support];X=S[6*support+r.integers(6,size=support.shape)]+r.normal(0,.25,(*support.shape,80))
    codes=one[encode(X)];fine,ef=a['fit'](codes,labels,n);coarse,ec=a['fit'](up[codes],labels,up.max()+1);coarse=coarse[up]
    assert n==12 and len(set(out['codes']))==12 and np.all(freq.max(1)==1)
    inv=np.argsort(out['codes']);truth=[stock[inv],station[inv]]
    predictions=dict(fine=fine,stock=coarse,hard=np.where(ec>ef,coarse,fine))
    for k in ['rolling','lifetime','pair','given']:predictions[k]=np.zeros_like(fine)
    A=np.zeros((2,n,n),int);B=A.copy();history=[];rows=[]
    for i,(x,y,h) in enumerate(zip(codes,labels,family)):
        def agree(T):return (T[0]>=3)&(T[1]==0)
        links=agree(A);m=b['cluster']((~links).astype(float));life=b['cluster']((~agree(B)).astype(float))
        for k,z in [('rolling',m),('lifetime',life),('pair',None),('given',truth[h])]:
            W=(links|np.eye(n,dtype=bool))[:,x] if z is None else z[:,None]==z[x]
            predictions[k][:,i]=np.where(W.sum(1)>0,(W@y)/np.maximum(1,W.sum(1)),.5)
        F=freq@np.eye(m.max()+1)[m];Y=true@F;w=F.T/F.sum(0)[:,None]
        mean=np.einsum('ij,jab->iab',w,Y)
        closure=(np.abs(Y[:,None]-mean[None,:]).sum(-1).mean(-1)*F).sum()/144
        rows.append(dict(groups=m[out['codes']],correct=b['same'](m,truth[h]),closure=closure))
        def update(T,x,y,sign):
            T[0][np.ix_(x,x)]+=sign;T[1][np.ix_(x,x)]+=sign*(y[:,None]!=y[None,:])
        update(A,x,y,1);update(B,x,y,1);history.append((x,y))
        if len(history)>32:update(A,*history.pop(0),-1)
    ids=np.array([0,63,127,128,135,159,191,255,256,263,287,383])
    out.update(goals=g[:,ids].T,family=family[ids],support=support[ids],labels=labels[ids],trace=rows,ids=ids)
    for k,reward in predictions.items():
        reg,q,opt=a['plan'](P,freq,true,np.repeat(g,6,axis=0),reward)
        err=((freq[::6]@reward-g).T[np.arange(N)[:,None],held]**2).mean(1)
        out['models'][k]=dict(regret=reg.mean(),stock=reg[64:128].mean(),station=reg[192:256].mean(),back=reg[320:].mean(),error=err.mean(),curve=reg.reshape(24,16).mean(1),reward=reward[:,ids].T,q=q[:,:,ids].transpose(2,0,1))
    out['optimal']=opt[::6,:,ids].transpose(2,0,1)
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(9700,9720)],default=lambda x:x.tolist(),allow_nan=False))
