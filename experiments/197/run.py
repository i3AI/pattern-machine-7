from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
a=runpy.run_path(str(here.parent/'193/run.py'));b=a['a']['b']
def refine(P,m):
    while True:
        y=P@np.eye(m.max()+1)[m]
        d=np.abs(y[:,None]-y[None,:]).sum(-1).max(-1)/2
        d[m[:,None]!=m[None,:]]=1
        g=b['cluster'](d)
        if g.max()==m.max():return g
        m=g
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
    A=np.zeros((2,n,n),int);B=A.copy();history=[];rows=[]
    for i,(x,y,h) in enumerate(zip(codes,labels,family)):
        def agree(T):return (T[0]>=3)&(T[1]==0)
        links=agree(A);m=b['cluster']((~links).astype(float));life=b['cluster']((~agree(B)).astype(float))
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
    tasks={};results={};G=np.repeat(g,6,axis=0)
    for i,h in enumerate(family):
        for prefix,m in [('',rows[i]['groups'][inv])]:
            ref=refine(P,m)
            if not prefix:rows[i]['ref']=ref[out['codes']]
            reward=a['fit'](m[codes[i:i+1]],labels[i:i+1],m.max()+1)[0][m,0]
            match=all(np.ptp(reward[up==j])==0 for j in np.unique(up))
            choice=up if match else np.arange(n)
            rows[i]['useStock']=match
            for k,rm,pm in [('shared',m,m),('split',m,ref),('select',m,choice),('stock',m,up),('detail',m,np.arange(n))]:
                key=prefix+k
                if key not in results:results[key]=dict(reg=np.zeros(N),actions=np.zeros(N),closure=np.zeros(N),reward=np.zeros((N,n)),q=np.zeros((N,n,2)))
                tasks.setdefault((key,tuple(rm),tuple(pm)),[]).append(i)
    tables={}
    for (k,rm,pm),ii in tasks.items():
        rm=np.array(rm);pm=np.array(pm);D=results[k]
        H=np.eye(pm.max()+1)[pm];W=H.T/H.sum(0)[:,None];F=freq@H
        cache=tables.setdefault(k,{})
        key=tuple((pm[:,None]==pm[None,:]).argmax(1))
        if key not in cache:cache[key]=(pm,np.stack([W@t@H for t in P.transpose(1,0,2)],1))
        orig,table=cache[key];idx=orig[np.unique(pm,return_index=True)[1]]
        T=table[idx][:,:,idx]
        y=true@F;avg=np.einsum('ij,jab->iab',F.T/F.sum(0)[:,None],y)
        D['closure'][ii]=(np.abs(y[:,None]-avg[None,:]).sum(-1).mean(-1)*F).sum()/144
        reward=a['fit'](rm[codes[ii]],labels[ii],rm.max()+1)[0][rm]
        reg,q,opt=a['plan'](T,F,true,G[:,ii],W@reward)
        D['reg'][ii]=reg;D['actions'][ii]=12*len(T);D['reward'][ii]=(H@W@reward).T;D['q'][ii]=q[pm].transpose(2,0,1)
    for k,D in results.items():
        v=D['reg'];out['models'][k]=dict(builds=len(tables[k]),uncached=N,actions=D['actions'].mean(),regret=v.mean(),stock=v[64:128].mean(),station=v[192:256].mean(),back=v[320:].mean(),cost=D['actions'][320:].mean(),stationCost=D['actions'][192:256].mean(),closure=D['closure'][192:256].mean(),reward=D['reward'][ids],q=D['q'][ids])
    out['optimal']=a['plan'](P,freq,true,G[:,ids],fine[:,ids])[2][::6].transpose(2,0,1)
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(9900,9920)],default=lambda x:x.tolist(),allow_nan=False))
