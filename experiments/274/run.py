from pathlib import Path
import itertools, numpy as np,json
here=Path(__file__).resolve().parent
bits=((np.arange(16)[:,None]>>np.arange(4))&1).reshape(16,2,2)
combine=(((bits[:,None]@bits[None,:])>0).reshape(16,16,4)@(2**np.arange(4)))
def effect(x):
    v=x[...,0]
    for j in range(1,x.shape[-1]):v=combine[v,x[...,j]]
    return v
def labels(x):return np.unique(x,axis=0,return_index=True,return_inverse=True)[1:]
def halves(x):return x.reshape(len(x),-1,2)
def learn(s,probes,avg):
    reps=np.arange(16)[:,None];maps=[];rows=[];cost=0
    for ctx in probes:
        i,j=np.indices((len(reps),len(reps))).reshape(2,-1)
        pair=np.concatenate([reps[i],reps[j]],axis=1)
        l,r,a,b=ctx.T
        mid=effect(s[pair])
        response=bits[combine[combine[s[l],mid[:,None]],s[r]],a,b]
        first,g=labels(response.sum(1) if avg else response)
        maps.append(g.reshape(len(reps),-1));cost+=response.size
        reps=pair[first]
        rows.append(dict(groups=len(reps),map=maps[-1],pairs=pair,profiles=response))
    def encode(x,depth):
        for m in maps[:depth]:
            u=halves(x);x=m[u[...,0],u[...,1]]
        return x
    for depth,row in enumerate(rows,1):
        x=(np.arange(16**(2**depth))[:,None]//(16**np.arange(2**depth)))%16
        z=encode(x,depth).ravel();v=effect(s[x])
        cnt=np.bincount(z*16+v,minlength=row['groups']*16).reshape(-1,16)
        sq=(cnt**2).sum()
        row.update(wrong=int(((cnt.sum(1)**2).sum()-sq)//2),split=int(((cnt.sum(0)**2).sum()-sq)//2))
    f=effect(s[reps]);table=combine[f[:,None],f]
    def predict(x):
        u=encode(x,2)
        return table[u[:,0],u[:,1]]
    used=np.array([np.r_[l,r] for l in reps for r in reps])
    return predict,dict(cost=cost+4*table.size,final=table.size*4,levels=rows),used
def run(seed):
    rng=np.random.default_rng(seed);s=rng.permutation(16)
    ctx=[np.array(np.unravel_index(rng.choice(1024,128,replace=False),(16,16,2,2))).T for _ in range(2)]
    matched,m,U=learn(s,ctx,False);average,v,V=learn(s,ctx,True)
    excluded=set(map(tuple,np.vstack([U,V])))
    k=min(m['cost']//4,65536);idx=rng.choice(65536,k,replace=False)
    D=(idx[:,None]//(16**np.arange(4)))%16
    train=effect(s[D])
    # Enumerate Hamming shells, resolving ties by earliest training index.
    first=np.full(65536,k);first[idx]=np.arange(k);first=first.reshape((16,)*4)
    found=first.copy()
    for d in range(1,5):
        missing=found==k
        if not missing.any():break
        for axes in itertools.combinations(range(4),d):np.minimum(found,first.min(axis=axes,keepdims=True),out=found,where=missing)
    lookup=train[found.ravel()]
    def sample(size,positive):
        buf=[]
        while len(buf)<size:
            x=rng.integers(16,size=(size,8))
            if positive:x=x[effect(s[x])!=0]
            buf.extend(t for t in x if tuple(t) not in excluded)
        return np.array(buf[:size])
    out=dict(seed=seed,s=s,ctx=ctx,matched=m,average=v,directCost=k*4)
    for name,x in [('uniform',sample(8192,False)),('positive',sample(2048,True))]:
        y=effect(s[x]);target=bits[y];half=x.reshape(-1,2,4)@(16**np.arange(4))
        direct=effect(lookup[half])
        p=halves(x);pair=effect(combine[s[p[...,0]],s[p[...,1]]])
        assert np.array_equal(pair,y)
        rec=dict(rate=target.mean(),x=x[:8],target=target[:8],models={})
        for key,pred in [('matched',matched(x)),('average',average(x)),('direct',direct),('pairs',pair),('given',y)]:
            q=bits[pred];rec['models'][key]=dict(error=(q!=target).mean(),fp=q[target==0].mean(),fn=1-q[target==1].mean(),pred=q[:8])
        out[name]=rec
    a=out['positive']['models']
    out['exact']=all(t['wrong']==0 and t['split']==0 for t in m['levels'])
    out['passed']=bool(out['exact'] and max(out[t]['models']['matched']['error'] for t in ['positive','uniform'])<=.005 and a['average']['error']-a['matched']['error']>=.02)
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(17400,17420)],default=lambda x:x.tolist(),allow_nan=False))
