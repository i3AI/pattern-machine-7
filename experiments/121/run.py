import numpy as np,json
from pathlib import Path
def near(x,y):
    d=(x*x).sum(1)[:,None]+(y*y).sum(1)-2*x@y.T
    k=min(12,len(y));edge=np.partition(d,k-1,axis=1)[:,k-1,None]
    w=(d<edge).astype(float);w+=(d==edge)*(k-w.sum(1,keepdims=True))/(d==edge).sum(1,keepdims=True)
    return w/k
def run(seed):
    r=np.random.default_rng(seed);step=np.array([-11,1,11,-1]);eye=np.eye(4)
    def episode(n,offset=0):
        v=r.integers(4,size=n);turn=r.choice([-1,1],n)
        loc=np.stack([60-step[v]-step[(v-turn)%4],60-step[v],np.full(n,60)],1)
        x=r.uniform(offset,offset+.3,(n,3,121)).round(4)
        np.put_along_axis(x,loc[:,:,None],1,axis=2)
        return x.reshape(n,-1),np.stack([v,(v+turn)%4,(v-turn)%4],1)
    x,y=episode(512);action=r.integers(3,size=len(x));label=eye[y[np.arange(len(x)),action]]
    def features(a,b):
        pred=np.stack([near(a,x[action==i])@label[action==i] for i in range(3)],1)
        assert np.allclose(pred.sum(2),1)
        return dict(repeat=pred.reshape(len(a),12),straight=pred[:,0],direct=a,last=a[:,-121:],ideal=eye[b].reshape(len(a),12))
    from itertools import product
    # History index encodes current vertical direction and direction after +.
    pairs=np.array(list(product(range(4),repeat=2)))
    splits=[]
    for choices in product(range(4),repeat=4):
        ids=[np.flatnonzero((pairs[:,0]%2)*2+pairs[:,1]%2==j)[c] for j,c in enumerate(choices)]
        rest=np.delete(pairs,ids,0)
        if sum((u if u in (1,2) else 0)!=(v if v in (1,2) else 0) for u,v in enumerate(choices))>=2 and all(len(set(rest[:,j]))==4 for j in range(2)):splits.append(ids)
    held=pairs[splits[r.integers(len(splits))]]
    seen=np.array([p for p in pairs if not (held==p).all(1).any()])
    assert len(seen)==12 and all(set(held[:,j])<=set(seen[:,j]) for j in range(2))
    def motion(ids,offset):
        h=ids.ravel();v=h//2*2;plus=h%2*2+1;minus=(plus+2)%4
        dirs=np.stack([v,plus,minus],1)
        loc=np.stack([60-step[v]-step[minus],60-step[v],np.full(len(v),60)],1)
        a=r.uniform(offset,offset+.3,(len(h),3,121)).round(4)
        np.put_along_axis(a,loc[:,:,None],1,axis=2)
        f=features(a.reshape(-1,363),dirs)
        peaks=a.argmax(2)
        prior=(np.diff(peaks,axis=1)[:,:,None]==step).argmax(2)
        f['track']=np.eye(4)[prior].reshape(len(h),8)
        physical=np.stack([(2*prior[:,1]-prior[:,0])%4,prior[:,0]],1)
        assert np.array_equal(physical,dirs[:,1:])
        f={k:m.reshape(len(ids),-1) for k,m in f.items() if k!='last'}
        def meet(d):
            end=np.array([0,4])[None,:,None]+2*step[d.reshape(-1,2,2)]
            return (end[:,0]==end[:,1]).astype(float)
        truth=meet(dirs[:,1:])
        assert np.all(truth.sum(1)<=1)
        prob=f['repeat'].reshape(-1,2,3,4)
        f['turns']=prob[:,:,1:].reshape(len(ids),16)
        f['plus']=prob[:,:,:2].reshape(len(ids),16)
        f['minus']=prob[:,:,[0,2]].reshape(len(ids),16)
        f['onlyPlus']=prob[:,:,1].reshape(len(ids),8)
        f['onlyMinus']=prob[:,:,2].reshape(len(ids),8)
        f={k:f[k] for k in ['straight','onlyPlus','onlyMinus','plus','minus','turns','repeat']}
        def meet(d):
            end=np.array([0,4])[None,:,None]+2*step[d.reshape(-1,2,2)]
            return (end[:,0]==end[:,1]).astype(float)
        vert=v.reshape(-1,2)
        gates=np.stack([(vert==[0,2]).all(1),(vert==[2,0]).all(1)],1).astype(float)
        return f,dict(meet=meet(dirs[:,1:]),gate=gates),a.reshape(-1,2,363),prob,dirs.reshape(-1,2,3)
    from itertools import combinations
    def templates(a):
        dirs=np.stack([a[:,:,0,2]>a[:,:,0,0],a[:,:,1,3]>a[:,:,1,1]],2)
        code=dirs[:,0]*2+dirs[:,1]
        return code[:,::-1]
    _,both,pixels,fc,actual=motion(seen[r.integers(len(seen),size=1024)],0)
    _,truth,frames,lower,actualTest=motion(np.tile(held,(16,1)),.3)
    def project(data,count):
        a=data[:256];x=data-a.mean(0);z=x[:256];pr=[]
        for j in range(count):
            v=np.cos(np.arange(x.shape[1])*(j+1)+.5)
            for iteration in range(60):
                v=z.T@(z@v)
                for prior in pr:v-=prior*(prior@v)
                v/=max(np.linalg.norm(v),1e-12)
            pr.append(v)
        y=x@np.stack(pr).T
        return y/np.maximum(y[:256].std(0),1e-12)
    xall=np.concatenate([pixels,frames]).reshape(-1,363)
    pall=np.concatenate([fc,lower]).reshape(-1,3,4)
    def coord(images):
        loc=images.reshape(-1,3,121).argmax(2)[:,:2]
        return np.column_stack([loc%11-5,loc//11-5])
    masks=(np.arange(16)[:,None]>>np.arange(4))&1
    def addresses(a):
        assert np.max(abs(a))<=1
        return (a+1)@(masks*3**np.arange(4)).T
    table=np.full((16,3,81,4),.25);logs=np.zeros(16);idx=np.arange(16)
    for address,j,observed in zip(addresses(coord(x)),action,y[np.arange(len(x)),action]):
        prior=table[idx,j,address]
        w=prior*np.where(np.arange(4)==observed,.85,.05)
        evidence=w.sum(1);logs+=np.log(evidence)
        table[idx,j,address]=w/evidence[:,None]
    weights=np.exp(logs-logs.max());weights/=weights.sum()
    pos=coord(xall)
    shared=np.stack([np.einsum('ijk,j->ik',table[idx,j,addresses(pos)],weights) for j in range(3)],1)
    assert np.allclose(shared.sum(2),1)
    reps=dict(shared=project(shared.reshape(-1,12),2)>0,flat=project(pos,2)>0,whole=project(pall.reshape(-1,12),2)>0,motion=np.column_stack([pos[:,1]-pos[:,0]<0,pos[:,3]<0]))
    truthdir=np.concatenate([actual,actualTest]).reshape(-1,3)
    gold=np.stack([truthdir[:,1]==3,truthdir[:,0]==2],1)
    diagnostics={};codes={}
    for k,m in reps.items():
        options=[m[:,order]^np.array(flip,dtype=bool) for order in [[0,1],[1,0]] for flip in product(range(2),repeat=2)]
        match=max(options,key=lambda v:(v[:256]==gold[:256]).mean())
        diagnostics[k]=dict(cal=float((match[:256]==gold[:256]).mean()),bright=float((match[2048:]==gold[2048:]).mean()))
        codes[k]=m.reshape(-1,2,2).transpose(0,2,1)@np.array([2,1])
    def choose(p):return np.where(p.max(-1)>.5,p.argmax(-1),2)
    target=choose(np.stack([truth['meet'],truth['gate']]))
    different=target[0]!=target[1]
    assert different.sum()>=32
    actions=r.integers(2,size=1024);initial=int(r.integers(2));switch=r.random(1024)<.25
    flips=r.random(1024)<.15
    rates=np.array(list(product(np.arange(5)/4,repeat=2)))
    out=dict(seed=seed,frames=frames[:4].tolist(),lower=lower[:4].tolist(),targets=target[:,:4].tolist(),different=int(different.sum()),diagnostics=diagnostics,weights=weights.tolist(),lowerShared=shared[2048:2056].reshape(4,2,3,4).tolist(),coords=pos[2048:2056].reshape(4,2,4).tolist(),direction={k:float((v[2048:].argmax(2)==truthdir[2048:]).mean()) for k,v in [("shared",shared),("whole",pall)]})
    subsets=np.array(list(combinations(range(4),2)))
    pairs=np.array(list(combinations(range(6),2)))
    def encode(c):
        bits=np.stack([c[:,0]//2,c[:,0]%2,c[:,1]//2,c[:,1]%2],1)
        return bits[:,subsets]@np.array([2,1])

    assigned=int(np.flatnonzero((pairs==[0,5]).all(1))[0])
    wrong=int(np.flatnonzero((pairs==[1,4]).all(1))[0])
    H=len(pairs);R=len(rates);u=np.arange(H)[:,None,None];v=np.arange(R)[None,:,None];h=np.arange(2)[None,None,:]
    out.update(pairs=pairs.tolist(),subsets=subsets.tolist(),assigned=assigned)
    for case,data in codes.items():
        true=[0.,1.];skill=data[:1024];probe=data[1024:]
        stream=encode(skill);test=encode(probe)
        state=initial;stats={};examples=[]
        tables=np.full((H,R,2,8),.5);W=np.full((H,R,2),1/(R*2));logs=np.zeros(H)
        def model():
            w=np.exp(logs-logs.max());return w/w.sum()
        for i,j in enumerate(actions):
            pos=2*stream[i,pairs][:,None,:]+j
            prior=tables[u,v,h,pos]
            y=int(both[['meet','gate'][state]][i,j]);report=y^int(flips[i])
            if i>=512:
                mass=model()
                example=dict(time=i,codes=skill[i].tolist(),action=int(j),state=state,outcome=y,report=report,models={},mass=mass.tolist())
                pred=(W*prior).sum((1,2))
                tab=(W[:,:,:,None]*tables).sum(1).reshape(H,2,4,2)
                p=tab[np.arange(H)[:,None,None],np.arange(2)[None,None,:],test[:,pairs].transpose(1,0,2)].sum(2)
                assert p.shape==(15,64,2)
                for k,m in [('learned',mass)]:
                    a=np.einsum('i,ijk->jk',m,p);value=m@pred
                    c=choose(a);ok=c==target[state]
                    stats.setdefault(k,[]).append([(value-y)**2,ok.mean(),ok[different].mean()])
                    if i<520:example['models'][k]=dict(value=value,outputs=a[:4].tolist(),choice=c[:4].tolist())
                if i<520:examples.append(example)
            no,yes=(.15,.85) if report else (.85,.15)
            failure=W*(1-prior)*no;success=W*prior*yes
            other=(failure+success)[:,:,::-1];denom=failure+success+other
            tables[u,v,h,pos]=np.divide(success+other*prior,denom,out=prior.copy(),where=denom>1e-200)
            q0=rates[None,:,0,None];q1=rates[None,:,1,None]
            change=failure*q0+success*q1
            w=failure*(1-q0)+success*(1-q1)+change[:,:,::-1]
            total=w.sum((1,2));logs+=np.log(total);W=w/total[:,None,None]
            state^=int(switch[i]) if case=='random' else int(true[y])
        mass=model();top=int(mass.argmax())
        estimate=np.einsum('r,rij->ij',W[top].sum(1),tables[top])
        assert np.allclose(W.sum((1,2)),1)
        out[case]=dict(codes=probe[:4].tolist(),entries=estimate.tolist(),mass=float(mass[assigned]),entropy=float(-mass@np.log2(np.maximum(1e-300,mass))),top=top,examples=examples,models={k:dict(zip(['error','success','different'],np.mean(a,0))) for k,a in stats.items()})
    return out
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(2380,2400)]))
