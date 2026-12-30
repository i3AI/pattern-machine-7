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
        return f,dict(meet=meet(dirs[:,1:]),gate=gates),a.reshape(-1,2,363),prob
    from itertools import combinations
    def templates(a):
        dirs=np.stack([a[:,:,0,2]>a[:,:,0,0],a[:,:,1,3]>a[:,:,1,1]],2)
        code=dirs[:,0]*2+dirs[:,1]
        return code[:,::-1]
    _,both,_,fc=motion(seen[r.integers(len(seen),size=1024)],0)
    _,truth,frames,lower=motion(np.tile(held,(16,1)),.3)
    skill=templates(fc);probe=templates(lower)
    def choose(p):return np.where(p.max(-1)>.5,p.argmax(-1),2)
    target=choose(np.stack([truth['meet'],truth['gate']]))
    different=target[0]!=target[1]
    assert different.sum()>=32
    actions=r.integers(2,size=1024);initial=int(r.integers(2));switch=r.random(1024)<.25
    flips=r.random(1024)<.15
    rates=np.array(list(product(np.arange(5)/4,repeat=2)))
    out=dict(seed=seed,frames=frames[:4].tolist(),lower=lower[:4].tolist(),targets=target[:,:4].tolist(),different=int(different.sum()),codes=probe[:4].tolist())
    correct=np.tile(np.array([0,0,1,0,0,1,0,0],float),(2,1))
    idx=np.arange(2)
    def lookup(tab):
        return np.stack([tab[h].reshape(4,2)[probe[:,h]] for h in idx])
    for case,true in [('event',[0.,1.]),('failure',[1.,0.]),('random',[.25,.25])]:
        state=initial;stats={};examples=[]
        tables=np.full((25,2,8),.5);weights={k:np.full((25,2),.02) for k in ['learned','known']}
        tagged=np.full((2,8),.5);pool=np.full((16,2),.5)
        for i,j in enumerate(actions):
            pos=2*skill[i]+j;raw=int(4*skill[i,0]+skill[i,1])
            y=int(both[['meet','gate'][state]][i,j]);report=y^int(flips[i])
            if i>=512:
                example=dict(time=i,codes=skill[i].tolist(),action=int(j),state=state,outcome=y,report=report,models={})
                for k in ['learned','known','pooled','tagged']:
                    if k=='pooled':
                        p=pool[4*probe[:,0]+probe[:,1]];value=pool[raw,j];w=None
                    else:
                        if k=='tagged':tab=tagged;mass=np.eye(2)[state]
                        else:
                            mass=weights[k].sum(0)
                            tab=correct if k=='known' else (weights[k][:,:,None]*tables).sum(0)/np.maximum(mass[:,None],1e-100)
                        p=np.einsum('i,ijk->jk',mass,lookup(tab));value=mass@tab[idx,pos];w=float(mass[0])
                    c=choose(p);ok=c==target[state]
                    stats.setdefault(k,[]).append([(value-y)**2,ok.mean(),ok[different].mean()])
                    if i<520:example['models'][k]=dict(weight=w,value=value,outputs=p[:4].tolist(),choice=c[:4].tolist())
                if i<520:examples.append(example)
            no,yes=(.15,.85) if report else (.85,.15)
            for k,W in weights.items():
                prior=tables[:,idx,pos] if k=='learned' else correct[idx,pos][None]
                failure=W*(1-prior)*no;success=W*prior*yes
                if k=='learned':
                    other=(failure+success)[:,::-1]
                    denom=(failure+success+other)
                    tables[:,idx,pos]=np.divide(success+other*prior,denom,out=prior.copy(),where=denom>1e-200)
                q0=rates[:,0,None];q1=rates[:,1,None]
                change=failure*q0+success*q1
                stay=failure*(1-q0)+success*(1-q1)
                w=stay+change[:,::-1];weights[k]=w/w.sum()
            for tab,u,v in [(tagged,state,pos[state]),(pool,raw,j)]:
                a=tab[u,v];tab[u,v]=a*yes/(a*yes+(1-a)*no)
            state^=int(switch[i]) if case=='random' else int(true[y])
        w=weights['learned'].sum(1);estimate=np.einsum('r,rij->ij',w,tables)
        assert np.allclose(w.sum(),1) and np.all((estimate>=-1e-10)&(estimate<=1+1e-10))
        out[case]=dict(entries=estimate.tolist(),tagged=tagged.tolist(),mae=abs(estimate-correct).mean(),estimates=(w@rates).tolist(),examples=examples,models={k:dict(zip(['error','success','different'],np.mean(v,0))) for k,v in stats.items()})
    return out
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(2320,2340)]))
