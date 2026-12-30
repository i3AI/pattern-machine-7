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
    cmd=np.repeat([0,1],96)
    train,t,_,_=motion(np.tile(seen,(16,1)),0)
    scenes,both,_,_=motion(seen[r.integers(len(seen),size=1024)],0)
    f,truth,frames,lower=motion(np.tile(held,(16,1)),.3)
    def skills(inputs):
        return np.stack([np.stack([near(inputs[k],train[k][cmd==j])@t[g][cmd==j,j] for j in range(2)],1) for k,g in [('turns','meet'),('straight','gate')]])
    skill=skills(scenes);probe=skills(f)
    def choose(p):return np.where(p.max(-1)>.5,p.argmax(-1),2)
    gold=np.stack([truth['meet'],truth['gate']]);target=choose(gold)
    different=target[0]!=target[1]
    assert different.sum()>=32
    actions=r.integers(2,size=1024);initial=int(r.integers(2));switch=r.random(1024)<.25
    out=dict(seed=seed,frames=frames[:4].tolist(),lower=lower[:4].tolist(),probe=probe[:,:4].tolist(),targets=target[:,:4].tolist(),different=int(different.sum()))
    for case,rates in [('event',[0.,1.]),('failure',[1.,0.]),('random',[.25,.25])]:
        counts=np.full((2,2),.5);belief=dict(learned=.5,pooled=.5,known=.5)
        state=initial;hist=[];saved=[];loss=np.zeros(8);stats={};examples=[]
        for i,j in enumerate(actions):
            pair=skill[:,i,j]
            if i>=8:
                window=np.array(hist[-8:])
                sign=window[:,0];results=window[:,1]
                features=dict(compact=window[:,:2].ravel(),detailed=window[:,1:].ravel(),results=results)
                lag=(sign[::-1]+1)/2
                rule=.5
                for e,y in zip(sign,results):
                    if e:rule=(e+1)/2
                    if y:rule=1-rule
                weights=dict(**belief,rule=rule,oracle=float(state==0))
                for k in ["compact","detailed"]:
                    v=features[k]
                    weights[k]=float((near(v[None],np.stack([u[k] for u,a in saved]))@np.array([a for u,a in saved]))[0]) if saved else .5
            y=int(both[['meet','gate'][state]][i,j])
            e=int(pair[0]>.5)-int(pair[1]>.5)
            e*=2*y-1
            if i>=512:
                example=dict(time=i,counts=counts.tolist(),history=window.astype(int).tolist(),pair=pair.tolist(),action=int(j),state=state,outcome=y,models={})
                for k,w in weights.items():
                    p=w*probe[0]+(1-w)*probe[1];c=choose(p);correct=c==target[state]
                    value=w*pair[0]+(1-w)*pair[1]
                    stats.setdefault(k,[]).append([(value-y)**2,correct.mean(),correct[different].mean(),(w-(state==0))**2])
                    if i<520:example['models'][k]=dict(weight=w,value=value,outputs=p[:4].tolist(),choice=c[:4].tolist())
                if i<520:examples.append(example)
            if i>=8 and e:
                label=(e+1)/2;loss+=(lag-label)**2
                saved.append((features,label));saved=saved[-256:]
            if e and hist and hist[-1][0]:
                counts[hist[-1][1],int(e!=hist[-1][0])]+=1
            for k,q in [('learned',counts[y,1]/counts[y].sum()),('pooled',counts[:,1].sum()/counts.sum()),('known',rates[y])]:
                b=(1+e)/2 if e else belief[k]
                belief[k]=b*(1-q)+(1-b)*q
            hist.append([e,y,int(pair[0]>.5),int(pair[1]>.5)])
            state^=int(switch[i]) if case=='random' else int(rates[y])
        out[case]=dict(counts=counts.tolist(),estimates=(counts[:,1]/counts.sum(1)).tolist(),examples=examples,models={k:dict(zip(['error','success','different','state'],np.mean(v,0))) for k,v in stats.items()})
    return out
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(2260,2280)]))
