"""Recompute predictive groups with interleaved cumulative evidence."""
from pathlib import Path
import importlib.util,json
import numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('grouping',here.parent/'017/run.py')
prev=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prev)
group,norm,quality=prev.group,prev.norm,prev.quality

def hierarchy(a,b):
    first=group(norm(a))
    projection=np.eye(max(first)+1)[first]
    upper=norm(projection.T@b@projection)
    return first,group(upper)[first],upper,projection

def run(seed):
    rng=np.random.default_rng(seed)
    pictures=rng.choice(65536,64,replace=False)
    ids=rng.permutation(64).reshape(16,4)
    place=np.argsort(ids.flatten())//4
    slot=rng.permutation(4)
    train=ids.reshape(4,4,4)[:,slot[:2]].flatten()
    test=ids.reshape(4,4,4)[:,slot[2:]].flatten()
    assert not set(place[test])&set(place[train])
    lamps=rng.permutation(4)
    episodes=[]
    for t in range(48):
        acts=rng.permutation(np.repeat([0,1,2],[32,32,16]))
        x=rng.integers(64,size=80)
        x[acts==2]=rng.choice(train,16)
        episodes.append((acts,x,rng.integers(4,size=80)))
    moving=rng.permutation(4)[:2]
    def stream(change):
        a,b=[np.zeros((64,64)) for _ in range(2)]
        c=np.zeros((64,4))
        rounds=[]
        old=np.eye(64)
        carried=np.zeros((64,64))
        dropped=carried.copy()
        cache=[]
        older=carried.copy()
        rounds=[]
        old=np.eye(64)
        carried=np.zeros((64,64))
        dropped=carried.copy()
        cache=[]
        older=carried.copy()
        previous=np.eye(16)[place]
        for t,(acts,x,pick) in enumerate(episodes):
            layout=ids.reshape(4,4,4).copy()
            if change and t>=24:
                for s in moving:layout[:,: ,s]=np.roll(layout[:,:,s],1,0)
            now=layout.reshape(16,4)
            current=np.argsort(now.flatten())//4
            assert not set(current[train])&set(current[test])
            reg=np.argsort(layout.flatten())//16
            assert all((reg[test]==k).sum()==8 and (reg[train]==k).sum()==8 for k in range(4))
            first,code,upper,P=hierarchy(a,b)
            overlap=old.T@P
            transport=norm(overlap)
            keep=((overlap==old.sum(0)[:,None])&(overlap==P.sum(0)[None,:])).astype(float)
            prior=carried.sum()
            carried=transport.T@carried@transport
            assert np.isclose(prior,carried.sum())
            dropped=keep.T@dropped@keep
            older=transport.T@older@transport
            if len(cache)>8:
                u,v=cache.pop(0)
                np.add.at(older,(first[u],first[v]),.90**8)
            recent=np.zeros_like(older)
            for age,(u,v) in enumerate(reversed(cache)):
                np.add.at(recent,(first[u],first[v]),.90**age)
            delayed=recent+older
            assert np.isclose(delayed.sum(),carried.sum())
            old=P
            flat=norm(norm(b)@norm(a))
            codes=dict(revise=code,carry=group(norm(carried))[first],drop=group(norm(dropped))[first],
                       flat=group(flat),first=first,ideal=reg,
                       recent=group(norm(recent))[first],delayed=group(norm(delayed))[first])
            truth=lamps[reg[test]]
            scores={}
            demo=test[::4]
            for k,z in codes.items():
                totals=np.full((max(z)+1,4),.5)
                np.add.at(totals,z,c)
                q=norm(totals[z[test]])
                scores[k]=dict(**quality(z,reg),acc=(q.argmax(1)==truth).mean(),
                    error=1-q[np.arange(len(q)),truth].mean(),keys=z[demo].tolist(),output=q[::4].tolist())
            bt=np.array([((reg==(reg[i]+1)%4)&(np.argsort(now.flatten())%4==current[i]%4))/4 for i in demo])
            at=(current[None,:]==(current[:,None]+1)%16)/4
            rounds.append(dict(scores=scores,lower=quality(first,current),recent=norm(recent)[first[demo]].tolist(),
                delayed=norm(delayed)[first[demo]].tolist(),cells=int(carried.size),retained=float(dropped.sum()/prior) if prior else 1.,
                carry=norm(carried)[first[demo]].tolist(),drop=norm(dropped)[first[demo]].tolist(),actual=truth[::4].tolist(),a=norm(a)[demo].tolist(),
                atrue=at[demo].tolist(),b=norm(b)[demo].tolist(),btrue=bt.tolist(),
                upper=upper[first[demo]].tolist(),upperTrue=(bt@P).tolist(),flat=flat[demo].tolist(),flatTrue=(bt@at).tolist()))
            record=rounds[-1]
            for key in list(record):
                if key not in ('scores','cells','retained','lower'):
                    if seed>=503:del record[key]
                    else:record[key]=record[key][:2]
            for score in scores.values():
                for key in ['keys','output']:
                    if seed>=503:del score[key]
                    else:score[key]=score[key][:2]
            carried*=.90
            dropped*=.90
            older*=.90
            raw=[]
            a*=.90
            b*=.90
            c*=.90
            for action,i,j in zip(acts,x,pick):
                if action==0:
                    dest=now[(current[i]+1)%16,j]
                    a[i,dest]+=1
                elif action==1:
                    dest=layout[(reg[i]+1)%4,j,current[i]%4]
                    b[i,dest]+=1
                    raw.append((i,dest))
                    carried[first[i],first[dest]]+=1
                    dropped[first[i],first[dest]]+=1
                else:c[i,lamps[reg[i]]]+=1
            cache.append(tuple(np.array(raw).T))
        summary={k:dict(early=np.mean([r['scores'][k]['error'] for r in rounds[:16]]),late=np.mean([r['scores'][k]['acc'] for r in rounds[-8:]]),
                     error=np.mean([r['scores'][k]['error'] for r in rounds[24:]])) for k in codes}
        return dict(rounds=rounds,summary=summary)
    return dict(seed=seed,images=[f'{v:016b}' for v in pictures],test=test[::4].tolist(),change=stream(True),stable=stream(False))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(500,520)],separators=(',',':'))+'\n')
