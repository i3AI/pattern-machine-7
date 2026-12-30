from run import *
R=prev.load(469)
assert [v['seed'] for v in R]==list(range(43200,43220))
counts=[];miss=[];other=[];first=[];later=[]
for z,r,v in zip(R,prev.load(463),prev.load(465)):
    seed=z['seed'];ch,_=prev.prefix(r,v);x,y,dur,paths=world(seed)
    assert np.array_equal(x,z['x']) and np.array_equal(y,z['y']) and np.array_equal(dur,z['dur'])
    starts=np.cumsum(dur)[:-1];bound=set(starts)
    examples={e['i']:e for e in z['examples']}
    P=np.array(z['pred']);flags=np.array(z['masses'])>.5
    miss.append((~flags[starts]).sum(0));other.append(flags.sum(0)-flags[starts].sum(0))
    for j in range(5):
        a=prev.Store(ch);anchor=None;events=[]
        U=np.eye(8)*8;V=np.zeros((8,8))
        for i,(q,t) in enumerate(zip(x,y)):
            w=np.linalg.solve(U,V)
            bank=np.stack(a.stored()) if j!=2 else np.empty((0,8,8))
            h=np.concatenate([w[None],np.zeros((1,8,8)),w@bank])
            prior=np.r_[51.,np.ones(len(h)-1)/(len(h)-1)]/52
            forecast=q@h
            assert np.max(abs(prior@forecast-P[i,j]))<1e-6
            var=.04+np.r_[q@np.linalg.solve(U,q),q@q/8,np.repeat(.02*(q@q),len(bank))]
            e=((forecast-t)**2).sum(1)
            l=np.log(prior)-4*np.log(var)-.5*e/var
            weights=np.exp(l-l.max());mass=1-weights[0]/weights.sum()
            assert abs(mass-z['masses'][i][j])<1e-6
            best=l.argmax()
            if best:
                U=np.eye(8)*(8 if best==1 else 50);V=U@h[best]
            U+=25*np.outer(q,q);V+=25*np.outer(q,t)
            if (i in bound if j==3 else mass>.5):anchor=w
            if anchor is not None and j not in (1,2):
                pair=q@anchor
                if j==4:pair=np.roll(pair,3)
                if a.add(pair,t) is not None:events.append(i)
                if j==0 and i in examples:assert np.allclose(pair,examples[i]['pair'])
        assert events==[e[0] for e in z['events'] if e[1]==j]
        if j!=2:assert np.allclose(a.stored(),z['banks'][j])
        for k,(u,t) in enumerate(paths):
            bank=np.array([a.zero,*a.stored()]) if j!=2 else a.zero[None]
            item=z['probes'][k];assert np.array_equal(u,item['u']) and np.array_equal(t,item['v'])
            for n in range(3,9):
                candidates=u[:,None,n-3:n-1]@bank
                idx=((candidates-u[:,None,n-2:n])**2).sum((2,3)).argmin(1)
                assert np.array_equal(idx,np.array(item['idx'][j])[:,n-3])
                out=np.einsum('bi,bij->bj',u[:,n-1],bank[idx])
                assert np.allclose(out,np.array(item['p'][j])[:,n-3])
            assert np.isclose(np.mean((np.array(item['p'][j])-t[:,3:])**2),z['level'][k][j])
    L=((P-y[:,None])**2).mean(2)
    for key,val in summarize(L,dur,np.array(z['level'])).items():assert np.allclose(z[key],val)
    first.append(L[starts]);later.append(np.stack([q[8:].mean(0) for q in np.split(L,starts)[1:]]))
    counts.append([sum(e[1]==j for e in z['events']) for j in range(5)])
    print(seed,np.where(~np.array(z['tests']))[0],counts[-1][0],np.round(np.array(z['means'])[:,0],3),flush=True)
for k in ['tests','passes','opportunity']:print(k,np.sum([z[k] for z in R],0))
for key in ['means','level']:
    m=np.array([z[key] for z in R]);print(key,m.mean(0).round(4),m.std(0).round(4))
print('miss',np.sum(miss,0),'other flags',np.sum(other,0),'admissions',np.sum(counts,0))
for a in [first,later,[z['early'] for z in R]]:
    print(np.array(a).reshape(20,4,8,5).mean((0,2)).round(4))
