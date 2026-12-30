from run import *
from pm7.integrated.r529.scale import unit
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-9)
rows=json.loads((here/'results.json').read_text())
before=json.loads((here.parent/'540/results.json').read_text())
for r,anchor in zip(rows,before):
    k,d=r['seed'],r['d'];prefix,args=inputs(k,d)
    init,E,bg,q,rand,explore,changes=args
    check(init,np.array(anchor['maps'][0]).reshape(8,-1))
    assert np.all(changes[:192]==1) and np.all(changes[192:]==-1)
    check(q[::8].sum(1),0);check(abs(q).sum(1),2)
    a=np.array(r['acts']);hit=np.array(r['hits'])
    assert np.all(a[:,5]==16) and np.all(a[:,4]==rand) and np.all(a[explore,3]==rand[explore])
    frames=[];ex={e['t']:e for e in r['examples']}
    for j in range(7):
        maps=init.copy() if j!=2 else np.zeros_like(init)
        state=np.zeros(784);est=state.copy()
        for t,u in enumerate(a[:,j]):
            effects=changes[t]*E
            base=.8*(state if j==6 else est)
            use=effects if j==6 else maps
            if j in [0,1,2,6] or (j==3 and not explore[t]):
                pred=(np.vstack([use,-use])+base)@q[t]
                assert abs(pred[u]-.04)<=min(abs(pred-.04))+1e-10
            sign=1 if u<8 else -1 if u<16 else 0
            forecast=base+sign*use[u%8] if j not in [4,5] else base
            state=.8*state+sign*effects[u%8]
            assert abs(hit[t,j]-state@q[t])<1e-9
            obs=bg[t,1]+state
            if t in ex:
                e=ex[t]
                for key,v in dict(previous=est,actual=state,display=obs,forecast=forecast).items():check(np.ravel(e[key][j]),v)
                check(np.ravel(e['goal']),q[t]);check(np.ravel(e['reference']),bg[t,0])
            est=obs-bg[t,0]
            if j in (0,2,3):maps[u%8]=.8*maps[u%8]+.2*sign*(est-base)
            if j==0:frames.append([obs-forecast,obs,bg[t,1]])
    loss=(hit-.04)**2
    for i,(l,h) in enumerate([(0,16),(96,192),(192,208),(288,384),(0,192),(192,384)]):
        check(loss[l:h].mean(0),r['cost'][i])
        check([len(np.unique(z[z<16]%8)) for z in a[l:h].T],r['coverage'][i])
    err=np.array(r['err']);ids=np.array([i for i in range(384) if i%12<11])
    for j in range(3):
        x=bg.copy();x[:,1]=np.array(frames)[:,j]
        full=np.concatenate([prefix,np.clip(x.reshape(-1,28,28),0,1)])
        p=np.array([f for f,_,_ in unit(full,1,1,k,0)])[961+2*ids]
        targets=bg[ids+1,0].reshape(-1,28,28)
        check(((p-targets)**2).mean((1,2)),err[:,j])
        for e in r['visual']:
            l=np.where(ids==e['t'])[0][0]
            check(e['x'][j],full[960+2*ids[l]:962+2*ids[l]])
            check(e['out'][j],p[l]);check(e['target'],targets[l]);check(e['cost'],err[l])
    for i in range(2):check(err.reshape(4,88,3)[i^k%2::2].mean((0,1)),r['cost'][6+i])
s=json.loads((here/'estimates.json').read_text());idx=np.random.default_rng([541,2]).integers(0,12,(50000,12))
for i in range(16):
    subset=rows[12*(i//8):12*(i//8+1)]
    x=np.array([r['cost'][i%8] for r in subset]);check(s['cost'][i],x.mean(0))
    check(s['coverage'][i//8],np.mean([r['coverage'] for r in subset],0))
    for j,a in enumerate(x.T):
        v=a-x[:,0];check(s['effects'][i][j],[v.mean(),*np.percentile(v[idx].mean(1),[2.5,97.5]),sum(v>0),min(v),v.argmin()])
print('verified prior maps, state trajectories, decisions, inputs, visual controls and intervals')
