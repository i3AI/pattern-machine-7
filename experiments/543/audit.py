from run import *
def check(x,y):np.testing.assert_allclose(x,y,atol=1e-9)
rows=json.loads((here/'results.json').read_text());old=json.loads((here.parent/'541/results.json').read_text())
for r,o in zip(rows,old):
    _,args=prev.inputs(r['seed'],r['d']);M,E,bg,q=args[:4]
    for case,c in enumerate(r['cases']):
        flip=np.array(c['reverse']);assert (flip<0).sum()==[8,4,0][case]
        actions=np.array(c['actions']);hits=np.array(c['hits'])
        check(actions[:193],r['cases'][0]['actions'][:193]);check(hits[:192],r['cases'][0]['hits'][:192])
        if case==0:
            check(actions[:,1],np.array(o['acts'])[:,0]);check(hits[:,1],np.array(o['hits'])[:,0])
        ex={e['t']:e for e in c['examples']}
        loss=np.column_stack([(hits-.04)**2,np.full(384,.0016)])
        for j in range(4):
            state=np.zeros(784);z=state.copy();L=M.copy()
            a=(M*M).sum(1);stats=np.stack([np.r_[a.mean(),a]]*2);err=0.;seen=set();first=[]
            for t,u in enumerate(actions[:,j]):
                i=u%8;s=1 if u<8 else -1
                if t>=192 and i not in seen:
                    seen.add(i)
                    if t>192:first.append(t)
                w=np.clip(stats[0]/np.maximum(1e-12,stats[1]),-1,1)
                assert abs(c['gains'][t][j]-w[0])<1e-9
                source=int(err<0) if j==0 else j-1
                assert source==c['sources'][t][j]
                U=[L,w[0]*M,w[1:,None]*M][source]
                pred=np.vstack([U,-U])+.8*z
                cost=abs(pred@q[t]-.04)
                assert cost[u]-cost.min()<1e-9
                state=.8*state+s*(1 if t<192 else flip[i])*E[i]
                assert abs(hits[t,j]-state@q[t])<1e-9
                obs=state+bg[t,1]
                if t in ex:
                    e=ex[t];check(np.ravel(e['goal']),q[t]);check(np.ravel(e['reference']),bg[t,0])
                    for name,v in dict(previous=z,prediction=pred[u],actual=state,display=obs).items():check(np.ravel(e[name][j]),v)
                delta=s*(obs-bg[t,0]-.8*z);z=obs-bg[t,0]
                err=.8*err+np.mean((w[0]*M[i]-delta)**2)-np.mean((L[i]-delta)**2)
                stats[:,[0,i+1]]=.8*stats[:,[0,i+1]]+np.array([[M[i]@delta],[a[i]]])
                L[i]=.8*L[i]+.2*delta
            assert first==c['first'][j] and first
            check(loss[first,j].mean(),c['cost'][4][j])
        check(c['cost'][:4],[a.mean(0) for a in (loss[192:208],loss[192:],loss[288:],loss[:192])])
s=json.loads((here/'estimates.json').read_text());idx=np.random.default_rng([543,2]).integers(0,12,(50000,12))
for i in range(30):
    x=np.array([r['cases'][i%15//5]['cost'][i%5] for r in rows[12*(i//15):12*(i//15+1)]])
    check(s['cost'][i],x.mean(0))
    for m,j in enumerate([0,2]):
        for n,a in enumerate(x.T):
            v=a-x[:,j];check(s['effects'][i][m][n],[v.mean(),*np.percentile(v[idx].mean(1),[2.5,97.5]),sum(v>0),min(v),v.argmin()])
print('verified 541 anchors, replayed decisions, change visibility, estimates and intervals')
