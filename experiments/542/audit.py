from run import *
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-9)
rows=json.loads((here/'results.json').read_text());old=json.loads((here.parent/'541/results.json').read_text())
for r,o in zip(rows,old):
    k=r['seed'];pre,args=prev.inputs(k,r['d']);init,E,bg,q,_,_,change=args
    ids=np.arange(384);keep=ids%12!=11
    actions=np.array(r['acts']);score=np.array(r['hits'])
    check(actions[:,1],np.array(o['acts'])[:,0]);check(actions[:,1],actions[:,3])
    check(score[:,1],np.array(o['hits'])[:,0]);check(score[:,1],score[:,3])
    check(np.array(r['vis'])[:,[1,3,4]],o['err'])
    samples={e['t']:e for e in r['examples']}
    if k==0 and r['d']==2:
        alt=list(args);alt[2]=bg[:20].copy();alt[2][16:,1]=1-alt[2][16:,1]
        h=list(runloop(k,pre,alt,True,True))
        check([u[0] for u in h[:17]],actions[:17,0])
        baseline=list(runloop(k,pre,[*args[:2],bg[:20],*args[3:]],True,True))
        for t in range(17):
            for m in range(1,4 if t==16 else 8):check(h[t][m],baseline[t][m])
    for j in range(5):
        frames=np.zeros((1728,28,28));frames[:960]=pre
        reader=unit(frames,1,1,k,0)
        for _ in range(960):next(reader)
        state=np.zeros(784);estimate=state.copy();M=init.copy()
        v=[];early=[];err=[]
        for t in ids:
            ref,movie=bg[t]
            frames[960+2*t]=ref.reshape(28,28)
            prior=next(reader)[0].flatten()
            early.append(np.mean((prior-movie)**2))
            if j==4:inp=movie
            else:
                u=actions[t,j];sgn=1 if u<8 else -1
                possibilities=np.vstack([M,-M])+.8*estimate
                deviations=np.abs(possibilities@q[t]-.04)
                assert deviations[u]<=deviations.min()+1e-10
                pred=possibilities[u]
                state=.8*state+sgn*E[u%8]*change[t]
                assert abs(state@q[t]-score[t,j])<1e-10
                seen=movie+state
                now=seen-(prior if j in [0,2] else ref)
                M[u%8]=.8*M[u%8]+.2*sgn*(now-.8*estimate)
                estimate=now
                err.append(np.mean((estimate-state)**2))
                inp=np.clip(seen-pred if j<2 else seen,0,1)
            frames[961+2*t]=inp.reshape(28,28)
            out=next(reader)[0].flatten()
            if keep[t]:v.append(np.mean((out-bg[t+1,0])**2))
            if t in samples:
                e=samples[t]
                for name,a in dict(goal=q[t],ref=ref,movie=movie,target=bg[t+1,0]).items():check(np.ravel(e[name]),a)
                if j==4:check(np.array(e['clean']).reshape(2,-1),[prior,out])
                else:
                    for name,a in dict(prior=prior,pred=pred,actual=state,display=seen,est=estimate,x=inp,out=out).items():check(np.ravel(e[name][j]),a)
        check(v,np.array(r['vis'])[:,j]);check(early,np.array(r['early'])[:,j])
        if j<4:check(err,np.array(r['error'])[:,j])
    for j,(a,b) in enumerate([(0,384),(0,16),(96,192),(192,208),(288,384),(192,384)]):
        check(((score[a:b]-.04)**2).mean(0),r['cost'][j])
    for i,key in enumerate(['vis','early','error']):
        for j in (0,1):
            check(np.array(r[key]).reshape(4,-1,len(r[key][0]))[j^k%2::2].mean((0,1)),r['cost'][6+2*i+j])
s=json.loads((here/'estimates.json').read_text());idx=np.random.default_rng([542,2]).integers(0,12,(50000,12))
for i in range(24):
    x=np.array([r['cost'][i%12] for r in rows[12*(i//12):12*(i//12+1)]])
    check(s['cost'][i],x.mean(0))
    for j,a in enumerate(x.T):
        v=a-x[:,0];check(s['effects'][i][j],[v.mean(),*np.percentile(v[idx].mean(1),[2.5,97.5]),sum(v>0),min(v),v.argmin()])
print('verified timing, counterfactual prefix, 541 anchors, action and sensory paths, samples, estimates')
