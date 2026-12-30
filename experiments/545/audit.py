from run import *
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-9)
rows=json.loads((here/'results.json').read_text())
anchors=json.loads((here.parent/'544/results.json').read_text())
for r,base in zip(rows,anchors):
    args,peers,flips=inputs(r['seed'],r['d'])
    T,state,estimate,E,bg,q=args
    check(T,np.array(base['T']).reshape(8,-1));check(peers[0],base['partner']);check(peers[3],base['truth'])
    check(flips[:,::128],1);check(flips[2],1);check(flips[0],flips[0][:,peers[3]])
    check(flips[1].reshape(6,64,8)[1::2],-flips[1][:,peers[3]].reshape(6,64,8)[1::2])
    for f,c in zip(flips,r['cases']):
        check(c['flip'],f[::64])
        actions=np.array(c['actions']);hits=np.array(c['hits'])
        check(actions[:65],r['cases'][0]['actions'][:65]);check(hits[:64],r['cases'][0]['hits'][:64])
        ex={e['t']:e for e in c['examples']}
        for j,peer in enumerate(peers):
            x=state;z=estimate;w=np.ones(8);B=T.copy()
            for t,u in enumerate(actions[:,j]):
                if j<4:B=T*w[:,None]
                options=.8*z+np.vstack([B,-B])
                loss=(options@q[t]-.04)**2
                assert loss[u]<=loss.min()+1e-10
                i=u%8;sgn=1 if u<8 else -1
                x=.8*x+sgn*f[t,i]*E[i]
                assert abs(x@q[t]-hits[t,j])<1e-9
                display=x+bg[t,1]
                if t in ex:
                    e=ex[t];check(np.ravel(e['reference']),bg[t,0]);check(np.ravel(e['goal']),q[t])
                    if j<4:check(w,e['gain'][j])
                    for key,v in dict(actual=x,previous=z,prediction=options[u],display=display).items():check(np.ravel(e[key][j]),v)
                new=display-bg[t,0];delta=sgn*(new-.8*z);z=new
                if j==4:B[i]=.8*B[i]+.2*delta
                else:
                    a=np.clip(np.sum(delta*T[i])/np.sum(T[i]**2),-1,1)
                    for m in range(8):
                        if m==i or (peer is not None and peer[m]==i):w[m]=(a+w[m])/2
        for i,idx in enumerate([range(384),[t for t in range(384) if t//64 in (1,3,5)],[t for t in range(64,384) if t%64<8],[t for t in range(384) if t%64>=32],[t for t in range(384) if t//64 in (2,4)]]):
            check(c['cost'][i],np.r_[((hits[idx]-.04)**2).mean(0),.0016])
            check(c['coverage'][i],[len(set(a%8)) for a in actions[idx].T])
s=json.loads((here/'estimates.json').read_text())
idx=np.random.default_rng([545,2]).integers(0,12,(50000,12))
for i in range(30):
    group=[r['cases'][i%15//5] for r in rows[12*(i//15):12*(i//15+1)]]
    x=np.array([c['cost'][i%5] for c in group]);check(s['cost'][i],x.mean(0))
    check(s['coverage'][i],np.mean([c['coverage'][i%5] for c in group],0))
    for m,j in enumerate([0,3]):
        for n,a in enumerate(x.T):
            v=a-x[:,j];check(s['effects'][i][m][n],[v.mean(),*np.quantile(v[idx].mean(1),[.025,.975]),sum(v>0),min(v),v.argmin()])
print('verified learned peers, switch schedule, greedy decisions, state transitions, probes, estimates')

