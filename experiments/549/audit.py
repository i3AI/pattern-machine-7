from run import *
rows=json.loads((here/'results.json').read_text())
s=json.loads((here/'estimates.json').read_text())
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-10,rtol=1e-9)
for key,v in estimate(rows).items():
    for a,b in zip(v,s[key]):check(a,b)
for r in rows:
    B,w,last,q,start,E,noise=inputs(r['seed'],r['d'])
    a=np.array(r['acts'])
    states=[];y=start
    for t in range(len(q)):
        y=.8*y+np.vstack([keys[a[t,:6]]@E,np.zeros(784)])
        states.append(y)
    states=np.array(states)
    hits=np.einsum('tnp,tp->tn',states,q);check(hits,r['hits'])
    obs=(states+noise[:,None])[:,:,m]
    # Independent signed normal equations. No data for the blind model.
    for j,b in enumerate([0,1,2,4,0,None]):
        H=B[b] if b is not None else None
        L=H[:,m] if b is not None else None
        G=np.ones(8);D=1.1*(w@H.T if b is not None else w[:,m])
        z=last@H.T if b is not None else last[m]
        for t,g in enumerate(q):
            Q=H@g if b is not None else 4*g[m]
            base=.8*z
            M=D/(G[:,None]+.1)
            potential=base@Q+keys@(M@Q)
            u=a[t,j]
            assert np.argmin((potential-.04)**2)==u
            z=base+keys[u]@M
            for e in r['samples']:
                if e['t']==t:
                    check(e['scores'][j],potential)
                    check(np.array(e['x'][j]).ravel()[m],obs[t,j])
                    check(np.array(e['target'][j]).ravel(),states[t,j])
                    v=np.array(e['out'][j]).ravel()
                    check(v if b is not None else v[m],z@H if b is not None else z)
            if b is None:z=obs[t,j]
            elif j!=4:z=np.linalg.solve(L@L.T+.05*np.eye(4),L@obs[t,j]+.05*z)
            G=.9*G+keys[u]**2
            D=.9*D+keys[u,:,None]*(z-base)
    forecasts=np.stack([e[0][:6] for e in track(B[:3],w,last,m,a[:,0],obs[:,0])])
    for e in r['samples']:check(np.array(e['readers']).reshape(6,-1),forecasts[e['t']])
    diff=(forecasts-states[:,0,None])[:,:,~m]
    v=[(diff**2).mean(2),np.einsum('ijk,ik->ij',diff,q[:,~m])**2]
    check(v,r['values'])
    for x,y in zip([z[p].mean(0) for p in [slice(None),slice(16),slice(96,None)] for z in [(hits-.04)**2,*v]],r['cost']):check(x,y)
print('All 27648 choices, masked r548 replay, physical trajectories, examples and paired estimates passed')

