from run import *
from pm7.integrated.r527.replay import training,encode
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-7)
rows=json.loads((here/'results.json').read_text())
for r in rows:
    k=r['seed'];bank,practice,scenes=world(k)
    check(bank,r['bank'])
    labels=np.array(base.meta['labels'][k]);assert max(labels[:48])<5<=min(labels[48:80])
    pairs=list(training(practice,bank,k))
    assert len(pairs)==456
    for method in range(2):
        x,y=zip(*(item[method] for item in pairs))
        W=np.linalg.lstsq(np.vstack([*x,np.eye(21)]),np.r_[np.concatenate(y),np.zeros(21)],rcond=None)[0]
        check(W,r['weights'][method])
    del pairs,x,y
    for j,(y,obs,a,mask) in enumerate(scenes):
        check(obs[:,:,: ,:][:,:,~mask],y[:,:,~mask])
        check(obs[:,a:a+4,mask],0);check(obs[:,a+4:],y[:,a+4:]);check(obs[:,:a],y[:,:a])
        for m in range(2):
            L=[]
            for t in a+np.array([1,2,3,-2,6]):
                v=obs[m,t-4:t+1]
                p,z,q=predict(v,bank,np.array(r['weights']),y[m,t+1])
                if j==0:
                    check(p[:-1],predict(v,bank,np.array(r['weights']),1-y[m,t+1])[0][:-1])
                for b,dir in enumerate(directions):
                    check(q[:,b].reshape(28,28),np.roll(v[0],5*dir,axis=(0,1)))
                loss=(p-y[m,t+1])**2
                L.append(np.stack([loss[:,mask].mean((1,2)),loss[:,~mask].mean((1,2)),loss.mean((1,2))]))
            check(r['scenes'][j][m],[np.mean(L[:2],0)[0],L[2][0],np.mean(L[:3],0)[1],np.mean(L[3:],0)[2]])
    a=np.mean(r['scenes'],0);check(r['cost'],np.vstack([*a,a.mean(0)]))
    for e in r['samples']:
        y,obs,_,_=scenes[e['scene']];m=e['turned'];t=e['t'];i=e['pixel']
        v=obs[m,t-4:t+1];check(e['history'],v);check(e['target'],y[m,t+1])
        p,z,q=predict(v,bank,np.array(r['weights']),y[m,t+1])
        check(e['out'],p);check(e['z'],z[i]);check(e['alternatives'],q[i]);check(e['cost'],((p-y[m,t+1])**2).mean((1,2)))
        test=np.zeros(21);u,b=divmod(i,28)
        for dx,dy in directions:
            def patch(l,h):
                return v[l][np.ix_((u+np.arange(-3,4)-h*dx)%28,(b+np.arange(-3,4)-h*dy)%28)]
            A,B,C=patch(0,5),patch(4,1),patch(3,2);a=A.sum();s=B.sum()
            overlap=np.minimum(A,B).sum()
            g=np.array([1,overlap/(a+.01),overlap/(s+.01),2*np.minimum(B,C).sum()/(s+C.sum()+.01),s/49,max(0,a-s)/49])
            test+=max(0,A[3,3]-p[2,u,b])*np.outer(g,g)[np.triu_indices(6)]
        check(test,z[i])
s=json.loads((here/'estimates.json').read_text());idx=np.random.default_rng([527,2]).integers(0,12,(50000,12))
c=np.array([r['cost'] for r in rows]);check(s['cost'],c.mean(0))
for i,j in np.ndindex(12,6):
    v=c[:,i,j];a=v-c[:,i,0]
    for key in ['absolute','effects']:
        if key=='effects' and min(v)==0:assert s[key][i][j] is None;continue
        d=a if key=='absolute' else 100*a/v
        check(s[key][i][j],[d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),sum(d>0),min(d),d.argmin()])
print('verified disjoint training, direct fits, candidate alignment, measured outputs and intervals')
