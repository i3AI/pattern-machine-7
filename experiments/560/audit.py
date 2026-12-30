from run import *
rows=json.loads((here/'results.json').read_text())
stats=json.loads((here/'estimates.json').read_text())
ref=json.loads((here.parent/'558/results.json').read_text())
act=json.loads((here.parent/'559/results.json').read_text())
def check(x,y):np.testing.assert_allclose(x,y,rtol=1e-8,atol=1e-9)
for key,v in estimate(rows).items():check(v,stats[key])
def ridge(X,Y):
    return np.linalg.lstsq(np.vstack([X,np.sqrt(1.1)*np.eye(X.shape[1])]),np.vstack([Y,np.zeros((X.shape[1],Y.shape[1]))]),rcond=None)[0]
for r,a,b in zip(rows,ref,act):
    k,d=r['seed'],r['d']
    Y,test,m,ports,roles=old.world(k,d)
    for j in (0,1):
        p=a['decisions'][2*j][0];u=1-j
        W=[np.array(w) for w in r['codes'][j]]
        B=pair(ports[p]);G=np.zeros((32,32));M=[]
        for i in range(2):
            ix=np.where(m[i]&(np.arange(1024)%64>0)&(np.arange(1024)%64!=63))[0]
            G+=B[ix].T@B[ix]
            for A in [small(pair(Y[i]))[ix],Y[i,ix+1]]:
                cov=B[ix].T@A@ridge(A,B[ix])
                M.append(cov/np.trace(cov)+.0001*np.eye(32))
        for mat,idx in [(np.linalg.inv(np.sum(np.linalg.inv(M),0)),0),(G,1),(np.sum(M,0),4)]:
            L=np.linalg.svd(mat)[0][:,:8]
            check(L@L.T,4*W[idx]@W[idx].T)
        A=np.where(m[u]&(np.arange(1024)%64>0))[0]
        C=np.where(m[j]&(np.arange(1024)%64>0)&(np.arange(1024)%64!=63))[0]
        assert not np.intersect1d(A,C).size
        src=small(pair(test[u]))[64:320];target=test[j,65:321]
        H=np.array(b['practice'][j]['model']);E,g=tasks(k,d,j)
        for i,w in enumerate(W+[None]):
            if w is not None:
                check(w.T@w,.25*np.eye(w.shape[1]))
                z=src@ridge(small(pair(Y[u]))[A],B[A]@w)
                P=z@ridge(B[C]@w,Y[j,C+1])
            else:P=np.zeros_like(target)
            check(np.mean((P-target)**2,1),np.array(r['values'][2*j])[:,i])
            state=actual=np.zeros(16);hits=[]
            for t,q in enumerate(g):
                proj=H@q
                scores=(P[t]+.8*state)@q+np.r_[proj,-proj]
                choice=abs(scores-.04).argmin()
                assert r['acts'][j][t][i]==choice
                state=.8*state+keys[choice]@H
                actual=.8*actual+keys[choice]@E
                hits.append((target[t]+actual)@q)
                for e in r['samples'][3*j:3*j+3]:
                    if e['t']==t:
                        if i<6:check(e['messages'][i],z[t])
                        check(e['out'][i],P[t]);check(e['target'],target[t]);check(e['hits'][i],hits[-1]);check(e['pred'][i],scores[choice])
            check((np.array(hits)-.04)**2,np.array(r['values'][2*j+1])[:,i])
    check(np.mean(r['values'],1),r['cost'])
print('Independent subspaces, projected refits, all 86016 decisions and paired summaries verified')

