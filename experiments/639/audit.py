import sys,importlib,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.639.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-9)
def check(r):
    k=r['k'];Z=np.load(m.here/'scores.npy',mmap_mode='r')[k]
    missed=[]
    for s,w in enumerate(r['worlds']):
        stream=m.source(k,s);group,refs,rank=next(stream);n=len(group)
        eq(group,w['group']);eq(refs,w['refs'])
        samples={v['t']:v for v in w['samples']}
        needed={v['c'] for v in w['samples']}
        hist={c:[] for c in needed}
        a=refs if s else np.arange(n)
        S=np.zeros((len(a),n));mass=0;D=191/192
        seen=np.zeros(512,int)
        missed.append(len(set(group)-set(group[refs])))
        for t,(c,x,y) in enumerate(stream):
            assert seen[c]==t//512;seen[c]+=1
            if not t%512 and t==0:assert not seen.sum()>1
            if t//512==1:assert np.all(abs(x)==1)
            S[np.arange(len(a)),a]=1
            W=S if s else S[refs]
            if c in needed:
                lm=W>.5;rand,ri,ro=m.random_ties(rank,lm.sum(1))
                assert np.all(rand.sum(1)==lm.sum(1)) and np.all(rand[np.arange(32),refs])
                if t in samples:
                    v=samples[t];p=np.array(v['pred']);i=W.argmax(0);ok=W.max(0)>.5
                    for name,val in dict(x=x,y=y,idx=i,ok=ok,links=lm[i[v['h']]]).items():eq(v[name],val)
                    eq(np.square(p-y).mean(1),Z[s,t,:7-s])
                    eq(Z[s,t,7:],[ok.mean(),np.mean(group[refs[i[ok]]]==group[ok])])
                    assert len(hist[c])==t//512
                    for h in set([v['h'],*range(0,n,11)]):
                        for j in range(7-s):
                            X=[];Y=[]
                            for xx,yy,L,R,B in hist[c]:
                                masks=[L[i[h]]&ok[h],R[ri[h]]&ro[h],np.ones(n,bool),group==group[h],np.arange(n)==h,lm[i[h]]&ok[h]]
                                if not s:masks.append(B[S[:,h].argmax()]&(S[:,h].max()>.5))
                                X.extend(xx[masks[j]]);Y.extend(yy[masks[j]])
                            guess=x[h]@np.linalg.lstsq(np.vstack([X,np.sqrt(.002*len(Y))*np.eye(4)]),np.r_[Y,np.zeros(4)],rcond=None)[0] if Y else 0.
                            eq(p[j,h],guess)
                hist[c].append((x,y,lm,rand,S>.5))
            mass=D*mass+1
            S*=1-1/mass;S+=(x[a]@x.T)*np.outer(y[a],y)/mass
        assert (seen==3).all()
        for j in range(3):
            block=Z[s,512*j:512*j+512]
            if j==0:assert np.all(block[:,:7]==block[:,[0]])
            eq(block.mean(0),r['cost'][3*s+j]+r['diag'][3*s+j])
            assert w['samples'][2*j+1]['t']==512*j+(block[:,0]-block[:,5]).argmax()
    return k,missed
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([639,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

