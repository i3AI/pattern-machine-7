from run import *
import itertools
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-9)
pairs=np.array([np.eye(8)[a]*u+np.eye(8)[b]*v for a,b in itertools.combinations(range(8),2) for u,v in itertools.product([-1,1],repeat=2)])
assert len(pairs)==112
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    y,clean,E,b,a,s=world(k)
    check(y[::2],clean[::2])
    train=dict(forecast(y,k));ref=dict(forecast(clean,k))
    reset=[v for j in range(6) for t,v in forecast(y[192*j:192*j+192],k)]
    observed=[];held=[]
    for t in range(1,len(y),2):
        if t%24==23:continue
        pred=np.stack([train[t],reset[t],ref[t]])
        observed.append(((pred-clean[t+1])**2).mean((1,2)))
        held.append(pred)
    check(observed,r['raw'])
    for i in range(2):
        ids=[j for j in range(176,528) if (j//88+k)%2==i]
        check(np.mean(np.array(observed)[ids],0),r['vision'][i])
        check(y[1+i*2::4]-clean[1+i*2::4],E[i,b]*a[:,None,None])
    if k==0:
        alt=y.copy();alt[193:]=1-alt[193:]
        for t,m,f,g in learn(alt,k,b,a,s):
            if t==192:
                check(m[:,0],r['samples'][0]['maps'][:4]);check(f,train[t]);break
    for j in range(1,6):
        t=j*192;L=t//4
        Q=questions(k,j)
        for i,q in enumerate(Q):
            maps=np.zeros((4,8,28,28))
            for button in range(8):
                ids=np.where(b[:L]==button)[0]
                for m in range(4):
                    seq=ids if m!=3 else ids[ids>=L]
                    if not len(seq):continue
                    maps[m,button]=np.mean([(s[u] if m==2 else a[u])*(y[4*u+1+2*i]-(y[4*u] if m==1 else (reset if m==3 else train)[4*u][i])) for u in seq],axis=0)
            choices=choose(maps,q)
            true=pairs@(E[i].reshape(8,-1)@q.reshape(128,-1).T)
            optimum=true.max(0)
            check(true.mean(0),0);check(optimum,np.array(r['loss'])[j-1,i,:,5])
            for l,v in enumerate(maps):
                score=v.reshape(8,-1)@q.reshape(128,-1).T
                check((pairs@score).max(0),(choices[l]*score.T).sum(1))
                check(optimum-(choices[l]*(E[i].reshape(8,-1)@q.reshape(128,-1).T).T).sum(1),np.array(r['loss'])[j-1,i,:,l])
            if i==0:first=maps[0]
            else:
                for ii,M in enumerate([maps[0],first]):
                    g=Q[ii];act=choose(M[None],g)[0]
                    check(np.array(r['loss'])[j-1,ii,:,4],np.array(r['loss'])[j-1,ii,:,5]-(act*(E[ii].reshape(8,-1)@g.reshape(128,-1).T).T).sum(1))
            for e in r['samples']:
                if e['t']!=t or e['i']!=i:continue
                check(e['maps'][:4],maps);check(e['maps'][-1],E[i])
                check(e['goal'],q[e['l']]);check(e['x'],y[t]);check(e['actual'],clean[t+1+2*i])
                check(e['choices'],choose(np.array(e['maps']),q)[:,e['l']])
                check(e['scores'],np.array(e['choices'])@(E[i].reshape(8,-1)@q[e['l']].ravel()))
                check(e['prior'],[train[t][i],reset[t][i]]);check(e['visual'],held[j*88-1]);check(e['observed'],np.stack([clean[t-2]]*3))
                check(e['visinput'],[y[t-4:t-2],clean[t-4:t-2]])
    v=np.array(r['loss'])
    check(r['cost'],np.vstack([u.mean((0,2)) for u in (v,v[:1],v[1:])]))
s=json.loads((here/'estimates.json').read_text());idx=np.random.default_rng([536,2]).integers(0,12,(50000,12))
def test(v,st):check(st,[v.mean(),*np.quantile(v[idx].mean(1),[.025,.975]),sum(v>0),v.min(),v.argmin()])
for key in ('cost','vision'):
    a=np.array([r[key] for r in rows]);check(s[key],a.mean(0))
    for i,j in np.ndindex(*a.shape[1:]):
        x=a[:,i,j]
        if key=='vision':test(100*(x-a[:,i,0])/x,s['retention'][i][j])
        else:
            for m in range(2):test(x-a[:,i,m],s['effects'][i][m][j])
print('verified delayed maps, pair enumeration, scores, passive retention, examples and paired intervals')
