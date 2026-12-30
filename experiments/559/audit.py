from run import *
rows=json.loads((here/'results.json').read_text())
s=json.loads((here/'estimates.json').read_text())
refs=json.loads((here.parent/'558/results.json').read_text())
def check(x,y):np.testing.assert_allclose(x,y,rtol=1e-9,atol=1e-9)
for key,v in estimate(rows).items():check(v,s[key])
def fit(X,Y):return np.linalg.solve(X.T@X+1.1*np.eye(8),X.T@Y)
for row,ref in zip(rows,refs):
    k,d=row['seed'],row['d']
    Y,test,m,ports,roles=old.world(k,d)
    for j in range(2):
        E,a,delta,g,M,y,src=inputs(k,d,j,ref)
        H=keys[a];weight=.9**np.arange(511,-1,-1)[:,None]
        V=np.linalg.solve(H.T@(weight*H)+(.1+.9**512)*np.eye(8),H.T@(weight*delta))
        check(V,row['practice'][j]['model']);check(row['errors'][j],((V-E)**2).mean())
        u=1-j;idx=np.arange(1024)
        b=idx[m[j]&(idx%64>0)&(idx%64<63)];l=idx[m[u]&(idx%64>0)]
        X=small(pair(Y[u]))
        masked=test.copy();masked[[j,2]]=np.nan
        q=small(pair(masked[u]))[times]
        paths=[]
        for port in ports:
            z=small(pair(port))
            paths.append(q@fit(X[l],z[l])@fit(z[b],Y[j,b+1]))
        check(M[0],paths[ref['decisions'][2*j][0]])
        check(M[2],paths[np.where(roles==3)[0][0]]);check(M[3],np.mean(paths,0))
        check(M[4],q@fit(X[b],Y[j,b+1]))
        state=np.zeros((8,16));prev=state.copy()
        for t,goal in enumerate(g):
            sgn=np.ones(8);sgn[-1]=-1
            scores=((M[:,t]+.8*prev)@goal)[:,None]+sgn[:,None]*((keys@V)@goal)[None]
            ids=np.argmin(abs(scores-.04),1);ids[6]=16
            check(ids,np.array(row['acts'][j][t]))
            x=np.vstack([keys,np.zeros(8)])[ids]
            state=.8*state+x@E
            post=.8*prev+sgn[:,None]*(x@V)
            check((state+y[t])@goal,row['hits'][j][t]);check((post+M[:,t])@goal,row['pred'][j][t])
            for e in row['examples'][3*j:3*j+3]:
                if e['t']==t:
                    for name,v in [('scores',scores),('combined',state+y[t]),('forecast',post+M[:,t]),('disturbance',M[:,t]),('prev',prev),('actual',y[t]),('src',src[63+t:65+t]),('q',goal)]:check(e[name],v)
            prev=post
        L=(np.array(row['hits'][j])-.04)**2
        check([L.mean(0),L[128:].mean(0)],row['cost'][2*j:2*j+2])
print('All 98304 policy decisions, links, practice fits, source-only control, physical outcomes and summaries verified')

