from run import *
def check(a,b):np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-9)
def direct(a,b):
    m=a.shape[1]
    return np.linalg.lstsq(np.vstack([a,np.eye(m)]),np.vstack([b,np.zeros((m,4))]),rcond=None)[0]
rows=json.loads((here/'results.json').read_text())
old=json.loads((here.parent/'509/results.json').read_text())
data=[prepare(k) for k in range(24)]
for k,(r,(c,d,h,y,b,answer,shared)) in enumerate(zip(rows,data)):
    check(r['shared'],old[k]['blocks'][1]['cost'][0][0])
    for s in old[k]['blocks'][1]['samples']:
        check(shared[s['t']-7172],s['pred'][0][:4]);check(answer[s['t']-7172],s['target'][:4])
    x=np.column_stack([np.ones(len(c)),c])
    e=y-b;u=data[(k+1)%24][3]-data[(k+1)%24][4]
    pos=np.arange(len(c))
    picks=np.repeat(r['choices'],32,0)[:len(c)]
    pred=np.tile(b[:,None],(1,5,1))
    allscores=[]
    for t in range(0,len(c),32):
        valid=(pos+4<=t)
        ii=valid&(pos>=t-512)
        check(x[t:t+32]@direct(x[ii],y[ii]),b[t:t+32])
        ids=pos[valid&(pos%8==0)][-32:]
        sc=np.zeros((2,8))
        if len(ids):
            for j,a in enumerate([e,u]):
                corr=np.einsum('tni,tj->nij',d[ids],a[ids])/len(ids)-d[ids].mean(0)[:,:,None]*a[ids].mean(0)
                sc[j]=(corr**2).sum((1,2))
        allscores.append(sc)
        check([*sc.argmax(1),t//32%8,h[t]],picks[t])
        for j,a in enumerate(picks[t]):
            selected=valid&(pos>=t-1024)&(picks[:,j]==a)
            pred[t:t+32,j]+=d[t:t+32,a]@direct(d[selected,a],e[selected])
    err=((pred-y[:,None])**2).mean(-1)
    for block,(s,t) in zip(r['blocks'],[(0,2048),(2048,4096),(4096,6140)]):
        for j,cut in enumerate([slice(s,s+256),slice(t-1024,t),slice(s,t)]):
            check(err[cut].mean(0),block['cost'][j]);check((picks[cut]==h[cut,None]).mean(0),block['hit'][j])
        for ex in block['samples']:
            i=ex['t']-6144;l=ex['feedback_t']-6144
            assert l%8==0 and l+4<=i//32*32
            for name,v in [('target',y[i]),('common',c[i]),('detail',d[i]),('feedback',e[l]),('other',u[l]),('scores',allscores[i//32]),('picks',picks[i]),('output',pred[i]),('loss',err[i]),('shared',shared[i-1028]),('answer',answer[i-1028])]:check(v,ex[name])
    if k%6==5:print(k,flush=True)
z=json.loads((here/'estimates.json').read_text())
idx=np.random.default_rng([510,2]).integers(0,24,(50000,24))
def stat(q):return [q.mean(),*np.percentile(q[idx].mean(1),[2.5,97.5]),(q>0).sum(),q.min(),q.argmin()]
c=np.array([[b['cost'] for b in r['blocks']] for r in rows])
for j,a in enumerate([*c.transpose(1,0,2,3),c.mean(1)]):
    check(a.mean(0),z['cost'][j])
    for p in range(3):
        for h in range(5):
            check(stat(100*(a[:,p,h]-a[:,p,0])/a[:,p,h]),z['effects'][j][p][h])
check(stat(100*(1-a[:,1,3]/a[:,1,4])),z['told'])
print('verified prior-only feedback, aligned targets, choice, least squares, earlier shared forecasts, all costs and intervals')
