from run import *
from pm7.integrated.r529.scale import patches
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-9)
rows=json.loads((here/'results.json').read_text())
old=json.loads((here.parent/'536/results.json').read_text())
for k,r in enumerate(rows):
    y,c,E,b,a,s=parent.world(k);expected,snaps=cancellation(y,b,a)
    for t in range(1,len(y),2):
        j=t//4;ids=np.where(b[:j]==b[j])[0]*4
        v=np.zeros_like(c[0]) if not len(ids) else ((y[ids+t%4]-y[ids])*a[ids//4,None,None]).mean(0)*a[j]
        check(v,expected[t])
    if k==0:
        alt=y.copy();alt[193:]=1-alt[193:];check(cancellation(alt,b,a)[0][:194],expected[:194])
    for j in range(1,6):
        for i,q in enumerate(parent.questions(k,j)):
            m=next(m for t,m,_,_ in parent.learn(y[:j*192+4],k,b,a,s) if t==j*192) if k==0 else None
            if m is not None:check(m[1,i],snaps[j-1][i])
            M=np.zeros((8,28,28))
            for button in range(8):
                ids=np.where(b[:48*j]==button)[0]
                if len(ids):M[button]=((y[ids*4+1+2*i]-y[ids*4])*a[ids,None,None]).mean(0)
            u=parent.choose(M[None],q)[0];check(u,r['actions'][j-1][i])
            payoff=(u*(E[i].reshape(8,-1)@q.reshape(128,-1).T).T).sum(1)
            loss=np.array(old[k]['loss'])[j-1,i];check(payoff,loss[:,5]-loss[:,1])
    exact=y.copy()
    for i in (0,1):exact[1+2*i::4]-=a[:,None,None]*E[i,b]
    check(exact,c)
    fields=[(y-expected).clip(0,1),y,(y+expected).clip(0,1),exact,c,(y-expected).clip(0,1)]
    models=[stream(x,k,j==5) for j,x in enumerate(fields)]
    delta=abs(models[3][0]-models[4][0])
    for t in np.where(delta.max((1,2))>1e-9)[0]:
        print('Exact discrepancy',k,t,delta[t].max(),np.sum(delta[t]>1e-9),flush=True)
    print('input roundoff',k,abs(exact-c).max(),flush=True)
    v=np.array(r['values']);h=np.array(r['held'])
    check(v[:,:,[1,4]],np.array(old[k]['raw']).reshape(6,88,3)[2:,:,[0,2]])
    test=parent.base((k+1)%12)
    for j,e in enumerate(r['samples']):
        g=j+2;t=e['t'];ids=g*192+np.arange(192).reshape(8,24)[:,1:23:2].ravel()
        forecasts=np.stack([m[0][ids] for m in models],1)
        check(v[j],((forecasts-c[ids+1,None])**2).mean((2,3)))
        l=int((v[j,:,0]-v[j,:,1]).argmax());assert t==ids[l]
        check(e['inputs'],[x[t-1:t+1] for x in fields]);check(e['effect'],expected[t])
        check(e['target'],c[t+1]);check(e['out'],forecasts[l]);check(e['cost'],v[j,l])
        z=(g^1)*192;movie=test[z:z+192];check(e['pair'],movie[:2]);check(e['future'],movie[2])
        idx=np.arange(192).reshape(8,24)[:,1:-1].ravel()
        for n,m in enumerate(models):
            B=m[1][g];p=probe(movie,B)
            check(((p-movie[idx+1])**2).mean((1,2)),h[j,:,n]);check(p[0],e['test'][n])
            A,F=patches(movie[:2]);err=((A@B.T-movie[1].reshape(-1,1))**2).reshape(28,28,-1)
            best=sum(np.roll(err,(a,b),(0,1)) for a in range(-3,4) for b in range(-3,4)).round(11).argmin(2)
            check((B[best.ravel()]*F).sum(1).clip(0,1),p[0].ravel())
        check(h[j,0],e['error'])
    check(h[:,:,3],h[:,:,4])
    check(r['cost'],[u.reshape(2,2,-1,6)[:,i^k%2].mean((0,1)) for u in (v,h,v[:,:11]) for i in range(2)])
s=json.loads((here/'estimates.json').read_text());idx=np.random.default_rng([537,2]).integers(0,12,(50000,12))
c=np.array([r['cost'] for r in rows]);check(c.mean(0),s['cost'])
for i,j in np.ndindex(6,6):
    a=c[:,i,j];v=100*(a-c[:,i,0])/a
    check(s['effects'][i][j],[v.mean(),*np.percentile(v[idx].mean(1),[2.5,97.5]),sum(v>0),min(v),v.argmin()])
print('verified delayed cancellation, action retention, clean and active controls, bank probes, examples, intervals')
