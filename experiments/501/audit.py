from run import *
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-9,rtol=1e-8)
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    (x0,l0),(x1,l1)=world(k)
    check(np.bincount(l0),np.bincount(l1));check(x0[:513],x1[:513])
    for j,(x,l) in enumerate([(x0,l0),(x1,l1)]):
        b=r['blocks'][j];t,m,y,p,bank=inputs(k,x,l)
        check(t,np.arange(544,len(l)-159,16))
        check(bank,b['bank'])
        for h,W in enumerate(bank):
            s=h*64
            check(W.T,np.linalg.lstsq(np.vstack([x[s:s+64],np.eye(8)]),np.vstack([x[s+1:s+65],np.zeros((8,8))]),rcond=None)[0])
        v=np.stack([x[512:t[-1]+1]@W.T for W in bank],1)
        check(p,v[t-512])
        er=((v[:-1]-x[513:t[-1]+1,None])**2).mean(-1).reshape(-1,16,8)
        loss=np.ones(8);ls=[]
        for g in er:
            loss=loss*(15/16)**16+(15/16)**np.arange(15,-1,-1)@g/16
            ls.append(loss)
        w=(np.array(ls)[1:]+1e-8)**-8
        check(m[:,0],8*w/w.sum(1,keepdims=True))
        prods=x[:-1]*x[1:]
        for msg,starts in [(y,t+128),(m[:,4],t-32)]:
            check(msg,np.array([prods[i:i+32].mean(0) for i in starts]))
        X=np.concatenate([np.ones((*m.shape[:2],1)),m],2)
        G=np.cumsum(X[:,:,None,:]*X[:,:,:,None],0)+np.eye(9)
        C=np.cumsum(X[:,:,:,None]*y[:,None,None,:],0)
        out=np.zeros_like(m)
        out[10:]=(X[10:,:,None]@np.linalg.solve(G[:-10],C[:-10]))[:,:,0]
        err=((out-y[:,None])**2).mean(2)
        for h,(start,end) in enumerate([(4096,8192),(8192,len(x))]):
            good=(t>=start)&(t<end)
            check(err[good].mean(0),b['cost'][h]);assert good.sum()==b['n'][h]
        for sam in b['samples']:
            s=sam['t'];i=t.searchsorted(s)
            for key,val in [('out',out[i]),('err',err[i]),('target',y[i]),('msg',m[i]),('lower',v[s-512]),('x',x[s]),('next',x[s+1])]:check(sam[key],val)
        assert b['samples'][-1]['t']==t[good][(err[good,0]-err[good,4]).argmax()]
        if k==0:
            u=x.copy();u[8193:]*=-3
            tt,mm,yy,pp,_=inputs(k,u,l)
            check(predict(mm,yy)[tt<=8192],out[t<=8192])
c=np.array([[b['cost'] for b in r['blocks']] for r in rows])
est=json.loads((here/'estimates.json').read_text());check(c.mean(0),est['cost'])
idx=np.random.default_rng([501,2]).integers(0,24,(50000,24))
for h in range(1,9):
    g=100*(c[:,:,:,h]-c[:,:,:,0])/c[:,:,:,h]
    for i,a in enumerate([g[:,:,0],g[:,:,1],np.diff(g,axis=2)[:,:,0]]):
        for j,d in enumerate([a[:,0],a[:,1],a[:,0]-a[:,1]]):
            check([d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),(d>0).sum(),d.min(),d.argmin()],est['effects'][i][j][h])
print('paired schedules, fitted banks, support, delayed updates, suffix isolation, examples, costs and paired intervals verified')
