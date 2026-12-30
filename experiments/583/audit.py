from run import *
rows=json.loads((here/'results.json').read_text());stats=json.loads((here/'estimates.json').read_text())
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-8)
def design(x):return np.column_stack([x,np.ones(len(x))])
def ridge(x,y):
    a=design(x)
    return np.linalg.solve(a.T@a+1.1*np.eye(a.shape[1]),a.T@y)
from pm7.integrated.r582.route import route
for k,r in enumerate(rows[:12]):
    x=data(k);mem={};err={0:[]};loss=[]
    for d in (0,1):eq(x.reshape(6,1024,196)[(k+d)%2::2].reshape(-1,196),source.data(k,d))
    for t,l,b,j,_,_ in route(x):
        idx=t//32-3;assert r['lags'][idx]==j+1
        if t>=768 and (t%384==0 or t==1792):
            h=x[t-512:t];L=ridge(h[:,:56],h[:,56:]);P=np.linalg.eigh(L[:-1].T@L[:-1])[1][:,-8:]
            W=P@ridge(h[:-1-j,56:]@P,h[j+1:,56:])[:-1]
            bias=ridge(h[:-1-j,56:]@P,h[j+1:,56:])[-1]
            mem[t]=(L,W,bias,j+1);err[t]=[]
        bank={0:l+(b[:,j]-l)/4}
        v=x[t:t+32,:56]
        for a,(L,W,bias,lag) in mem.items():
            if a<t:bank[a]=.75*np.clip(design(v)@L,0,1)+.25*np.clip(x[t-lag:t+32-lag,56:]@W+bias,0,1)
        ids=[0]+[a for a in bank if a and a!=1792 and a<=t-96]
        win=min(ids,key=lambda a:sum(err[a][-2:]));assert win==r['sel'][idx]
        old=bank[0] if t<2048 else bank[768 if t%2048<1024 else 1792]
        pool=np.clip(design(v)@ridge(x[:t,:56],x[:t,56:]),0,1)
        out=np.stack([bank[win],bank[0],old,sum(bank[a] for a in ids)/len(ids),l,pool],1)
        for e in rows[k+12*((t//1024+k)%2)]['samples']:
            if t<=e['t']<t+32:
                m=e['t']-t;eq(e['out'],out[m]);eq(e['actual'],x[t+m]);eq(e['past'],x[t+m-12:t+m][::-1])
                for a,z,q,p in e['bank']:eq(p,bank[a][m]);eq(q,np.mean(err[a][-2:]) if err[a] else 0)
        y=x[t:t+32,56:];loss.extend(np.mean((out-y[:,None])**2,2))
        for a in bank:err[a].append(np.mean((bank[a]-y)**2))
    eq(loss,r['loss'])
    for d in (0,1):
        for m,g in enumerate(groups(k,d)):eq(np.array(loss)[g-96].mean(0),rows[k+d*12]['cost'][m])
draws=np.random.default_rng([583,2]).integers(0,12,(50000,12))
for i in range(2):
    a=np.array([r['cost'] for r in rows[i*12:i*12+12]])
    eq(a.mean(0),stats[i]['cost'])
    for j,ref in enumerate([0,2]):
        diff=a-a[:,:,[ref]]
        for m in range(6):
            z=diff[:,m];l,h=np.quantile(z[draws].mean(1),[.025,.975],axis=0)
            eq(np.column_stack([z.mean(0),l,h,(z>0).sum(0),z.min(0),z.argmin(0)]),stats[i]['effects'][j][m])
print('all verified')
