from banks import *
from pm7.partner_v1 import Partner
from pm7.address_v1 import private
from pm7.channel_v1 import means
def run(seed):
    r=np.random.default_rng([seed,423])
    worlds=[world(seed+i*100000) for i in range(2)]
    d=np.column_stack([v[2] for v in worlds])
    x,y,_,_=probes(r,*d.T)
    _,history=encode(x,y,8)
    z=np.vstack([v[0] for v in history]);p=np.vstack([v[1] for v in history])
    g=(z[:,:4,None]*(z[:,None,4:]-p[:,None,:])).reshape(len(d),16)
    mu,basis=private(g,4096)
    raw=means(g,8,np.arange(7,len(d)))-mu
    raw=np.vstack([np.zeros((7,16)),raw]);h=raw@basis
    def record(a,b,H,k,q):
        j,i=divmod(q,64);u,v,f=H[j]
        return dict(x=a[:,q*k],y=b[:,q*k],local=f[i,:,0],z=u[i],upper=v[i])
    links=[];demos=[]
    for frames,*_ in worlds:
        a,b=frames[:-1].transpose(1,0,2),frames[1:].transpose(1,0,2)
        code,H=encode(a,b,1,True)
        assert len(code)==8192
        pair=[]
        for target in [code[4096:],r.permutation(code[4096:])]:
            link=Partner()
            for i in range(0,4096,64):link.add(h[4096+i:4160+i],target[i:i+64])
            m,v,w,u=link.solve()
            pair.append(dict(mean=m,direction=v,weights=w,bias=u,pred=(h[8191]-m)@w+u,target=target[-1]))
        links.append(pair)
        demos.append(record(a,b,H,1,8191))
    c=r.normal(size=d.shape);t=c*d+r.normal(0,.05,d.shape)
    tr=slice(8192,10240);test=slice(10240,None)
    weights=[];inputs=[];pred=[]
    for j in range(2):
        def send(link):return ((h-link['mean'])@link['direction'])[:,None]
        maps=[send(links[j][0]),send(links[1-j][0]),send(links[j][1]),h[:,:1],h,h[:,:0]]
        rows=[np.column_stack([c[:,j],c[:,j,None]*m]) for m in maps]
        w=[fit(row[tr],t[tr,j]) for row in rows]
        weights.append(w);inputs.append(rows)
        pred.append(np.column_stack([row[test]@v for row,v in zip(rows,w)]))
    pred=np.stack(pred,2);err=(pred-t[test,None])**2;s=err.mean(0)
    viable=np.all(s[4]<=.7*s[5])
    gates=[viable,np.all(s[0]<=.2*s[5]+.8*s[4]),np.all(s[0]<=.75*s[1]),s[0].sum()<=.8*s[3].sum()]
    def example(i):
        q=int(i+10240)
        return dict(t=q,probe=record(x,y,history,8,q),private=h[q],inputs=[[m[q] for m in row] for row in inputs],pred=pred[i],target=t[q])
    return dict(seed=seed,links=links,motion=demos,pair=h[8191],weights=weights,score=s,gates=gates,viable=bool(viable),passes=bool(all(gates)),beats=bool(s[0].sum()<=.8*s[2].sum()),examples=[example(i) for i in [0,2048,6143,err[:,0].sum(1).argmax()]],log=np.column_stack([t[test],pred.reshape(len(pred),-1)]))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(42300,42320)],default=lambda x:x.tolist(),allow_nan=False))
