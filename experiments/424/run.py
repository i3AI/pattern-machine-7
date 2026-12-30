from banks import *
from pm7.partner_v1 import Partner
from pm7.address_v1 import private
from pm7.channel_v1 import means
def run(seed):
    r=np.random.default_rng([seed,424])
    worlds=[world(seed+i*100000) for i in range(2)]
    d=np.column_stack([v[2] for v in worlds])
    x,y,_,_=probes(r,*d.T)
    _,history=encode(x,y,8)
    z=np.vstack([v[0] for v in history]);p=np.vstack([v[1] for v in history])
    g=(z[:,:4,None]*(z[:,None,4:]-p[:,None,:])).reshape(len(d),16)
    mu,basis=private(g,4096)
    raw=means(g,8,np.arange(7,len(d)))-mu
    raw=np.vstack([np.zeros((7,16)),raw]);h=raw@basis
    from pm7.edges_v1 import edges,project
    order=r.permutation(8)
    products,pairs,values,ids=edges(z[:,order],r)
    cross=(order[pairs[:,0]]<4)!=(order[pairs[:,1]]<4)
    maps=[project(products,i) for i in ids]+[(h,mu,basis)]
    def record(a,b,H,k,q):
        j,i=divmod(q,64);u,v,f=H[j]
        return dict(x=a[:,q*k],y=b[:,q*k],local=f[i,:,0],z=u[i],upper=v[i])
    links=[];demos=[];targets=[]
    for frames,*_ in worlds:
        a,b=frames[:-1].transpose(1,0,2),frames[1:].transpose(1,0,2)
        code,H=encode(a,b,1,True)
        assert len(code)==8192
        targets.append(code[-1]);demos.append(record(a,b,H,1,8191))
        row=[]
        for m,_,_ in maps:
            link=Partner()
            for i in range(4096,8192,64):link.add(m[i:i+64],code[i:i+64])
            center,v,w,u=link.solve()
            row.append(dict(mean=center,direction=v,weights=w,bias=u,input=m[8191],pred=(m[8191]-center)@w+u))
        links.append(row)
    c=r.normal(size=d.shape);t=c*d+r.normal(0,.05,d.shape)
    tr=slice(8192,10240);test=slice(10240,None)
    weights=[];inputs=[];pred=[]
    for j in range(2):
        def send(m,link):return ((m-link['mean'])@link['direction'])[:,None]
        codes=[send(m[0],l) for m,l in zip(maps,links[j])]+[m[0] for m in maps]+[h[:,:0]]
        rows=[np.column_stack([c[:,j],c[:,j,None]*m]) for m in codes]
        w=[fit(row[tr],t[tr,j]) for row in rows]
        weights.append(w);inputs.append(rows)
        pred.append(np.column_stack([row[test]@v for row,v in zip(rows,w)]))
    pred=np.stack(pred,2);err=(pred-t[test,None])**2;s=err.mean(0)
    viable=np.all(s[3]<=.7*s[8])
    gates=viable & np.all((s<=.7*s[8])&(s<=.2*s[8]+.8*s[3]),1)
    def example(i):
        q=int(i+10240)
        return dict(t=q,probe=record(x,y,history,8,q),private=[m[q] for m,_,_ in maps],avg=[products[q-7:q+1].mean(0),g[q-7:q+1].mean(0)],inputs=[[m[q] for m in row] for row in inputs],pred=pred[i],target=t[q])
    return dict(seed=seed,order=order,pairs=pairs,values=values,ids=ids,cross=cross,projections=[[u,v] for _,u,v in maps],links=links,motion=demos,targets=targets,weights=weights,score=s,gates=gates,viable=bool(viable),passes=bool(gates[0]),random=bool(gates[1]),dense=bool(gates[2]),beats=bool(s[0].sum()<=.9*s[1].sum()),examples=[example(i) for i in [0,2048,6143,err[:,0].sum(1).argmax()]],log=np.column_stack([t[test],pred.reshape(len(pred),-1)]))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(42400,42420)],default=lambda x:x.tolist(),allow_nan=False))
