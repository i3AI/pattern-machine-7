from banks import *
from pm7.edges_v1 import edges
from pm7.group_v1 import partition,compress
from pm7.partner_v2 import Partner

def record(a,b,H,k,q):
    j,i=divmod(q,64);u,v,f=H[j]
    return dict(x=a[:,q*k],y=b[:,q*k],local=f[i,:,0],z=u[i],upper=v[i])

def run(seed):
    r=np.random.default_rng([seed,425])
    worlds=[world(seed+i*100000) for i in range(4)]
    d=np.column_stack([v[2] for v in worlds])
    data=[];zs=[]
    for j in (0,2):
        x,y,_,_=probes(r,*d[:,j:j+2].T)
        _,hist=encode(x,y,8)
        data.append((x,y,hist));zs.append(np.vstack([v[0] for v in hist]))
    order=r.permutation(16)
    products,pairs,values,_=edges(np.column_stack(zs)[:,order],r)
    labels=[partition(16,pairs,values,2),r.permutation(np.arange(16)//8),np.zeros(16,int),order//8]
    banks=[compress(pairs,values,products,l,4 if i==2 else 2) for i,l in enumerate(labels)]
    links=[];demos=[];targets=[];codes=[];picks=[]
    for frames,*_ in worlds:
        a,b=frames[:-1].transpose(1,0,2),frames[1:].transpose(1,0,2)
        code,H=encode(a,b,1,True)
        assert len(code)==8192
        targets.append(code[-1]);demos.append(record(a,b,H,1,8191))
        row=[];msgs=[];choice=[]
        for bank in banks:
            candidates=[]
            for m,*_ in bank:
                link=Partner(m.shape[1])
                for i in range(4096,7168,64):link.add(m[i:i+64],code[i:i+64])
                center,v,w,u=link.solve()
                pred=(m[7168:8192]-center)@w+u
                candidates.append(dict(mean=center,direction=v,weights=w,bias=u,input=m[8191],pred=pred[-1],loss=((pred-code[7168:])**2).mean()))
            k=int(np.argmin([v['loss'] for v in candidates]));item=candidates[k]
            msgs.append((bank[k][0]-item['mean'])@item['direction'])
            choice.append(k);row.append(candidates)
        links.append(row);codes.append(msgs);picks.append(choice)
    c=r.normal(size=d.shape);t=c*d+r.normal(0,.05,d.shape)
    tr=slice(8192,10240);test=slice(10240,None)
    weights=[];inputs=[];pred=[]
    for j in range(4):
        rows=[np.column_stack([c[:,j],c[:,j]*m]) for m in codes[j]]+[c[:,j,None]]
        w=[fit(row[tr],t[tr,j]) for row in rows]
        weights.append(w);inputs.append(rows)
        pred.append(np.column_stack([row[test]@v for row,v in zip(rows,w)]))
    pred=np.stack(pred,2);err=(pred-t[test,None])**2;s=err.mean(0)
    viable=np.all(s[3]<=.7*s[4])
    gates=viable & np.all((s<=.7*s[4])&(s<=.2*s[4]+.8*s[3]),1)
    flip=int(labels[0][0]^labels[3][0])
    exact=np.array_equal(labels[0]^flip,labels[3])
    routed=exact and all((picks[j][0]^flip)==j//2 for j in range(4))
    def example(i):
        q=int(i+10240)
        return dict(t=q,probes=[record(*v,8,q) for v in data],avg=products[q-7:q+1].mean(0),inputs=[[m[q] for m in row] for row in inputs],pred=pred[i],target=t[q])
    return dict(seed=seed,order=order,pairs=pairs,values=values,labels=labels,projections=[[[ids,u,v] for _,ids,u,v in bank] for bank in banks],links=links,picks=picks,motion=demos,targets=targets,weights=weights,score=s,gates=gates,viable=bool(viable),passes=bool(gates[0]),exact=bool(exact),routed=bool(routed),beats=bool(s[0].sum()<=.85*s[1].sum()),flat=bool(s[0].sum()<=.9*s[2].sum()),examples=[example(i) for i in [0,2048,6143,err[:,0].sum(1).argmax()]],log=np.column_stack([t[test],pred.reshape(len(pred),-1)]))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(42500,42520)],default=lambda x:x.tolist(),allow_nan=False))
