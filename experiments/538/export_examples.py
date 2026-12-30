from run import *
examples=[]
for k,r in enumerate(json.loads((here/'results.json').read_text())):
    y,c,E,b,a=world(k)
    A,B=E[0];C,D=E[1]
    m=np.array(r['inputs']).reshape(3,8,-1)
    q=parent.questions(k,101)[0]
    u,p,_=evaluate(np.stack([m[2],C]),q)
    examples.append(dict(trueMaps=E.reshape(4,8,28,28),goal=q[0],choices=u[:,0],scores=p[:,0],current=y[960],future=c[963]))
(here/'examples.json').write_text(json.dumps(examples,default=lambda x:x.tolist()))
