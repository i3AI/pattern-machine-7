from pathlib import Path
import numpy as np,json
def run(seed):
    rng=np.random.default_rng(seed)
    props=rng.permutation(np.arange(32)%4)[:,None]>>np.arange(2)&1
    choices=rng.permutation(1024);probe=np.arange(6144)%8==7
    code=np.where(probe,rng.choice(choices[:256],6144),rng.choice(choices[256:],6144))
    ids=np.stack([code//32,code%32],1)
    task=np.array([0,1,0]).repeat(2048)
    local=props[ids]
    target=(local[:,0]^local[:,1])[np.arange(len(code)),task]
    lights=local^(rng.random(local.shape)<.05)
    y=target^(rng.random(len(code))<.05)
    table=np.ones((32,2,2))*.5
    Y=np.stack([y,y^task,rng.integers(2,size=len(code))],1)
    n=np.zeros((3,4,2,4,2));w=np.ones((3,5,2))*.5;f=np.ones((3,4))*.25
    pred=[];pref=[];examples=[[],[],[]]
    for t,(i,j) in enumerate(ids):
        c=table[ids[t]];p=c[:,:,1]/c.sum(2);bits=(p>.5).astype(int)
        z=2*bits[0]+bits[1]
        counts=n[:,:,[0,1],z,:]+.5
        q=counts[:,:,:,1]/counts.sum(3)
        rule=p[0]+p[1]-2*p[0]*p[1];four=np.r_[rule,1-rule]
        q=np.concatenate([q,np.broadcast_to(rule,(3,1,2))],1)
        row=np.column_stack([(w*q).sum(2),f@four])
        pred.append(row);pref.append(w[:,:,0].copy())
        if t%2048<32 or t%2048>=2040:
            for l in range(3):
                examples[l].append(dict(t=t,ids=[int(i),int(j)],local=p.round(4).tolist(),lights=lights[t].tolist(),
                  branches=q[l].round(4).tolist(),weights=w[l,:,0].round(4).tolist(),four=f[l].round(4).tolist(),
                  out=row[l].round(4).tolist(),answer=int(Y[t,l]),probe=bool(probe[t])))
        if probe[t]:continue
        obs=Y[t];ix=np.arange(3)
        post=w*np.where(obs[:,None,None],q,1-q);post/=post.sum(2,keepdims=True)
        w=.005+.99*post
        f*=np.where(obs[:,None],four,1-four);f=.0025+.99*f/f.sum(1,keepdims=True)
        n[:,3]*=.98
        for b in range(2):
            n[ix,0,b,z[b],obs]+=1
            n[ix,1,b,z[b],obs]+=post[:,1,b]
            n[ix,2,0,z[b],obs]+=post[:,2,b]
            n[ix,3,b,z[b],obs]+=1
        n[:,2,1]=n[:,2,0]
        for color,labels in zip(ids[t],lights[t]):table[color,[0,1],labels]+=1
    pred=np.array(pred);pref=np.array(pref)
    good=(pred>=.5)==Y[:,:,None];loss=-np.log2(np.where(Y[:,:,None],pred,1-pred).clip(1e-12))
    out=dict(seed=seed)
    for l,name in enumerate(['signal','reverse','control']):
        phases=[]
        for j in range(3):
            start=2048*j;end=start+2048
            ix=np.arange(end-512,end);test=ix[probe[ix]]
            weight=pref[start:end,l] if j!=1 else 1-pref[start:end,l]
            phases.append(dict(acc=good[test,l].mean(0).tolist(),loss=loss[test,l].mean(0).tolist(),
              early=good[start:start+32,l].mean(0).tolist(),earlyLoss=loss[start:start+32,l].mean(0).tolist(),
              curve=weight.T.reshape(5,-1,16).mean(2).round(5).tolist()))
        out[name]=dict(phases=phases,examples=examples[l],accuracy=good[:,l].mean(0).tolist(),loss=loss[:,l].mean(0).tolist())
    return out
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(1660,1680)]))
