"""Capture actual inference examples while replaying an experiment in a scratch copy.

Insert read-only observation hooks in the temporary source, then compare all
aggregate outputs byte for byte before accepting any captured predictions.
"""
from pathlib import Path
import os
import subprocess
import sys
import shutil
import json
import tempfile

ROOT=Path(__file__).resolve().parents[1]/'experiments'
CART_HOOK="""
    if len(x)==512:
        import json
        with open('observations.jsonl','a') as stream_file:
            for j in (7, 9, 22, 31):
                stream_file.write(json.dumps(dict(idx=j,x=x[j].tolist(),q=q[j].tolist(),
                    z=z[j].tolist(),p=prob[j].tolist()))+'\\n')
"""
LIGHT_HOOK="""
        if step==4096:
            import json
            with open('observations.jsonl','a') as stream_file:
                for question in (0,1):
                    for idx in test:
                        stream_file.write(json.dumps(dict(pattern=''.join(map(str,X[idx])),
                           query=question,truth=truth[question][idx].tolist(),
                           p=forecasts[question][:,idx,:].tolist()))+'\\n')
"""

def export(n):
    folder=ROOT/n
    with tempfile.TemporaryDirectory() as tmp:
        shadow=Path(tmp)/'experiments'
        for src in ROOT.glob('*/run.py'):
            dest=shadow/src.parent.name/'run.py'
            dest.parent.mkdir(parents=True)
            shutil.copy(src,dest)
            if (src.parent/'results.json').exists():
                shutil.copy(src.parent/'results.json',dest.parent)
        carts=n in ['002','003','004','005','006']
        script=shadow/n/'run.py'
        hookfile=shadow/'001/run.py' if carts else script
        needle='    return prob, z, (x, h, soft, inp, f)' if carts else '        err=.5*np.abs(np.array(forecasts)'
        code=hookfile.read_text()
        assert code.count(needle)==1
        hookfile.write_text(code.replace(needle,(CART_HOOK if carts else LIGHT_HOOK)+needle))
        (shadow/n/'results.json').unlink()
        subprocess.run([sys.executable,'-B',str(script)],cwd=tmp,check=True,
                       stdout=subprocess.DEVNULL,env={**os.environ,'VECLIB_MAXIMUM_THREADS':'1'})
        assert (shadow/n/'results.json').read_bytes()==(folder/'results.json').read_bytes()
        samples=iter(json.loads(l) for l in (Path(tmp)/'observations.jsonl').read_text().splitlines())
        examples=[]
        for row in json.loads((folder/'results.json').read_text()):
            if carts:
                shifts=1 if row['mode'].startswith('fixed') else 13
                kinds=['visible'] if n=='002' else ['visible','masked']
                if n=='005': kinds.reverse()
                batch={}
                for kind in kinds:
                    for shift in range(shifts):
                        items=[next(samples) for _ in range(4)]
                        if shift==0:
                            batch[kind]=items
                        for item in items:
                            assert abs(sum(item['p'])-1)<1e-9
                            assert (len(item['z'])==3)==(row['mode']=='three')
                            if n!='002':
                                assert bool(item['x'][-1])==(kind=='masked')
                            if row.get('condition') in ('shift','both') and kind=='visible':
                                assert item['x'][0]==item['x'][130]*(item['idx']//8+1)/4
                examples.append(batch)
            else:
                batch=[next(samples) for _ in range(8)]
                for i,key in enumerate(['single','linear','pair','network']):
                    error=sum(abs(p-t) for a in batch for p,t in zip(a['p'][i],a['truth']))/16
                    assert abs(row[key]-error)<1e-10
                examples.append(batch)
        assert next(samples,None) is None
        (folder/'examples.json').write_text(json.dumps(examples,separators=(',',':')))
        print(n,len(examples),'models or paired settings verified')

if __name__=='__main__':
    for n in sys.argv[1:]:
        export(n)
