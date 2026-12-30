"""Snapshot only the sources required to reproduce the baseline and shared-bank comparison."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib
root=Path(__file__).resolve().parents[1]
p=root/'releases/pm7-433.zip'
files=['requirements.txt']+['pm7/'+m+'.py' for m in ['context_v1','recruit_v2','coordinates_v1','coordinates_v2','readout_v1']]
files += [f'experiments/{n}/{f}' for n in [432,433] for f in ['run.py','audit.py','PROTOCOL.md']]
with ZipFile(p,'x',compression=ZIP_DEFLATED) as z:
    for file in files:z.write(root/file,file)
    z.writestr('README.md','Run verify.py with the packages in requirements.txt in a new empty extraction. Scripts regenerate 432 before 433, compare the archived result hashes and audit both.\n')
    hashes=[hashlib.sha256((root/f'experiments/{n}/results.json').read_bytes()).hexdigest() for n in [432,433]]
    z.writestr('verify.py',"""import hashlib,sys,subprocess,os
from pathlib import Path
for n,expected in zip([432,433],"""+repr(hashes)+"""):
    here=Path(__file__).resolve().parent/'experiments'/str(n)
    path=here/'results.json'
    if path.exists():raise FileExistsError(path)
    for script in ['run.py','audit.py']:
        subprocess.run([sys.executable,'-B',script],cwd=here,env=dict(os.environ,VECLIB_MAXIMUM_THREADS='1'),check=True)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError(n)
    print('Verified',n,flush=True)
""")
