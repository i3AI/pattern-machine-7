"""Repeat experiments 002 onward in an isolated copy. No recorded file is overwritten."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

root=Path(__file__).resolve().parents[1]/'experiments'
with TemporaryDirectory() as tmp:
    copy=Path(tmp)/'experiments'
    shutil.copytree(root,copy,ignore=shutil.ignore_patterns('*.html','models.json'))
    if (root.parent/'pm7').exists():
        shutil.copytree(root.parent/'pm7',copy.parent/'pm7',ignore=shutil.ignore_patterns('__pycache__'))
    for folder in sorted(copy.glob('[0-9][0-9][0-9]')):
        if folder.name=='001' or (sys.argv[1:] and folder.name not in sys.argv[1:]):
            continue
        subprocess.run([sys.executable,'-B',str(folder/'run.py')],check=True,
                       env={**os.environ,'VECLIB_MAXIMUM_THREADS':'1'},stdout=subprocess.DEVNULL)
        if (folder/'results.json').read_bytes()!=(root/folder.name/'results.json').read_bytes():
            raise ValueError('Numerical difference in '+folder.name)
        print('Exact reproduction',folder.name,flush=True)
