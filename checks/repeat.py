"""Repeat searches from the fixed vault in an isolated temporary copy."""
from pathlib import Path
import shutil,subprocess,tempfile,sys,os
import numpy as np

root=Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix='seed-replay-') as name:
    d=Path(name)
    for f in ['experiment.py','engine.py','analyze.py','dial.py','transfer.py','Makefile','seed.cpp']:
        shutil.copyfile(root/f,d/f)
    shutil.copytree(root/'vault',d/'vault')
    (d/'results').mkdir()
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1')
    subprocess.run(['make'],check=True,cwd=d,env=env)
    for script in ['experiment.py','analyze.py','dial.py','transfer.py']:
        subprocess.run([sys.executable,script],check=True,cwd=d,env=env,stdout=subprocess.DEVNULL)
        print(script,'completed',flush=True)
    count=0
    for file in (root/'results').iterdir():
        other=d/'results'/file.name
        if file.suffix=='.npz':
            with np.load(file) as a,np.load(other) as b:
                assert a.files==b.files
                for k in a.files:
                    np.testing.assert_array_equal(a[k],b[k],err_msg=file.name+' '+k)
                    count+=1
        elif file.suffix in ('.csv','.json'):
            assert other.read_bytes()==file.read_bytes(),file
            print(file.name,'byte match')
    print(count,'arrays repeated exactly')
