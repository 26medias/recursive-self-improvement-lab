"""Assemble a self-contained research notebook with paired data and real policies."""
import base64, json, shutil
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'web'
OUT=ROOT/'dist'
def figures():
    boot=np.random.default_rng(48481).multinomial(512,np.full(512,1/512),10000)/512
    views=[]
    with np.load(ROOT/'results'/'exam.npz') as data:
        for a,b in [('live{}','live0'),('live{}','frozen{}'),('pupil-live{}-8','pupil-live0-8')]:
            view=[]
            for g in [0,1,2,4,8,16,32]:
                left,right=[data[x.format(g)][:,:,0,2]*100 for x in (a,b)]
                diff=left-right
                d=np.column_stack((diff.mean(1),diff))
                lo,hi=np.quantile(boot@d,[.025,.975],axis=0)
                pair=[np.r_[z.mean(),z.mean(0)] for z in (left,right)]
                view.append(np.stack([d.mean(0),lo,hi,*pair],axis=1).round(7).tolist())
            views.append(view)
    return views
def b64(x):return base64.b64encode(np.ascontiguousarray(x).tobytes()).decode()
def build():
    OUT.mkdir(exist_ok=True)
    with np.load(ROOT/'vault'/'away.npz') as data:
        s=data['surface'][[0,4,8]][:,[0,2]]
    codes=np.load(ROOT/'results'/'live.npz')['codes'][:,-1]
    seeds=np.load(ROOT/'results'/'starts.npz')['exam']
    config=dict(views=figures(),tables=b64(s.astype('<f4')),weights=codes.tolist(),seeds=seeds.tolist())
    text=(HERE/'shell.html').read_text()
    for token,value in [('STYLE',(HERE/'app.css').read_text()),('DATA',json.dumps(config,separators=(',',':'))),
                        ('LOGIC',(HERE/'app.js').read_text())]:
        assert text.count('##'+token+'##')==1
        text=text.replace('##'+token+'##',value)
    (OUT/'index.html').write_text(text)
    (ROOT/'Second Seed.html').write_text(text)
    shutil.copyfile(HERE/'404.html',OUT/'404.html')
    assert {f.name for f in OUT.iterdir()}=={'index.html','404.html'}
    print('Notebook bytes',len(text.encode()))
if __name__=='__main__':build()
