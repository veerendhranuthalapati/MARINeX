"""Read-only VAL false-alarm audit using saved counts and baseline probability maps."""
import sys,json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ml.data.real import storage
from ml.evaluation.real_s1_val import load_table
from scripts.real_s1_eval_checkpoint import _load_trainer
rst=_load_trainer()
out=ROOT/'reports/real_s1_visual_audit';out.mkdir(exist_ok=True,parents=True)
t=load_table(ROOT/'reports/real_s1_eval/full_20261105_slow_seed42/checkpoint_best/scenes.npz')
a=load_table(ROOT/'experiments/real_s1/a4_cropweight_20261106_seed42/val/epoch_03_scenes.npz')
assert np.array_equal(t['sample_id'],a['sample_id'])
sp=json.loads(rst.SPLIT_JSON.read_text())['splits']; val=set(sp['val'])
rows={r.sample_id:r for r in rst.available_rows(rst.MANIFEST_CSV) if r.sample_id in val}
ti=int(np.argmin(abs(t['thresholds']-.7)))
chosen=[]
for klass in ['lookalike','no_oil','oil']:
 inds=np.where(t['klass']==klass)[0]
 chosen.extend(sorted(inds,key=lambda i:int(t['counts'][i,ti,1]),reverse=True)[:2])
canvas=Image.new('RGB',(1280,6*285),(20,24,30)); d=ImageDraw.Draw(canvas)
records=[]
for rowidx,i in enumerate(chosen):
 sid=str(t['sample_id'][i]);assert sid in val
 img,gt=rst._load_pair(rows[sid]);assert img is not None
 pp=storage.data_root()/'processed/analysis/full_20261105_slow_seed42/val_probs_u8'/ (sid+'.npz')
 with np.load(pp) as z: p=z['p'].astype(float)/255
 rec={'sample_id':sid,'class':str(t['klass'][i]),'mask_values':np.unique(gt).tolist(),'baseline_fp_at_070':int(t['counts'][i,ti,1]),'a4_fp_at_070':int(a['counts'][i,ti,1]),'finite':bool(np.isfinite(img).all()),'channel_percentiles':[np.percentile(img[...,c],[0,2,50,98,100]).tolist() for c in range(2)]}
 records.append(rec)
 for c in range(5):
  if c<2:
   v=img[...,c];lo,hi=np.percentile(v,[2,98]); v=np.clip((v-lo)/max(hi-lo,1e-6)*255,0,255).astype('uint8'); panel=Image.fromarray(v).convert('RGB')
  elif c==2:panel=Image.fromarray((gt>0).astype('uint8')*255).convert('RGB')
  elif c==3:panel=Image.fromarray((p*255).astype('uint8')).convert('RGB')
  else:
   v=img[...,1];lo,hi=np.percentile(v,[2,98]); base=np.clip((v-lo)/max(hi-lo,1e-6)*255,0,255).astype('uint8'); rgb=np.stack([base]*3,-1);rgb[p>=.7]=[255,50,40];panel=Image.fromarray(rgb)
  canvas.paste(panel.resize((256,256)),(c*256,rowidx*285+29))
 d.text((3,rowidx*285+2),sid+' '+str(t['klass'][i])+' | ch0 | ch1 | true mask | probability | red=prediction>=0.70',fill='white')
 print(json.dumps(rec),flush=True)
canvas.save(out/'worst_false_alarms.png')
(out/'audit.json').write_text(json.dumps({'note':'VAL-only worst-case selection; probability maps quantized to 8-bit; display contrast separately scaled per channel; not a representative accuracy estimate','scenes':records},indent=2))
