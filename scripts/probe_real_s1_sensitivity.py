"""Bounded VAL-only sensitivity probe; diagnostic perturbations, not benchmark gains."""
import sys,json,hashlib,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.real_s1_eval_checkpoint import _load_trainer,_sha256
from ml.evaluation.metrics import confusion_counts,pixel_metrics_from_counts
from ml.utils.gpu_safety import GpuSafetyWatcher,load_policy
from ml.data.real import storage

def main():
 rst=_load_trainer(); out=ROOT/'reports/real_s1_visual_audit';out.mkdir(parents=True,exist_ok=True)
 scenes=json.loads((out/'audit.json').read_text())['scenes']
 val=set(json.loads(rst.SPLIT_JSON.read_text())['splits']['val'])
 rows={r.sample_id:r for r in rst.available_rows(rst.MANIFEST_CSV) if r.sample_id in val}
 ckpath=ROOT/'experiments/real_s1/full_20261105_slow_seed42/checkpoints/checkpoint_best.pt'
 sha=_sha256(ckpath);ck=torch.load(ckpath,map_location='cpu',weights_only=False)
 model=rst.build_model('unet',in_channels=2,num_classes=1,base_features=32)
 model.load_state_dict(ck['model_state_dict']);dev='cuda' if torch.cuda.is_available() else 'cpu';model.to(dev).eval()
 watcher=GpuSafetyWatcher(load_policy(),log=lambda x:print(x,flush=True)) if dev=='cuda' else None
 def infer(x):
  if watcher:watcher.check()
  with torch.inference_mode():p=model(torch.from_numpy(np.ascontiguousarray(x)).permute(2,0,1)[None].float().to(dev)).sigmoid()[0,0].cpu().numpy()
  time.sleep(.2);return p
 result=[]
 try:
  for s in scenes:
   sid=s['sample_id'];assert sid in val
   img,gt=rst._load_pair(rows[sid]);assert img is not None
   # Fixed inner tile: positive-rich for oil, central for negatives. Diagnostic only.
   y,x=768,768
   if s['class']=='oil':
    cand=[(int(gt[j:j+256,k:k+256].sum()),j,k) for j in range(256,1537,256) for k in range(256,1537,256)]
    _,y,x=max(cand)
   crop=img[y:y+256,x:x+256];target=gt[y:y+256,x:x+256]>0
   versions={'original':crop,'minus_3db':np.clip(crop-3,-50,10),'plus_3db':np.clip(crop+3,-50,10)}
   predictions={k:infer(v) for k,v in versions.items()}
   # Same target pixels viewed with a 128px halo; tests context/border sensitivity.
   predictions['halo128']=infer(img[y-128:y+384,x-128:x+384])[128:384,128:384]
   for name,p in predictions.items():
    counts=confusion_counts(target,p>=.7)
    rec={'sample_id':sid,'class':s['class'],'variant':name,'crop_yx':[y,x],'counts':counts,'metrics':pixel_metrics_from_counts(**counts),'mean_probability':float(p.mean()),'mean_abs_change_from_original':float(abs(p-predictions['original']).mean())}
    result.append(rec);print(json.dumps(rec),flush=True)
 finally:
  if watcher:watcher.close()
 assert _sha256(ckpath)==sha
 metadata_path=storage.data_root()/'manifests/zenodo/zenodo_records.json'
 metadata={}
 if metadata_path.exists():
  raw=metadata_path.read_text(encoding='utf-8');metadata={'path':str(metadata_path),'mentions':[raw[max(0,i-100):i+200] for word in ['polarization','polarisation','VV','VH'] if (i:=raw.find(word))>=0]}
 (out/'sensitivity.json').write_text(json.dumps({'checkpoint_sha256':sha,'scope':'six selected VAL scenes, one crop each; not representative. dB shifts are sensitivity probes, not approved preprocessing. Halo changes context and boundary placement together.','results':result,'local_source_metadata':metadata},indent=2))
if __name__=='__main__':main()
