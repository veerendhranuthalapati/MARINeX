"""Bounded real-data whole-scene classification pilot. Never reads TEST rasters."""
import sys,json,random,subprocess,time,argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.real_s1_eval_checkpoint import _load_trainer,_sha256
from ml.models.classifier import OilLookalikeClassifier
from ml.evaluation.scene_classification import scene_classification_metrics
from ml.evaluation.metrics import pixel_metrics_from_counts
from ml.evaluation.real_s1_val import load_table
from ml.utils.gpu_safety import GpuSafetyWatcher,load_policy,ThermalEmergency
LABELS={'no_oil':0,'oil':1,'lookalike':2}

def prepare_image(img):
    if img.ndim!=3 or img.shape[-1]!=2 or not np.isfinite(img).all():raise ValueError('invalid image')
    x=torch.from_numpy(np.ascontiguousarray(img)).permute(2,0,1)[None].float()
    # Fixed physical range, not fitted statistics. Identical TRAIN/VAL processing.
    return F.interpolate((x.clamp(-50,10)+50)/60,size=(256,256),mode='area')[0]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--experiment',required=True);ap.add_argument('--epochs',type=int,default=3);args=ap.parse_args()
    out=ROOT/'experiments/real_s1'/args.experiment;out.mkdir(parents=True,exist_ok=False)
    def log(s):
        print(s,flush=True)
        with (out/'training.log').open('a') as f:f.write(s+'\n')
    torch.manual_seed(42);np.random.seed(42);random.seed(42)
    rst=_load_trainer();splits=json.loads(rst.SPLIT_JSON.read_text())['splits']
    groups=[set(v) for v in splits.values()]
    assert all(not a&b for i,a in enumerate(groups) for b in groups[i+1:]),'split overlap'
    rows={r.sample_id:r for r in rst.available_rows(rst.MANIFEST_CSV)}
    cfg={'seed':42,'dataset':'REAL_S1_V1','epochs':args.epochs,'model':'OilLookalikeClassifier','labels':LABELS,'input':'whole image area-downsampled to 256; clip [-50,10], scale [0,1]','train_ids':splits['train'],'val_ids':splits['val'],'manifest_sha256':_sha256(rst.MANIFEST_CSV),'split_sha256':_sha256(rst.SPLIT_JSON),'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'test_evaluated':False,'scope':'scene gate feasibility; not region classifier, not deployment','gpu_safety':load_policy().as_dict()}
    (out/'config.json').write_text(json.dumps(cfg,indent=2));(out/'source.py').write_bytes(Path(__file__).read_bytes())
    (out/'working_diff.patch').write_text(subprocess.check_output(['git','diff'],cwd=ROOT,text=True),encoding='utf-8')
    data={}
    for split in ['train','val']:
        images=[];labels=[]
        for i,sid in enumerate(splits[split]):
            r=rows[sid];img,mask=rst._load_pair(r)
            if img is None or img.shape[:2]!=mask.shape:raise ValueError('pair mismatch '+sid)
            if not set(np.unique(mask)).issubset({0,1}):raise ValueError('invalid mask '+sid)
            if r.klass!='oil' and mask.any():raise ValueError('negative mask nonzero '+sid)
            images.append(prepare_image(img).half());labels.append(LABELS[r.klass])
            if i%100==0:log(f'prepare {split} {i+1}/{len(splits[split])}')
        data[split]=(torch.stack(images),torch.tensor(labels))
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    model=OilLookalikeClassifier(in_channels=2).to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    counts=torch.bincount(data['train'][1],minlength=3).float();weights=counts.sum()/(3*counts)
    lossfn=torch.nn.CrossEntropyLoss(weight=weights.to(dev))
    watch=GpuSafetyWatcher(load_policy(),log=log) if dev=='cuda' else None
    table=load_table(ROOT/'reports/real_s1_eval/full_20261105_slow_seed42/checkpoint_best/scenes.npz')
    lookup={sid:i for i,sid in enumerate(table['sample_id'])};order=[lookup[sid] for sid in splits['val']]
    ti=int(np.argmin(abs(table['thresholds']-.7)));basecounts=table['counts'][order,ti,:]
    best=-1;history=[]
    try:
        for epoch in range(1,args.epochs+1):
            model.train();x,y=data['train'];perm=torch.randperm(len(y));loss_sum=0
            for step,inds in enumerate(perm.split(4)):
                if watch:watch.check()
                xb=x[inds].float().to(dev);yb=y[inds].to(dev)
                if torch.rand(())<.5:xb=xb.flip(-1)
                if torch.rand(())<.5:xb=xb.flip(-2)
                opt.zero_grad();loss=lossfn(model(xb),yb);loss.backward();opt.step();loss_sum+=loss.item()*len(inds)
                if dev=='cuda':torch.cuda.synchronize()
                time.sleep(.1)
                if step%50==0:log(f'epoch {epoch} train step {step}/{len(perm)//4+1}')
            model.eval();pred=[]
            with torch.inference_mode():
                for xb in data['val'][0].split(4):
                    if watch:watch.check()
                    pred.append(model(xb.float().to(dev)).softmax(1).cpu().numpy());time.sleep(.1)
            p=np.concatenate(pred);summary=scene_classification_metrics(data['val'][1].numpy(),p)
            gates=[]
            for threshold in [0,.1,.2,.3,.4,.5,.6,.7,.8,.9]:
                gated=basecounts.copy();reject=p[:,1]<threshold
                gated[reject,2]+=gated[reject,0];gated[reject,3]+=gated[reject,1];gated[reject,:2]=0
                c=gated.sum(0);gates.append({'scene_oil_threshold':threshold,'segmentation_threshold':.7,'metrics':pixel_metrics_from_counts(*c),'oil_scenes_rejected':int(((data['val'][1].numpy()==1)&reject).sum())})
            rec={'epoch':epoch,'train_loss':loss_sum/len(y),'classification':summary,'gated_pixel_validation':gates,'test_evaluated':False}
            history.append(rec);(out/'metrics.json').write_text(json.dumps(history,indent=2))
            np.savez_compressed(out/f'val_epoch_{epoch}.npz',sample_ids=splits['val'],probabilities=p,labels=data['val'][1].numpy())
            payload={'model_state_dict':model.state_dict(),'optimizer':opt.state_dict(),'config':cfg,'epoch':epoch}
            torch.save(payload,out/'checkpoint_last.pt')
            if summary['oil_average_precision']>best:best=summary['oil_average_precision'];torch.save(payload,out/'checkpoint_best.pt')
            log('EPOCH '+json.dumps(rec))
        log('DONE: pilot complete; all results VAL only; archive source confounding remains unresolved')
    finally:
        if watch:watch.close()
if __name__=='__main__':
    try:main()
    except ThermalEmergency as e:print(str(e),flush=True);sys.exit(3)
