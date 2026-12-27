"""VAL-only aggregation. Use the project's NumPy metrics without optional sklearn."""
import ast
from pathlib import Path
from typing import Dict
import numpy as np

def roc_auc_score(t,s):
    # Exact pairwise ranking with half credit for tied scores.
    diff=s[t==1,None]-s[t==0]
    return float(((diff>0)+0.5*(diff==0)).mean())

tree=ast.parse(Path('ml/evaluation/metrics.py').read_text(encoding='utf-8-sig'))
names={'precision_recall_from_count_table','average_precision_from_counts','pixel_metrics_from_counts','scene_score_auc'}
tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
assert len(tree.body)==len(names)
exec(compile(tree,'ml/evaluation/metrics.py','exec'))

class Val:
    def __init__(self):
        self.hist=np.zeros((2,15361),dtype=np.int64)
        self.fp=0
        self.neg=0
        self.scenes=[]

    def add(self,cls,p,y,score):
        if not np.isfinite(p).all() or not np.isfinite(score):
            raise FloatingPointError('nonfinite VAL')
        if y is not None:
            mask=y.ravel().astype(bool)
            codes=p.ravel().astype(np.float16).view(np.uint16)
            self.hist[0]+=np.bincount(codes,minlength=15361)
            self.hist[1]+=np.bincount(codes[mask],minlength=15361)
            if cls==1:
                self.fp+=int(((p.ravel()>=.5)&~mask).sum())
                self.neg+=int((~mask).sum())
        self.scenes.append((cls,float(score)))

    def result(self):
        totals,tp=np.cumsum(self.hist[:,::-1],axis=1)[:,::-1]
        fp=totals-tp
        counts=np.stack([tp,fp,tp[0]-tp,fp[0]-fp],axis=1)
        cls,s=np.array(self.scenes).T
        y=cls==0
        use=cls!=2
        return dict(ap=average_precision_from_counts(counts),
                    auc=scene_score_auc(y[use],s[use]),all_auc=scene_score_auc(y,s),
                    all_accuracy=float(((s>=.5)==y).mean()),
                    scene_fpr=float((s[cls==1]>=.5).mean()),
                    fpr=pixel_metrics_from_counts(0,self.fp,0,self.neg-self.fp)['false_positive_rate'],
                    scenes=len(cls),pixels=int(totals[0]))

