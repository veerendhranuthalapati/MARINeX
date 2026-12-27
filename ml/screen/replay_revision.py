"""Exact A1 coordinates for the new TRAIN-only arms. No model or device use."""
import csv, os, random
from pathlib import Path
import numpy as np
root=Path(os.getenv('MARINEX_DATA_ROOT') or Path.home()/'marinex_data')/'processed/sentinel1'
report=Path('reports/screen_2026-12-25')
assert (report/'REVISION_2026-12-26.md').is_file()
train=[]
with (root/'cache_index.csv').open(encoding='utf-8-sig') as f:
 for row in csv.DictReader(f):
  if row['dataset_split']!='TRAIN':continue
  key=row['sample_id']
  assert row['source_record'] in ('8253899','8346860') and row['status']=='verified'
  assert Path(key).name==key and not any(x in key.lower() for x in ('test','locked','partiii','13761290','final'))
  train.append(row)
assert len(train)==1798
orders=[]
for e in range(1,13):
 order=list(range(len(train)))
 random.Random(42+e).shuffle(order)
 orders.append(np.argsort(order))
counts=np.zeros((2,12,4*len(train)),dtype='int64')
for i,row in enumerate(train):
 if row['class']!='oil':
  assert int(row['positive_pixels'])==0
  continue
 path=root/'cache'/(row['sample_id']+'.npz')
 assert path.resolve().is_relative_to((root/'cache').resolve())
 with np.load(path,allow_pickle=False) as f:y=f['mask']
 pp=np.flatnonzero(y)
 assert len(pp)==int(row['positive_pixels']) and y.shape==(2048,2048)
 for e,order in enumerate(orders,1):
  for j in range(4):
   ix=int(order[i])*4+j
   gen=random.Random(e*100000+ix)
   a,b=gen.randrange(1793),gen.randrange(1793)
   counts[1,e-1,ix]=y[a:a+256,b:b+256].sum()
   if len(pp) and gen.random()<.5:
    u,v=divmod(int(gen.choice(pp)),2048)
    a,b=[max(0,min(1792,z-128)) for z in (u,v)]
   counts[0,e-1,ix]=y[a:a+256,b:b+256].sum()
assert (counts[0,:4]>0).sum(axis=1).tolist()==[2128,2104,2078,2098]
with (report/'TRAIN_SAMPLING_2026-12-26.csv').open('x',newline='') as f:
 w=csv.writer(f)
 w.writerow(['arm','epoch','tiles','positive_tiles','positive_pixels','total_pixels','positive_fraction','bce_weight','constant_bce_optimum'])
 for name,arm in zip(['A1b','A1c'],counts):
  for e,v in enumerate([*arm,arm.ravel()],1):
   p=float(v.mean()/65536)
   w.writerow([name,e if e<=12 else 'all',v.size,int((v>0).sum()),int(v.sum()),v.size*65536,p,1,p])
  print(name,p)

