from scan import *
from hashlib import sha256
from collections import defaultdict
import json
def digest(r):
 path=root/'cache'/(r['sample_id']+'.npz')
 assert path.resolve().is_relative_to((root/'cache').resolve())
 with zipfile.ZipFile(path) as z:
  x=np.load(io.BytesIO(z.read('img.npy')),allow_pickle=False)
 assert x.shape==(2048,2048,2)
 # Same float32 values as loader before clipping. Include both channels, no labels.
 x=x.astype('<f4')
 tiles=x.reshape(8,256,8,256,2).transpose(0,2,1,3,4).copy().reshape(64,256,256,2)
 return [sha256(t).digest() for t in tiles]
if __name__=='__main__':
 sets={k:defaultdict(list) for k in ('TRAIN','VAL')}
 for i,r in enumerate(rows()):
  for j,h in enumerate(digest(r)):
   sets[r['dataset_split']][h].append([r['sample_id'],j//8,j%8])
  if i%250==0:print(i,flush=True)
 a,b=sets.values()
 matches=[dict(train=a[h],val=b[h]) for h in sorted(a.keys()&b.keys())]
 repeated=[k for k,v in a.items() if len(v)>1]
 print(len(a),len(b),len(matches),len(repeated))
 with (out/'tile_overlap.json').open('x') as f:
  json.dump(dict(unique_train=len(a),unique_val=len(b),matches=matches),f)

