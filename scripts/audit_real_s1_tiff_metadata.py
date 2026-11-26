import csv,json
from pathlib import Path
import tifffile
root=Path('.')
splits=json.loads((root/'data/splits/real_s1_v1_split.json').read_text())['splits']; allowed=set(splits['train']+splits['val'])
results=[]
for r in csv.DictReader((root/'data/manifests/REAL_S1_V1.csv').open()):
 p=Path(r['image_abs_path']) if r['image_abs_path'] else None
 if r['sample_id'] not in allowed or p is None or not p.is_file():continue
 with tifffile.TiffFile(p) as t:
  page=t.pages[0]; tags={tag.name:str(tag.value)[:1200] for tag in page.tags.values() if tag.code in [270,33550,33922,34264,34735,34736,34737]}
  results.append({'sample_id':r['sample_id'],'shape':list(t.series[0].shape),'tags':tags,'geotiff_metadata':t.geotiff_metadata})
out=root/'reports/real_s1_visual_audit/original_tiff_metadata.json';out.write_text(json.dumps(results,indent=2,default=str))
print('Non-test originals inspected',len(results));print('With geotiff metadata',sum(bool(x['geotiff_metadata']) for x in results));print(json.dumps(results[:2],indent=2,default=str))
