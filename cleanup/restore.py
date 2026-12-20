"""Undo only the listed cleanup edits. Run without --apply for a dry run."""
import hashlib, os, sys, subprocess
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])
hashes={'README.md': 'ba37aaf59d394f224286eeb770bb6e031e3a949c26e51b0381182792eefb5900', 'docs/CURRENT_STATE.md': 'b43225b9737a53d93580d285cac939095857e8bde6df0c780e02bdb5c725880c', '.gitignore': '635980f8083a3a37c5ed287f0bf3a3e3413a2b16c9896ab72d5c5029096224b0', 'docs/INDEX.md': 'd66f92767ae1b7c63390bb9c653714d2333f993d05d73bd858f9c868d4185db5', 'archive/README.md': 'd967533bcdbaed81595aec0c41fe0877c92addc6497f9bc0f295e5ec78235a03', 'archive/docs/ML_V2_PILOT_REPORT.md': '2512a2f339ee0fde6ce0a0c7043a48eedf8b955ed832e5eb0f54f3d3267aaabe', 'archive/docs/ML_V2_PHASE05_REPORT.md': 'a316f937081f3639949018ce958914c02797a21d1ec1badbe22a2f29dbc3cf97', 'archive/docs/ML_V2_PHASE013_FULL_VALIDATION_REPORT.md': '8d9561273d02bf5cba8a9a7dd8d81a5d7ea7e36c9a7d8dcbe41882df9cba8332', 'archive/docs/ML_V3_PHASE018_RECALL_EXPERIMENT_PREP.md': '32d51e844c2baf75b8edccf968c9acdabc3a0f73525506876045d77e382568dc', 'archive/docs/ML_V3_SMALL_SLICK_TRACK_HANDOFF.md': 'dc23ee49029a5b0d8881ec013f671281c340f33fa71f80ea7ed4fc6a38fd79f5', 'archive/_pending_delete/frontend/src/pages/InvestigationPage.tsx': 'c2951770391be3642698763c577d037c1c08d35ff70eb263bf5cfe02f38008ce', 'experiments/real_s1/INDEX.md': '6db600ce9a8f96404cfd20a952ca744f1fa2bdc6d0376ece280a5460868a8f2e'}
original={'README.md': '615a0b92d4e3d85491a7e1d127638f1de3c2173bc749324fd9282650c677f0d1', 'docs/CURRENT_STATE.md': '3b879adc00710f8c6b38582ba1a4b75905757cf692d0b15d4080f647fe369888', '.gitignore': 'd39082c32ba75a2ec59f6c0e13c3a28f0387d69b97304e0bb99f27467bc29e98', 'docs/PROJECT_STATUS.md': 'e5847b6533fe08824d2e4751f989a29c5dbd915c9072d658eecaecee89e7fd02', 'frontend/src/pages/ScenesPage.tsx': '456d4ac6597f15fbc4133c52a654eb824bf73c3c8fbdc898378e5c8d8a562ed7', 'docs/ML_V2_PILOT_REPORT.md': '2512a2f339ee0fde6ce0a0c7043a48eedf8b955ed832e5eb0f54f3d3267aaabe', 'docs/ML_V2_PHASE05_REPORT.md': 'a316f937081f3639949018ce958914c02797a21d1ec1badbe22a2f29dbc3cf97', 'docs/ML_V2_PHASE013_FULL_VALIDATION_REPORT.md': '002ac2c6dc151ba197aa89b0c94af0a578a49505d0320a729407c205766f90a9', 'docs/ML_V3_PHASE018_RECALL_EXPERIMENT_PREP.md': '60c70293b1896007051fed28689a44866071da921c1463a34cfbc67dfd06cb46', 'docs/ML_V3_SMALL_SLICK_TRACK_HANDOFF.md': 'dc23ee49029a5b0d8881ec013f671281c340f33fa71f80ea7ed4fc6a38fd79f5', 'frontend/src/pages/InvestigationPage.tsx': 'c2951770391be3642698763c577d037c1c08d35ff70eb263bf5cfe02f38008ce'}
moves=[('docs/ML_V2_PILOT_REPORT.md', 'archive/docs/ML_V2_PILOT_REPORT.md'), ('docs/ML_V2_PHASE05_REPORT.md', 'archive/docs/ML_V2_PHASE05_REPORT.md'), ('docs/ML_V2_PHASE013_FULL_VALIDATION_REPORT.md', 'archive/docs/ML_V2_PHASE013_FULL_VALIDATION_REPORT.md'), ('docs/ML_V3_PHASE018_RECALL_EXPERIMENT_PREP.md', 'archive/docs/ML_V3_PHASE018_RECALL_EXPERIMENT_PREP.md'), ('docs/ML_V3_SMALL_SLICK_TRACK_HANDOFF.md', 'archive/docs/ML_V3_SMALL_SLICK_TRACK_HANDOFF.md'), ('frontend/src/pages/InvestigationPage.tsx', 'archive/_pending_delete/frontend/src/pages/InvestigationPage.tsx')]
edited=['README.md', 'docs/CURRENT_STATE.md', '.gitignore']
deleted={'docs/PROJECT_STATUS.md': '9fdd17aed338997f379d9b49801b62eb926708fa', 'frontend/src/pages/ScenesPage.tsx': 'faeb237f0554aec170def53d5cb7c69eb5398bc7'}

def digest(b):return hashlib.sha256(b).hexdigest()
def require(condition, path):
    if not condition:raise SystemExit('Refusing to overwrite or remove changed work: '+str(path))
def git(*args):
    return subprocess.check_output(['git','--no-optional-locks',*args],text=True).strip()
apply = sys.argv[1:] == ['--apply']
for name,expected in deleted.items():
    require(not os.path.lexists(name) and not git('ls-files','--',name) and git('rev-parse','HEAD:'+name)==expected,name)
for name,expected in hashes.items():
    if not apply and name.startswith('experiments/'):continue
    p=Path(name)
    require(p.resolve()==Path.cwd()/p and p.is_file() and digest(p.read_bytes())==expected,p)
for src,dst in moves:
    require(not os.path.lexists(src) and Path(src).resolve()==Path.cwd()/src,src)
    require(digest(Path(dst).read_bytes().replace(b'](../../docs/ML_',b'](./ML_'))==original[src],dst)
for name in edited:
    require(digest(Path('cleanup/raw/originals',name+'.txt').read_bytes())==original[name],name)
if not apply:
    print('Dry run passed. The new experiment index will be hash-checked only on --apply.')
    sys.exit(0)
for name in deleted:
    subprocess.run(['git','restore','--staged','--worktree','--',name],check=True)
for src,dst in moves:
    p=Path(dst)
    if digest(p.read_bytes())!=original[src]:
        p.write_bytes(p.read_bytes().replace(b'](../../docs/ML_',b'](./ML_'))
    p.rename(src)
for name in edited:
    Path(name).write_bytes(Path('cleanup/raw/originals',name+'.txt').read_bytes())
for name in ['archive/README.md','docs/INDEX.md','experiments/real_s1/INDEX.md']:
    if name in hashes:Path(name).unlink()
print('Restored the listed files. The audit and any regenerated caches remain.')
