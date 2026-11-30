import sys, pickle, glob, json
from pathlib import Path
sys.path.insert(0, '../control-vision')
m = {(r['event'], r['label']): r for r in json.load(open('data/manifest.json'))}
ok = tot = fin = 0
for p in glob.glob('sync/*/*/overlay/*/*.pkl'):
    p = Path(p); tl = pickle.load(open(p, 'rb'))
    if not tl.present: continue
    for a in ('red', 'blue'):
        n = sum(k for _, k in tl.steps(a + '_tips'))
        off = ((m.get((p.parent.name, p.stem)) or {}).get(a + '_score') or {}).get('tips')
        if off is None: continue
        tot += 1; ok += (n == off); fin += (tl.final(a + '_tips') == off)
print('tip steps sum == official:', ok, '/', tot, ' final == official:', fin, '/', tot)
