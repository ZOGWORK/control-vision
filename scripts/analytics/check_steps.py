import sys, pickle, glob, json
from pathlib import Path
from pathlib import Path as _P
_HERE = _P(__file__).resolve()
for _p in (_HERE.parents[2] / "control-vision", _HERE.parents[2], _HERE.parent):  # analytics-v1 copy, repo, scripts
    sys.path.insert(0, str(_p))
ROOT = _HERE.parents[1] if (_HERE.parents[1] / "data").exists() else _HERE.parents[3] / "analytics-v1"  # copy / repo
m = {(r['event'], r['label']): r for r in json.load(open(ROOT / 'data' / 'manifest.json'))}
ok = tot = fin = live = 0
for p in glob.glob(str(ROOT / 'sync' / '*' / '*' / 'overlay' / '*' / '*.pkl')):
    from control_vision.analytics.io import load_overlay
    p = Path(p); tl = load_overlay(p)
    if tl is None:
        print('skip unreadable overlay', p); continue
    if not tl.present: continue
    for a in ('red', 'blue'):
        n = sum(k for _, k in tl.steps(a + '_tips'))
        n_live = sum(k for _, k in tl.live_steps(a + '_tips'))  # what reports count
        off = ((m.get((p.parent.name, p.stem)) or {}).get(a + '_score') or {}).get('tips')
        if off is None: continue
        tot += 1; ok += (n == off); fin += (tl.final(a + '_tips') == off); live += (n_live == off)
print('tip steps sum == official:', ok, '/', tot, ' live steps (reports) == official:', live, '/', tot,
      ' final == official:', fin, '/', tot)
