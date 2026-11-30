import sys, json, pickle
from pathlib import Path as _P
_HERE = _P(__file__).resolve()
for _p in (_HERE.parents[2] / "control-vision", _HERE.parents[2], _HERE.parent):  # analytics-v1 copy, repo, scripts
    sys.path.insert(0, str(_p))
from control_vision.analytics import engine, report
from analyze import analyze
engine.MIN_SHOT_SPEED_FPS, engine.MIN_RISE_DIAM, report.ZONE_RADIUS_FRAC, engine.MIN_FLIGHT_PTS = [float(x) for x in sys.argv[3:6]] + [int(sys.argv[6])]
r = analyze(sys.argv[1], None, pickle.load(open(sys.argv[2], 'rb')))
t0, t1 = 108, 117
print('shots in window', [(round(s['t_start'], 1), s['robot'], s['outcome'], s['speed_fps']) for s in r['shots'] if t0 <= s['t_start'] <= t1])
print({k: (v['shots'], v['hive_shots']) for k, v in r['robots'].items()})
json.dump(r, open('win.json', 'w'), default=float)
