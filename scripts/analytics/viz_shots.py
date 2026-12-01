import sys, json, cv2
from pathlib import Path
rep = json.load(open(sys.argv[1])); clip = sys.argv[2]
c = cv2.VideoCapture(clip); c.set(cv2.CAP_PROP_POS_MSEC, 60000); ok, f = c.read()
col = {"R1": (0, 0, 255), "R2": (0, 140, 255), "B1": (255, 0, 0), "B2": (255, 200, 0)}
for s in rep["shots"]:
    pts = [(int(p[1]), int(p[2])) for p in s["path"]]
    for a, b in zip(pts, pts[1:]):
        cv2.line(f, a, b, col[s["robot"]], 2)
    cv2.circle(f, pts[0], 6, col[s["robot"]], -1)
    cv2.putText(f, f'{s["speed_fps"]:.0f}', pts[-1], 0, 0.6, (255, 255, 255), 2)
for x, y, r in rep["target_zones"]:
    cv2.circle(f, (int(x), int(y)), int(r), (0, 255, 0), 2)
cv2.imwrite(sys.argv[3], cv2.resize(f, (1280, 720)), [cv2.IMWRITE_JPEG_QUALITY, 75])
