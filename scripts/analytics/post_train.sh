#!/bin/bash
# After v0.5 training ends: holdout/val eval vs v0.4, then switch the Mac minis to v0.5 @960 in ~/cv5.
V4=/c/Users/mksus/Documents/Codex/2026-11-12/read/work/detector-v4
RUN=$V4/runs-v0.5.0/biobuzz-0.5.0-s960
PY=/c/Users/mksus/Documents/Codex/2026-11-12/read/work/train-gpu-venv/Scripts/python.exe
K=~/.ssh/dormlab_windows_ed25519
until grep -aqE "epochs completed|Traceback|Error" $V4/logs/train-v5.log; do sleep 120; done
echo "training ended $(date)"
cd $V4
for ds in data.yaml holdout-new.abs.yaml holdout-salk.abs.yaml holdout-shots.abs.yaml; do
  for w in "runs-v0.4.0/biobuzz-0.4.0/weights/best.pt 640" "$RUN/weights/best.pt 960"; do
    set -- $w
    $PY -B -c "
import os; os.environ['YOLO_OFFLINE']='True'
from ultralytics import YOLO
import json,sys
d='dataset/biobuzz-v4/$ds'
m=YOLO('$1').val(data=d, imgsz=$2, conf=0.25, batch=8, device=0, plots=False, verbose=False, split='val' if '$ds'=='data.yaml' else 'val')
print(json.dumps({'weights':'$1','imgsz':$2,'data':'$ds','mAP50':round(m.box.map50,4),'mAP50_95':round(m.box.map,4),'per_class_mAP50':[round(x,4) for x in m.box.ap50],'P':round(m.box.mp,4),'R':round(m.box.mr,4)}))
" 2>/dev/null | tail -1 >> eval/V050_EVAL.jsonl
  done
done
echo "eval done $(date)"
for hp in amelia@100.102.119.75 derek@100.64.169.42 lexie@100.77.36.51; do
  h=${hp%@*}
  scp -q -i $K $RUN/weights/best.pt $hp:cv/v050.pt
  ssh -i $K $hp "mkdir -p ~/cv5 && cp -R ~/cv/control_vision ~/cv/analyze.py ~/cv/mac_worker.py ~/cv/manifest.json ~/cv5/ && sed -e 's#/cv/mac_worker.py#/cv5/mac_worker.py#; s#/cv/v040.pt#/cv/v050.pt#; s#<string>640</string>#<string>960</string>#; s#<string>/Users/$h/cv</string>#<string>/Users/$h/cv5</string>#; s#/cv/worker#/cv5/worker#g' ~/Library/LaunchAgents/com.cv.worker.plist > /tmp/w5.plist && launchctl bootout gui/\$(id -u)/com.cv.worker; sleep 2; find ~/cv/clips -name '*.part' -delete; cp /tmp/w5.plist ~/Library/LaunchAgents/com.cv.worker.plist && launchctl bootstrap gui/\$(id -u) ~/Library/LaunchAgents/com.cv.worker.plist && echo switched $h"
done
echo "macs on v0.5 $(date)"
