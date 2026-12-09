#!/bin/bash
# Learned shot model on a Mac mini, with no one watching.
#
#   perl -MPOSIX -e 'setsid(); exec @ARGV' /bin/bash shot_model_loop.sh > shot_loop.out 2>&1 < /dev/null &
#
# WORK (default ~/cvshot) holds:
#   code/              scripts/analytics + control_vision (git archive of the repo)
#   shots_hand.npz     shot_model_data.py output for the hand-labelled matches (+ the solo practice videos)
# DETS (default ~/cv5/dets) holds unlabelled matches' detections (<EV>/<Q>.npz).
#
# 1. Pseudo-label every unlabelled match outside the labelled events (one shard per match; done shards are kept).
# 2. Train and score each config in CONFIGS below (a run with a report.json is done and skipped).
# A step that exits with an error is started again (pseudo-labelling up to 5 times, each config 3); every action goes to WORK/shot_loop.log. Detections, shards and models stay here.
WORK="${WORK:-$HOME/cvshot}"
DETS="${DETS:-$HOME/cv5/dets}"
PY="${PY:-$HOME/cv/.venv/bin/python}"
DEVICE="${DEVICE:-mps}"
WORKERS="${WORKERS:-6}"
S="$WORK/code/scripts/analytics"
cd "$WORK" || exit 1
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$WORK/shot_loop.log"; }
export PYTHONPATH="$WORK/code:$S"

# one copy at a time: a second loop would write the same shards and runs
LOCK="$WORK/.shot_loop.lock"
if ! mkdir "$LOCK" 2>/dev/null; then
  if kill -0 "$(cat "$LOCK/pid" 2>/dev/null)" 2>/dev/null; then log "another shot loop is running; exiting"; exit 1; fi
  log "stale lock; taking it"
fi
echo $$ > "$LOCK/pid.$$" && mv "$LOCK/pid.$$" "$LOCK/pid"
trap 'rm -rf "$LOCK"' EXIT

# the labelled events: never pseudo-labelled, so a held-out fold never sees its own event
EXCLUDE=$("$PY" -c "import json,numpy as np; z=np.load('shots_hand.npz'); print(','.join(sorted({m['match'].split('/')[0] for m in json.loads(str(z['meta']))} - {'solo'})))")
if [ -z "$EXCLUDE" ]; then log "no labelled events read from shots_hand.npz; exiting"; exit 1; fi
log "shot loop started (dets $DETS, exclude $EXCLUDE)"

tries=0
until "$PY" -u "$S/shot_model_data.py" pseudo --pseudo "$DETS" --exclude "$EXCLUDE" --workers "$WORKERS" \
      >> "$WORK/pseudo.log" 2>&1 < /dev/null; do
  tries=$((tries + 1))
  if [ "$tries" -ge 5 ]; then log "pseudo-labelling failed 5 times; going on with the shards there are"; break; fi
  log "pseudo-labelling stopped (try $tries); starting again in 60 s"; sleep 60
done
SHARDS=$(ls pseudo/*.npz 2>/dev/null | grep -vc tmp)
log "pseudo-labelling done: $SHARDS shards"

# name|arguments: hand labels only, then pseudo-labels at several weights, then longer training
CONFIGS=(
  "hand_e80|--epochs 80 --seeds 5"
  "pseudo_w03_e40|--epochs 40 --seeds 5 --pseudo pseudo --pseudo-weight 0.3"
  "pseudo_w01_e40|--epochs 40 --seeds 5 --pseudo pseudo --pseudo-weight 0.1"
  "pseudo_w1_e40|--epochs 40 --seeds 5 --pseudo pseudo --pseudo-weight 1.0"
  "pseudo_w03_e80|--epochs 80 --seeds 5 --pseudo pseudo --pseudo-weight 0.3"
)
for c in "${CONFIGS[@]}"; do
  name=${c%%|*}; args=${c#*|}
  case "$args" in *--pseudo*) if [ "$SHARDS" -eq 0 ]; then log "$name: no pseudo shards; skipped"; continue; fi ;; esac
  tries=0
  while [ ! -f "runs/$name/report.json" ]; do
    if [ "$tries" -ge 3 ]; then log "$name failed 3 times; going on"; break; fi
    tries=$((tries + 1)); log "$name: training (try $tries)"
    # shellcheck disable=SC2086
    "$PY" -u "$S/shot_model_train.py" shots_hand.npz "runs/$name" --device "$DEVICE" $args >> "$WORK/runs_$name.log" 2>&1 < /dev/null
  done
  [ -f "runs/$name/report.json" ] && log "$name: $("$PY" -c "import json; r=json.load(open('runs/$name/report.json')); m=r['cv']['model']; print('cv recall', m['recall'], 'precision', m['precision'], 'made recall', m['made_recall'], 'made precision', m['made_precision'])")"
done
log "all configs done"
