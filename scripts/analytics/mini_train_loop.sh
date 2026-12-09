#!/bin/bash
# Detector training on a Mac mini (Apple MPS), with no one watching.
#
#   perl -MPOSIX -e 'setsid(); exec @ARGV' /bin/bash mini_train_loop.sh NAME > loop.out 2>&1 < /dev/null &
#
# WORK (default ~/cvtrain) holds:
#   code/            scripts/analytics + control_vision (git archive of the repo)
#   models/          v050.pt (teacher and starting weights), cells-v1.pt
#   human/           the human-checked split: images/{train,val}, labels/{train,val} (never the holdout)
#   au-data/         frames/EV/Q/*.jpg and cells/ synced from the analysis folders
#
# Optional: IMGSZ, BATCH, EPOCHS, LR0, PSEUDO (reuse another run's pseudo-label folder; au-data is then not needed).
#
# Once: label au-data/frames with the teacher (pseudo-NAME/). Then train NAME from the starting weights on the
# human split plus those labels, and resume it from last.pt whenever the process is gone and the run is not
# finished. Every action goes to WORK/loop.log. Frames, labels and weights stay on this machine.
NAME="${1:?run name}"
WORK="${WORK:-$HOME/cvtrain}"
PY="${PY:-$HOME/cv/.venv/bin/python}"
TEACHER="${TEACHER:-$WORK/models/v050.pt}"
STUDENT="${STUDENT:-$WORK/models/v050.pt}"
EXCLUDE="${EXCLUDE:-USAZFLQ,USWASAM1}"
DEVICE="${DEVICE:-mps}"
IMGSZ="${IMGSZ:-960}"     # train and validate at this input size
BATCH="${BATCH:-4}"
PSEUDO_GIVEN="${PSEUDO:-}"
PSEUDO="${PSEUDO:-$WORK/pseudo-$NAME}"   # an existing pseudo-label set (from another run) is reused as is; labelling
                                         # always runs at pseudo_dataset.py's own size (960), whatever IMGSZ is
S="$WORK/code/scripts/analytics"
cd "$WORK" || exit 1
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$WORK/loop.log"; }

case "$PSEUDO" in /*) ;; *) PSEUDO="$WORK/$PSEUDO" ;; esac   # the data YAML needs an absolute path
if [ -n "${PSEUDO_GIVEN:-}" ] && [ ! -f "$PSEUDO/pseudo_manifest.csv" ]; then
  log "PSEUDO=$PSEUDO has no pseudo_manifest.csv (still labelling, or copied in part); not labelling into it"; exit 1
fi
if [ ! -f "$PSEUDO/pseudo_manifest.csv" ]; then
  log "labelling $(find au-data/frames -name '*.jpg' | wc -l | tr -d ' ') frames with $TEACHER"
  "$PY" "$S/pseudo_dataset.py" au-data/frames au-data "$TEACHER" "$PSEUDO" --exclude "$EXCLUDE" --tta \
    --cell-model "$WORK/models/cells-v1.pt" --device "$DEVICE" >> "$WORK/loop.log" 2>&1 || { log "labelling failed"; exit 1; }
fi
YAML="$WORK/$NAME.data.yaml"
printf 'path: %s\ntrain:\n  - images/train\n  - %s\nval: images/val\nnames:\n  0: robot\n  1: yellow_pollen\n  2: red_nectar\n  3: blue_nectar\n' \
  "$WORK/human" "$PSEUDO/images" > "$YAML"

ARGS=("$YAML" runs --name "$NAME" --model "$STUDENT" --epochs "${EPOCHS:-100}" --lr0 "${LR0:-0.002}" --device "$DEVICE"
      --imgsz "$IMGSZ" --batch "$BATCH")
log "watcher started for $NAME (teacher $TEACHER, start $STUDENT, imgsz $IMGSZ, batch $BATCH, labels $PSEUDO)"
restarts=0
while true; do
  if pgrep -f "train_v7.py .*--name $NAME" > /dev/null; then restarts=0; sleep 120; continue; fi
  if [ -f "runs/$NAME.record.json" ] && grep -q '"finished"' "runs/$NAME.record.json"; then
    log "$NAME finished"; exit 0
  fi
  if [ "$restarts" -ge 5 ]; then log "$NAME died 5 times in a row; waiting 30 min"; restarts=0; sleep 1800; fi
  restarts=$((restarts + 1))
  log "$NAME not running and not finished: starting/resuming (try $restarts)"
  # No nohup: the loop already runs in its own session (setsid), and on macOS nohup without a console ("can't
  # detach from console") left the run dead before its first line of output.
  "$PY" -u "$S/train_v7.py" "${ARGS[@]}" --resume >> "$WORK/$NAME.log" 2>&1 < /dev/null &
  sleep 300
done
