#!/bin/bash
# Calibration + sector map -> lock gate -> test sets -> publish -> figures.  Resumable (finished episodes are skipped).
set -e
W=${W:-/home/jovyan/softsort_yd}
R=$W/softsort-sim
RAW=$W/raw
ACTA=$W/train/act_Aqt/checkpoints/last/pretrained_model
ACTB=$W/train/act_Bqt/checkpoints/last/pretrained_model
CLF=$W/perception/cropnet.pt
NW=${NW:-6}
export MUJOCO_GL=egl HF_HUB_OFFLINE=1
cd $R
python3 scripts/evaluate.py $RAW --sets calib,sector --workers $NW --clf $CLF --act-a $ACTA --act-b $ACTB --gate /nonexistent
python3 scripts/calibrate_gate.py $RAW configs/gate.json
python3 scripts/evaluate.py $RAW --sets nominal,cloth,shift,unseen --workers $NW --clf $CLF --act-a $ACTA --act-b $ACTB --gate configs/gate.json
python3 scripts/write_env.py $RAW/ENV.json $ACTA $ACTB $CLF
python3 scripts/publish.py $RAW $W/results
python3 validate.py $W/results
for t in A B; do cp $W/train_${t}qt.log $W/eng/ 2>/dev/null || true; cp $W/data/softsort_${t}qt_summary.json $W/eng/demos_${t}qt_summary.json 2>/dev/null || true; done
python3 scripts/make_figures.py $W/results $W/eng $W/figures
echo PIPELINE_DONE
