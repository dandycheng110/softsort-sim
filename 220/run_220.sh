#!/bin/bash
# Rerun the whole SoftSort-Sim exam (1,900 episodes) on this machine and compare it with the published results.
#
#   bash 220/run_220.sh            (run from the softsort_220 folder, inside the environment that has torch+ROCm)
#   NW=8 bash 220/run_220.sh       (more parallel workers)
#
# Writes only to softsort_220/raw_220/ .  Finished episodes are skipped, so it is safe to run again after a stop.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
TOP="$(dirname "${HERE}")"
SS="${TOP}/softsort-sim"
OUT="${TOP}/raw_220"
NW="${NW:-6}"
export MUJOCO_GL="${MUJOCO_GL:-egl}" HF_HUB_OFFLINE=1
mkdir -p "${OUT}"
exec > >(tee -a "${OUT}/run_220.log") 2>&1

echo "== start $(date '+%F %T %Z') on $(hostname)"
cd "${SS}" || exit 1

echo "== 1/4 environment"
python3 "${HERE}/check_env.py" "${SS}" "${OUT}/env_220.json" || { echo "STOP: environment check failed (see lines marked NG)"; exit 1; }

echo "== 2/4 re-verify the published results (no GPU)"
python3 validate.py results || { echo "STOP: published results do not verify"; exit 1; }

ACTA="${SS}/models/act_A"
ACTB="${SS}/models/act_B"
CLF="${SS}/models/crop_classifier/cropnet.pt"
T0=$(date +%s)
echo "== 3/4 rerun the exam with the same settings as the cloud run"
# same two calls as scripts/run_eval_pipeline.sh: calibration + sector map without the gate, then the test sets with the locked gate
python3 scripts/evaluate.py "${OUT}" --sets calib,sector --workers "${NW}" --clf "${CLF}" --act-a "${ACTA}" --act-b "${ACTB}" --gate /nonexistent
python3 scripts/evaluate.py "${OUT}" --sets nominal,cloth,shift,unseen --workers "${NW}" --clf "${CLF}" --act-a "${ACTA}" --act-b "${ACTB}" --gate configs/gate.json
echo "== exam wall time: $(( $(date +%s) - T0 )) s"

echo "== 4/4 compare with the published results"
python3 "${HERE}/compare_220.py" "${SS}/results" "${OUT}" "${OUT}/compare_220.json"
RC=$?
echo "== end $(date '+%F %T %Z')  (compare exit code ${RC}; 0 = every episode rerun)"
exit ${RC}
