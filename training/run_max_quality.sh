#!/usr/bin/env bash
# Max-quality distillation run on ONE Verda multi-GPU instance (4x or 8x H100), with a budget guard.
#
#   1  profiles      200 synthetic rubrics (20 reserved as unseen-rubric eval set)
#   2  trial         teacher on ~200 pairs x3 samples -> STOP for a human quality check
#   3  label         teacher labels ~36k pairs x3 samples (self-consistency)
#   4  split         doc_id split 90/5/5 + noisy-label filter (train/val only)
#   5  train7b       LoRA Qwen2.5-7B-Instruct
#   6  train14b      LoRA Qwen2.5-14B-Instruct
#   7  eval1         base vs 7B vs 14B on held-out postings AND unseen rubrics
#   8  active        7B/14B disagreement on new train-split pairs -> teacher labels the hardest
#   9  retrain       retrain the winning size on train + hard pairs
#  10  final         final benchmark table + Hugging Face model card
#  11  merge         merge LoRA -> bf16 model ready for MLX 4-bit conversion on the Mac
#
# Usage (on the Verda node, inside the repo):
#   pip install -r training/requirements-gpu.txt
#   PRICE_EUR_PER_GPU_H=3.0 BUDGET_EUR=550 bash training/run_max_quality.sh            # runs until the trial gate
#   touch runs/maxq/APPROVE_TRIAL && bash training/run_max_quality.sh                   # continue after checking trial
#   STAGES="eval1" bash training/run_max_quality.sh                                    # (re)run selected stages
#
# Every stage is idempotent (marker files in $RUN_DIR/.done/), the teacher labeling resumes by pair_id,
# and the vLLM teacher server is only alive during labeling stages (killed on exit/Ctrl-C).
# Cost ledger: $RUN_DIR/budget.tsv. A stage is refused if spent + its estimate would exceed BUDGET_EUR.
#
# !! Billing continues while the instance exists. When the script prints DONE, download the outputs and
# !! DELETE the instance in the Verda dashboard (a shut-down instance may still be billed for storage).
set -euo pipefail

cd "$(dirname "$0")/.."
REPO=$(pwd)

# ---------------------------------------------------------------- configuration (override via env)
RUN_DIR=${RUN_DIR:-runs/maxq}
CORPUS=${CORPUS:-corpus_merged.jsonl}
FEED=${FEED:-data/latest_jobs.json}
HISTORY=${HISTORY:-data/history_index.json}
SEED=${SEED:-7}

TEACHER=${TEACHER:-Qwen/Qwen2.5-72B-Instruct}
TEACHER_MAX_LEN=${TEACHER_MAX_LEN:-8192}
SAMPLES=${SAMPLES:-3}
PROFILES=${PROFILES:-200}
HOLDOUT_PROFILES=${HOLDOUT_PROFILES:-20}
PAIRS_PER_DOC=${PAIRS_PER_DOC:-18}
MAX_PAIRS=${MAX_PAIRS:-36000}
TRIAL_PAIRS=${TRIAL_PAIRS:-200}
MAX_SCORE_STD=${MAX_SCORE_STD:-12}
MIN_GATE_AGREEMENT=${MIN_GATE_AGREEMENT:-0.67}

BASE_7B=${BASE_7B:-Qwen/Qwen2.5-7B-Instruct}
BASE_14B=${BASE_14B:-Qwen/Qwen2.5-14B-Instruct}
EPOCHS=${EPOCHS:-1.5}
ACTIVE_PER_DOC=${ACTIVE_PER_DOC:-6}
ACTIVE_TOP=${ACTIVE_TOP:-4000}
# 14B must beat 7B by this many MAE points on unseen rubrics to be worth ~2x slower scoring on the Mac.
MIN_14B_GAIN=${MIN_14B_GAIN:-1.0}

PRICE_EUR_PER_GPU_H=${PRICE_EUR_PER_GPU_H:-3.0}
BUDGET_EUR=${BUDGET_EUR:-550}
STAGES=${STAGES:-"profiles trial label split train7b train14b eval1 active retrain final merge"}
HF_REPO_ID=${HF_REPO_ID:-YOUR_HF_USER/nordic-job-scorer-mlx-4bit}

NGPU=${NGPU:-$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')}
[ "${NGPU:-0}" -ge 1 ] || { echo "No GPUs visible (nvidia-smi). Run this on the Verda node." >&2; exit 1; }
TP=$(( NGPU >= 8 ? 8 : (NGPU >= 4 ? 4 : NGPU) ))

# Estimated GPU-hours per stage (whole-instance billing is applied on top: est * NGPU / 4 for 4x-based estimates).
est_gpu_h() {
  case $1 in
    profiles|split) echo 0.1 ;; trial) echo 4 ;; label) echo 40 ;; train7b) echo 7 ;; train14b) echo 14 ;;
    eval1) echo 4 ;; active) echo 12 ;; retrain) echo 14 ;; final) echo 2 ;; merge) echo 1 ;; *) echo 1 ;;
  esac
}

mkdir -p "$RUN_DIR/.done" "$RUN_DIR/logs"
LEDGER="$RUN_DIR/budget.tsv"
[ -f "$LEDGER" ] || printf "stage\tseconds\tgpus\teur\n" > "$LEDGER"
PY=${PY:-python}

log() { printf '\n[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }

spent_eur() { awk -F'\t' 'NR>1 {s+=$4} END {printf "%.2f", s+0}' "$LEDGER"; }

budget_check() {
  local stage=$1 est
  est=$(awk -v h="$(est_gpu_h "$stage")" -v p="$PRICE_EUR_PER_GPU_H" -v n="$NGPU" 'BEGIN{printf "%.2f", h*p*(n/4.0 > 1 ? n/4.0 : 1)}')
  local spent; spent=$(spent_eur)
  if awk -v s="$spent" -v e="$est" -v b="$BUDGET_EUR" 'BEGIN{exit !(s+e>b)}'; then
    echo "BUDGET GUARD: stage '$stage' (est EUR $est) + spent EUR $spent > BUDGET_EUR $BUDGET_EUR. Raise BUDGET_EUR to continue." >&2
    exit 3
  fi
  log "stage $stage: est EUR $est, spent so far EUR $spent / $BUDGET_EUR"
}

record() {
  local stage=$1 secs=$2
  awk -v st="$stage" -v s="$secs" -v n="$NGPU" -v p="$PRICE_EUR_PER_GPU_H" \
    'BEGIN{printf "%s\t%d\t%d\t%.2f\n", st, s, n, s/3600.0*n*p}' >> "$LEDGER"
}

# ---------------------------------------------------------------- vLLM teacher server lifecycle
VLLM_PID=""
STAGE_T0=0
start_teacher() {
  log "starting vLLM teacher $TEACHER (tp=$TP)"
  vllm serve "$TEACHER" --tensor-parallel-size "$TP" --dtype bfloat16 --max-model-len "$TEACHER_MAX_LEN" \
    --gpu-memory-utilization 0.92 --enable-prefix-caching --port 8000 --served-model-name teacher \
    > "$RUN_DIR/logs/vllm_teacher.log" 2>&1 &
  VLLM_PID=$!
  for _ in $(seq 1 360); do   # up to 60 min (first run downloads ~145 GB)
    if curl -sf http://127.0.0.1:8000/v1/models >/dev/null; then log "teacher ready"; return 0; fi
    kill -0 "$VLLM_PID" 2>/dev/null || { tail -50 "$RUN_DIR/logs/vllm_teacher.log" >&2; exit 4; }
    sleep 10
  done
  echo "teacher did not become ready in 60 min" >&2; exit 4
}
stop_teacher() {
  if [ -n "$VLLM_PID" ] && kill -0 "$VLLM_PID" 2>/dev/null; then
    log "stopping teacher"; kill "$VLLM_PID"; wait "$VLLM_PID" 2>/dev/null || true
  fi
  VLLM_PID=""
}
trap stop_teacher EXIT INT TERM

label() {  # label <out> [extra args...]
  local out=$1; shift
  $PY training/teacher_label_vllm.py label --corpus "$CORPUS" --profiles "$RUN_DIR/profiles.jsonl" \
    --feed "$FEED" $( [ -f "$HISTORY" ] && echo --history "$HISTORY" ) \
    --base-url http://127.0.0.1:8000/v1 --model teacher --seed "$SEED" \
    --samples "$SAMPLES" --holdout-profiles "${LABEL_HOLDOUT:-$HOLDOUT_PROFILES}" --concurrency 96 --out "$out" "$@"
}

train() {  # train <base> <out> <train.jsonl>
  local base=$1 out=$2 data=$3
  if [ "$NGPU" -gt 1 ]; then
    accelerate launch --num_processes "$NGPU" --mixed_precision bf16 training/train_lora.py \
      --train "$data" --val "$RUN_DIR/val.jsonl" --base "$base" --out "$out" --epochs "$EPOCHS" \
      $( [[ "$base" == *14B* ]] && echo --batch-size 2 )
  else
    $PY training/train_lora.py --train "$data" --val "$RUN_DIR/val.jsonl" --base "$base" --out "$out" \
      --epochs "$EPOCHS" $( [[ "$base" == *14B* ]] && echo --batch-size 2 )
  fi
}

gen() {  # gen <records.jsonl> <base> <adapter|-> <out>
  local recs=$1 base=$2 adapter=$3 out=$4
  [ -s "$out" ] && return 0
  # All GPUs are billed anyway: shard the model across up to 4 of them (Qwen2.5-7B/14B KV heads divide by 4).
  $PY training/eval_benchmark.py generate --holdout "$recs" --model "$base" --tp "$(( TP > 4 ? 4 : TP ))" --out "$out" \
    $( [ "$adapter" != "-" ] && echo --adapter "$adapter" )
}

winner() {  # prints 7b or 14b from eval1 metrics (unseen rubrics)
  $PY - "$RUN_DIR/eval1.json" "$MIN_14B_GAIN" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1])); gain = float(sys.argv[2])
cols = m.get("unseen") or m.get("seen") or m
def err(name):
    c = cols.get(name) or {}
    a, b = c.get("interest_iem_mae"), c.get("requirements_match_mae")
    return (a + b) / 2 if a is not None and b is not None else float("inf")
print("14b" if err("14b") + gain <= err("7b") else "7b")
EOF
}

run_stage() {
  local stage=$1
  if [ -f "$RUN_DIR/.done/$stage" ]; then log "skip $stage (done)"; return 0; fi
  budget_check "$stage"
  STAGE_T0=$SECONDS
  local t0=$SECONDS
  "stage_$stage"
  stop_teacher
  record "$stage" $((SECONDS - t0))
  touch "$RUN_DIR/.done/$stage"
  log "done $stage — spent EUR $(spent_eur)"
}

# ---------------------------------------------------------------- stages
stage_profiles() {
  [ -s "$CORPUS" ] || { echo "corpus not found: $CORPUS" >&2; exit 2; }
  $PY training/synthetic_profiles.py --count "$PROFILES" --seed "$SEED" --out "$RUN_DIR/profiles.jsonl"
  $PY training/clean_corpus.py stats "$CORPUS"
}

stage_trial() {
  start_teacher
  # No unseen-profile pairs in the trial (they would add ~K x eval-docs extra pairs); trial labels are never trained on.
  LABEL_HOLDOUT=0 label "$RUN_DIR/trial.jsonl" --target-pairs "$TRIAL_PAIRS"
  stop_teacher
  $PY - "$RUN_DIR/trial.jsonl" <<'EOF'
import json, statistics, sys
recs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
meta = [r.get("label_meta") or {} for r in recs]
def med(k):
    v = [m[k] for m in meta if m.get(k) is not None]
    return round(statistics.median(v), 2) if v else None
print(f"trial: {len(recs)} labeled pairs; median iem_std={med('iem_std')} req_std={med('req_std')} "
      f"gate_agreement={med('gate_agreement')}")
for r in recs[:3]:
    t = r["target"]
    print("-", r["profile_id"], "| IEM", t["interest_iem"], "| Req", t["requirements_match"],
          "|", t["location_verdict"], t["language_verdict"], t["schedule_verdict"], "| ghost", t["ghost_risk"], "|", t["digest"][:140])
EOF
  if [ ! -f "$RUN_DIR/APPROVE_TRIAL" ]; then
    cat <<EOF

=== TRIAL GATE ===
Inspect $RUN_DIR/trial.jsonl (scores sensible? gates right? ghost signals factual? failures in $RUN_DIR/trial.jsonl.failures* ?)
Noise filter: split drops train/val pairs with score std > MAX_SCORE_STD ($MAX_SCORE_STD) or gate agreement < MIN_GATE_AGREEMENT ($MIN_GATE_AGREEMENT).
If the medians above are close to those limits, set them so roughly 10-20% of pairs are dropped, not half.
If good:   touch $RUN_DIR/APPROVE_TRIAL && bash training/run_max_quality.sh
To save money while you look, you can stop here — nothing else is running.
EOF
    record trial $((SECONDS - STAGE_T0)); touch "$RUN_DIR/.done/trial"; exit 0
  fi
}

stage_label() {
  [ -f "$RUN_DIR/APPROVE_TRIAL" ] || { echo "Approve the trial first: touch $RUN_DIR/APPROVE_TRIAL" >&2; exit 5; }
  local docs target
  docs=$(grep -c . "$CORPUS")
  target=$(( docs * PAIRS_PER_DOC )); [ "$target" -gt "$MAX_PAIRS" ] && target=$MAX_PAIRS
  log "labeling $target pairs ($docs docs x up to $PAIRS_PER_DOC profiles, $SAMPLES samples each)"
  start_teacher
  label "$RUN_DIR/labeled.jsonl" --target-pairs "$target"
}

stage_split() {
  $PY training/teacher_label_vllm.py split --in "$RUN_DIR/labeled.jsonl" --out-dir "$RUN_DIR" --seed "$SEED" \
    --max-score-std "$MAX_SCORE_STD" --min-gate-agreement "$MIN_GATE_AGREEMENT"
}

stage_train7b()  { train "$BASE_7B"  "$RUN_DIR/lora-7b"  "$RUN_DIR/train.jsonl"; }
stage_train14b() { train "$BASE_14B" "$RUN_DIR/lora-14b" "$RUN_DIR/train.jsonl"; }

stage_eval1() {
  local H=$RUN_DIR/eval_holdout.jsonl U=$RUN_DIR/eval_unseen_profiles.jsonl P=$RUN_DIR/pred1
  mkdir -p "$P"
  gen "$H" "$BASE_7B" - "$P/base.jsonl";  gen "$U" "$BASE_7B" - "$P/base_u.jsonl"
  gen "$H" "$BASE_7B"  "$RUN_DIR/lora-7b"  "$P/7b.jsonl";  gen "$U" "$BASE_7B"  "$RUN_DIR/lora-7b"  "$P/7b_u.jsonl"
  gen "$H" "$BASE_14B" "$RUN_DIR/lora-14b" "$P/14b.jsonl"; gen "$U" "$BASE_14B" "$RUN_DIR/lora-14b" "$P/14b_u.jsonl"
  $PY training/eval_benchmark.py report --holdout "$H" --train "$RUN_DIR/train.jsonl" --base "$P/base.jsonl" \
    --distilled 7b="$P/7b.jsonl" --distilled 14b="$P/14b.jsonl" \
    --holdout-unseen "$U" --base-unseen "$P/base_u.jsonl" --distilled-unseen 7b="$P/7b_u.jsonl" --distilled-unseen 14b="$P/14b_u.jsonl" \
    --out-md "$RUN_DIR/eval1.md" --out-json "$RUN_DIR/eval1.json"
  cat "$RUN_DIR/eval1.md"
  log "winner on unseen rubrics: $(winner)"
}

stage_active() {
  local C=$RUN_DIR/active
  mkdir -p "$C"
  $PY training/teacher_label_vllm.py candidates --corpus "$CORPUS" --profiles "$RUN_DIR/profiles.jsonl" \
    --exclude "$RUN_DIR/labeled.jsonl" --holdout-file "$RUN_DIR/labeled.jsonl.holdout_profiles.json" \
    --per-doc "$ACTIVE_PER_DOC" --split train --seed "$SEED" --feed "$FEED" --out "$C/cand.jsonl"
  gen "$C/cand.jsonl" "$BASE_7B"  "$RUN_DIR/lora-7b"  "$C/pred_7b.jsonl"
  gen "$C/cand.jsonl" "$BASE_14B" "$RUN_DIR/lora-14b" "$C/pred_14b.jsonl"
  $PY training/eval_benchmark.py disagreement --a "$C/pred_7b.jsonl" --b "$C/pred_14b.jsonl" \
    --candidates "$C/cand.jsonl" --top "$ACTIVE_TOP" --out "$C/hard_pairs.jsonl"
  start_teacher
  label "$RUN_DIR/labeled.jsonl" --pairs-file "$C/hard_pairs.jsonl"
  stop_teacher
  # Re-split with the same seed: doc_id-hash assignment is unchanged, hard pairs are train-split docs only.
  $PY training/teacher_label_vllm.py split --in "$RUN_DIR/labeled.jsonl" --out-dir "$RUN_DIR/split2" --seed "$SEED" \
    --max-score-std "$MAX_SCORE_STD" --min-gate-agreement "$MIN_GATE_AGREEMENT"
  cmp -s <(sort "$RUN_DIR/eval_holdout.jsonl") <(sort "$RUN_DIR/split2/eval_holdout.jsonl") \
    || { echo "eval_holdout changed after active round — aborting to protect the benchmark" >&2; exit 6; }
}

stage_retrain() {
  local w; w=$(winner)
  local base; base=$([ "$w" = 14b ] && echo "$BASE_14B" || echo "$BASE_7B")
  echo "$w" > "$RUN_DIR/WINNER"
  train "$base" "$RUN_DIR/lora-final" "$RUN_DIR/split2/train.jsonl"
}

stage_final() {
  local w base H=$RUN_DIR/eval_holdout.jsonl U=$RUN_DIR/eval_unseen_profiles.jsonl P=$RUN_DIR/pred1
  w=$(cat "$RUN_DIR/WINNER"); base=$([ "$w" = 14b ] && echo "$BASE_14B" || echo "$BASE_7B")
  gen "$H" "$base" "$RUN_DIR/lora-final" "$P/final.jsonl"; gen "$U" "$base" "$RUN_DIR/lora-final" "$P/final_u.jsonl"
  $PY training/eval_benchmark.py report --holdout "$H" --train "$RUN_DIR/split2/train.jsonl" --base "$P/base.jsonl" \
    --distilled 7b="$P/7b.jsonl" --distilled 14b="$P/14b.jsonl" --distilled "final-$w"="$P/final.jsonl" \
    --holdout-unseen "$U" --base-unseen "$P/base_u.jsonl" \
    --distilled-unseen 7b="$P/7b_u.jsonl" --distilled-unseen 14b="$P/14b_u.jsonl" --distilled-unseen "final-$w"="$P/final_u.jsonl" \
    --base-model "$base" --repo-id "$HF_REPO_ID" \
    --out-md "$RUN_DIR/benchmark.md" --out-json "$RUN_DIR/benchmark.json" --model-card "$RUN_DIR/MODEL_CARD.md"
  cat "$RUN_DIR/benchmark.md"
}

stage_merge() {
  local w base; w=$(cat "$RUN_DIR/WINNER"); base=$([ "$w" = 14b ] && echo "$BASE_14B" || echo "$BASE_7B")
  $PY training/export_mlx.py --base "$base" --adapter "$RUN_DIR/lora-final" --merged-dir "$RUN_DIR/merged-$w" --steps merge
  cp "$RUN_DIR/MODEL_CARD.md" "$RUN_DIR/merged-$w/README.md"
}

# ---------------------------------------------------------------- main
log "run dir $RUN_DIR | GPUs $NGPU (tp $TP) | price EUR $PRICE_EUR_PER_GPU_H/GPU-h | budget EUR $BUDGET_EUR"
for s in $STAGES; do
  declare -F "stage_$s" >/dev/null || { echo "unknown stage $s" >&2; exit 2; }
  run_stage "$s"
done

cat <<EOF

=== DONE — spent EUR $(spent_eur) of $BUDGET_EUR (ledger: $LEDGER) ===
Download to the Mac:   rsync -avP <verda>:$(cd "$RUN_DIR" && pwd)/{benchmark.md,MODEL_CARD.md,merged-$(cat "$RUN_DIR/WINNER" 2>/dev/null || echo WINNER),lora-final} ./maxq/
On the Mac:            python training/export_mlx.py --merged-dir ./maxq/merged-* --mlx-out ./nordic-scorer-mlx-4bit --steps mlx
Then DELETE the Verda instance in the dashboard to stop billing.
EOF
