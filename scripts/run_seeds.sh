#!/bin/sh
# Train all four configurations for several seeds, in parallel. Run from the folder that contains pa4/:
#   sh pa4/scripts/run_seeds.sh "1 2 3 4" 8      # seeds, max parallel jobs
# Outputs go to artifacts/seeds/seed<N>/<algo>_<space>/, logs to logs/seeds/.
SEEDS=${1:-"0 1 2 3 4"}
JOBS=${2:-8}
STEPS=${STEPS:-100000}
ALGOS=${ALGOS:-"ars ppo"}   # e.g. ALGOS=ppo sh pa4/scripts/run_seeds.sh
PY=${PY:-python}
mkdir -p logs/seeds

for s in $SEEDS; do
  for algo in $ALGOS; do
    for space in continuous discrete; do
      echo "$algo $space $s"
    done
  done
done | xargs -P "$JOBS" -n 3 sh -c '
  flag=""; [ "$1" = discrete ] && flag="--discrete"
  '"$PY"' -m pa4.train --algo "$0" $flag --seed "$2" --steps '"$STEPS"' \
    --out artifacts/seeds/seed"$2" > logs/seeds/"$0"_"$1"_seed"$2".log 2>&1
  echo "done: $0 $1 seed $2"
'
