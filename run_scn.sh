#!/usr/bin/env bash
# Flies scenarios in Webots: ./run_scn.sh [-f frames_folder] [-j N] name...
# Set WEBOTS to the Webots executable if it is not in the default place. "python" must have numpy.
cd "$(dirname "$0")"; J=4; FR=""
while getopts f:j: o; do case $o in f) FR=$OPTARG;; j) J=$OPTARG;; esac; done; shift $((OPTIND-1))
if [ -z "$WEBOTS" ]; then WEBOTS="/c/Program Files/Webots/msys64/ucrt64/bin/webots.exe"; [ -x "$WEBOTS" ] || WEBOTS=webots; fi
export WEBOTS PYTHONUTF8=1 FORMATION_AUTOQUIT=1 OPENBLAS_NUM_THREADS=1 FR
one() { [ -n "$FR" ] && export FORMATION_VIDEO="$FR/$2"
  "$WEBOTS" --mode=fast --minimize --no-rendering --port=$((1400+$1)) --batch --stdout --stderr "worlds/scn_$2.wbt" 2>&1 | grep -v -i "^INFO" | cut -c1-600; }
export -f one; n=0; for s in "$@"; do echo "$n $s"; n=$((n+1)); done | xargs -P $J -L 1 bash -c 'one $0 $1'
