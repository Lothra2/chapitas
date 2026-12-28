#!/bin/bash
# quick Cycles preview of the place: ver.sh "views" samples scale exposure tag [extra args]
cd "$(dirname "$0")" && export CHAPITAS_STAGE=parroquia && nice -n 10 python3 ../preview.py --views "$1" --samples "${2:-24}" --scale "${3:-0.4}" --exposure "${4:-0}" --tag "${5:-p}" "${@:6}"
