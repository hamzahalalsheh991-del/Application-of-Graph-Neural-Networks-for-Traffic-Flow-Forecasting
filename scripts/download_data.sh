#!/usr/bin/env bash
# Скачивает METR-LA и PEMS-BAY (Zenodo) и файлы графа (репозиторий DCRNN).
set -euo pipefail
ROOT="${1:-data}"
ZENODO="https://zenodo.org/records/5146275/files"
DCRNN="https://raw.githubusercontent.com/liyaguang/DCRNN/master/data/sensor_graph"
mkdir -p "$ROOT/sensor_graph"
get() { [ -s "$2" ] || { curl -fL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"; }; }
for f in graph_sensor_ids.txt graph_sensor_locations.csv distances_la_2012.csv \
         graph_sensor_locations_bay.csv distances_bay_2017.csv; do
  get "$DCRNN/$f" "$ROOT/sensor_graph/$f"
done
for f in METR-LA.csv PEMS-BAY.csv; do
  get "$ZENODO/$f?download=1" "$ROOT/$f"
done
echo "Готово: $ROOT"
