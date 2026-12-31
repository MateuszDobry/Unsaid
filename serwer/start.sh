#!/usr/bin/env bash
# Uruchamia wszystko na wynajetym serwerze (Ubuntu, RTX 4090). Ctrl+C zatrzymuje calosc.
#   UNSAID_ROOT=/sciezka/do/unsaid_vsr ./start.sh
set -uo pipefail
TU="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export UNSAID_ROOT="${UNSAID_ROOT:?Podaj UNSAID_ROOT, czyli folder z w/, code/ i envs/}"
export UNSAID_DANE="${UNSAID_DANE:-$TU/dane}" UNSAID_DATA="${UNSAID_DATA:-$TU/dane}"     # listy, audio i wzorce ust
export UNSAID_GLOS="${UNSAID_GLOS:-demo}"                                                  # nazwa glosu
export UNSAID_PROBKA_GLOSU="${UNSAID_PROBKA_GLOSU:-}"                                      # plik z nagraniem glosu
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
PY_FLARE="${PY_FLARE:-$UNSAID_ROOT/envs/flare/bin/python}"
export FLARE_PY="$PY_FLARE"
PY_MULTI="${PY_MULTI:-$UNSAID_ROOT/envs/multivsr/bin/python}"
PY_LLM="${PY_LLM:-$UNSAID_ROOT/envs/llm/bin/python}"
PY_GLOS="${PY_GLOS:-$UNSAID_ROOT/envs/voice/bin/python}"
PY_APP="${PY_APP:-$UNSAID_ROOT/envs/app/bin/python}"
KOD_GLOSU="${KOD_GLOSU:-$TU/../voice/unsaid_qwen_v3.py}"
QWEN="${QWEN:-$UNSAID_ROOT/w/Qwen3.5-4B}"
LOGI="${LOGI:-$TU/logi}"
umask 077
mkdir -p "$LOGI" "$UNSAID_DANE"

for p in ffmpeg ffprobe curl; do command -v "$p" >/dev/null || { echo "Brakuje programu: $p"; exit 1; }; done
[ -x "$PY_APP" ] || { echo "Brakuje: $PY_APP"; exit 1; }

PIDY=()
koniec() { trap - EXIT INT TERM; echo "Zatrzymuje..."; [ ${#PIDY[@]} -gt 0 ] && kill "${PIDY[@]}" 2>/dev/null; wait; }
trap koniec EXIT
trap 'exit 0' INT TERM

uruchom() {   # nazwa python argumenty...
  local n="$1"; shift
  if [ ! -x "$1" ]; then echo "POMIJAM $n: brak $1"; return; fi
  if [ ! -f "$2" ]; then echo "POMIJAM $n: brak $2"; return; fi
  "$@" >"$LOGI/$n.log" 2>&1 &
  PIDY+=($!); echo "start $n (log: $LOGI/$n.log)"
}
cd "$TU"
# model glosu jako lokalny folder: biblioteka przy samej nazwie probuje pytac internet, a w trybie offline pada
M="$(ls -d "${HF_HOME:-/nie-ma}"/hub/models--Qwen--Qwen3-TTS-12Hz-0.6B-Base/snapshots/* 2>/dev/null | head -1)"
[ -n "$M" ] && mkdir -p "$TU/Qwen" && ln -sfn "$M" "$TU/Qwen/Qwen3-TTS-12Hz-0.6B-Base"
uruchom flare "$PY_FLARE" "$TU/worker_flare.py" 8101
uruchom multi "$PY_MULTI" "$TU/worker_multi.py" 8102
uruchom llm   "$PY_LLM"   "$TU/worker_llm.py" --model "$QWEN" --maly "${QWEN_MALY:-$UNSAID_ROOT/w/Qwen2.5-1.5B}" --port 8103
uruchom glos  "$PY_GLOS"  "$KOD_GLOSU"
uruchom polski "${PY_POLSKI:-$UNSAID_ROOT/envs/polski/bin/python}" "$TU/worker_polski.py"
uruchom app   "$PY_APP"   "$TU/app.py"

for i in $(seq 1 60); do
  s="$(curl -s -m 5 http://127.0.0.1:8080/health || true)"
  case "$s" in *'"services":{"lips_en":true,"lips_zh_pl_ru":true,"llm":true,"voice":true}'*) echo "WSZYSTKO GOTOWE: $s"; break;; esac
  [ "$i" = 60 ] && echo "UWAGA, po 5 minutach nie wszystko dziala: $s"
  sleep 5
done
wait
