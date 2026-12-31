#!/usr/bin/env bash
# (Ponowne) uruchomienie calosci w tmux, dziala tez po zerwaniu polaczenia:  bash serwer/uruchom.sh
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
tmux kill-session -t unsaid 2>/dev/null
for i in $(seq 1 20); do z=0; for p in 8000 8080 8101 8102 8103 8104; do (exec 3<>/dev/tcp/127.0.0.1/$p) 2>/dev/null && z=1; done; [ $z = 0 ] && break; sleep 1; done
: > start.log
tmux new-session -d -s unsaid "bash -c '. ./srodowisko.sh; bash serwer/start.sh 2>&1 | tee start.log'"
for i in $(seq 1 60); do grep -q "WSZYSTKO GOTOWE\|UWAGA" start.log && break; sleep 2; done
tail -n 1 start.log
