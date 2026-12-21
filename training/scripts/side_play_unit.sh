#!/bin/sh
# Starts (resumes) the side-net play run as the chess-side-play user unit, with its memory caps.
R=/mnt/verb/chess-tiny/runs/move-side-play-2026-11-29
cd /home/simsim314/GitHub/chess-tiny || exit 1
systemctl --user reset-failed chess-side-play 2>/dev/null
exec systemd-run --user --unit chess-side-play -p WorkingDirectory=/home/simsim314/GitHub/chess-tiny \
    -p MemoryHigh=2200M -p MemoryMax=2600M -p MemorySwapMax=0 -p CPUQuota=600% -p Restart=on-failure -p RestartSec=30 \
    -E MALLOC_ARENA_MAX=1 -E MALLOC_MMAP_THRESHOLD_=131072 -E MALLOC_TRIM_THRESHOLD_=131072 \
    /usr/bin/python3 -u -m chess_tiny train-side-moves /mnt/verb/chess-tiny/datasets/chess-av-mates --output "$R" \
    --frozen-positions 0 --joint-positions 1000000000 --position-budget 10000000000 --joint-lr 1e-5 --terminal-lr 1e-5 --side-batch 1024 \
    --pair-weight 1000 --play-from 0 --play-games 8 --play-label-workers 2 --play-opponent-workers 1 \
    --play-capacity 10000 --play-side-top 1-16 --play-value-top 1-16 --play-folder play-random-tops --records-folder best-elo-2026-12-01 --rank-share 0.05 --pick-share 0.05 --resume
