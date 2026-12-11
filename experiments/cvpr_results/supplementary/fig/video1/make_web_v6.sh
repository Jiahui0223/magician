#!/bin/bash
# Web (website teaser) versions of video1_v6.mp4 (user 2026-12-05: the crf-18 master is too large to download / embed).
# H.264 High, yuv420p, no audio, +faststart (playback starts before the whole file is downloaded), peak bitrate capped.
#   video1_v6_web.mp4      1920 x 1080, crf 26
#   video1_v6_web720.mp4   1280 x  720, crf 25
#   video1_v6_poster_web.jpg  1280 x 720 poster for <video poster=...>
# Env: seen2scene (its ffmpeg); 2 threads (low-thread rule).
set -euo pipefail
cd "$(dirname "$0")"
PY=/bsuscratch/jiahuizhang/envs/seen2scene/bin
FF=$PY/ffmpeg
SRC=video1_v6.mp4
$FF -y -loglevel error -i $SRC -an -c:v libx264 -preset slow -tune animation -crf 26 -maxrate 4M -bufsize 8M \
    -pix_fmt yuv420p -profile:v high -threads 2 -movflags +faststart video1_v6_web.mp4
$FF -y -loglevel error -i $SRC -an -vf scale=1280:720:flags=lanczos -c:v libx264 -preset slow -tune animation -crf 25 \
    -maxrate 2500k -bufsize 5M -pix_fmt yuv420p -profile:v high -threads 2 -movflags +faststart video1_v6_web720.mp4
$PY/python -c "from PIL import Image; Image.open('video1_v6_poster.jpg').resize((1280, 720), Image.LANCZOS).save('video1_v6_poster_web.jpg', quality=85, optimize=True, progressive=True)"
ls -la video1_v6*.mp4 video1_v6_poster*.jpg
