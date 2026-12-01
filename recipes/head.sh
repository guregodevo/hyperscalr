#!/bin/bash
# Written by hyperscalr (up --with, deploy): installs the versions pinned below
# and says how it went in /root/hyperscalr-ready, /root/hyperscalr-failed and
# /root/hyperscalr-setup.log. What is already at its pinned version is kept,
# what differs is upgraded (or rolled back): run again, it changes nothing.
# hyperscalr deploy saves a newer script as /root/hyperscalr-setup.sh; a box
# started again runs that one, never an older one.
set -euo pipefail
if [ "${HYPERSCALR_SETUP:-}" != 1 ] && [ -f /root/hyperscalr-setup.sh ] && ! cmp -s "$0" /root/hyperscalr-setup.sh; then
  HYPERSCALR_SETUP=1 exec bash /root/hyperscalr-setup.sh
fi
[ -f /root/hyperscalr-setup.sh ] || ! [ -f "$0" ] || cp "$0" /root/hyperscalr-setup.sh
rm -f /root/hyperscalr-ready /root/hyperscalr-failed
exec > /root/hyperscalr-setup.log 2>&1
trap 'echo "failed at line $LINENO: $BASH_COMMAND"; touch /root/hyperscalr-failed' ERR
export DEBIAN_FRONTEND=noninteractive HOME=/root PATH=/usr/local/go/bin:/usr/local/cuda/bin:/root/.local/bin:$PATH
: > /root/hyperscalr-manifest.new

echo "== packages"
APT="git cmake build-essential curl ca-certificates python3"
missing=$(for p in $APT; do dpkg -s "$p" >/dev/null 2>&1 || echo "$p"; done)
# Ubuntu's archive went unreachable from every host for hours (2026-12-01:
# archive.ubuntu.com and us.archive.ubuntu.com timed out from vast, Google
# Cloud and a laptop alike; mirrors.edge.kernel.org answered): when it does
# not answer an HTTP request in 10 s, apt reads the kernel.org mirror. It
# took the connection and never answered, so the probe waits for the reply,
# by bash's /dev/tcp: curl may be one of the packages missing.
archive_answers() {
  timeout 10 bash -c 'exec 3<>/dev/tcp/archive.ubuntu.com/80
    printf "HEAD /ubuntu/dists/ HTTP/1.0\r\nHost: archive.ubuntu.com\r\n\r\n" >&3
    head -c 12 <&3 | grep -q HTTP/' 2>/dev/null
}
if [ -n "$missing" ] && ! archive_answers; then
  echo "archive.ubuntu.com does not answer: apt reads mirrors.edge.kernel.org"
  for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do
    if [ -f "$f" ]; then
      sed -i -E 's#https?://(archive|security|[a-z]{2}\.archive)\.ubuntu\.com/ubuntu#http://mirrors.edge.kernel.org/ubuntu#g' "$f"
    fi
  done
fi
[ -z "$missing" ] || { apt-get -qq update && apt-get -qq install -y $missing; }
git config --global --add safe.directory '*'
