# janis: the release's CUDA build when JANIS_RELEASE names one (a download,
# checked against its sha256), else Go and janis built with ggml's CUDA
# kernels at JANIS_COMMIT. MODEL at MODEL_REV.
if [ -n "${JANIS_RELEASE:-}" ]; then
  echo "== janis $JANIS_RELEASE (release, CUDA build)"
  if [ "$(cat /root/.janis-built 2>/dev/null)" != "release $JANIS_RELEASE" ] || ! [ -x /usr/local/bin/janis ]; then
    dpkg -s libgomp1 >/dev/null 2>&1 || { apt-get -qq update && apt-get -qq install -y libgomp1; }
    curl -fsSL --retry 5 --retry-all-errors --retry-delay 3 "https://github.com/guregodevo/janis/releases/download/$JANIS_RELEASE/install.sh" |
      JANIS_CUDA=1 JANIS_VERSION="$JANIS_RELEASE" JANIS_INSTALL_DIR=/usr/local/bin sh
    echo "release $JANIS_RELEASE" > /root/.janis-built
  fi
else
  echo "== go"
  GO=go1.27.4
  go version 2>/dev/null | grep -q "$GO " || {
    curl -fsSL --retry 5 --retry-all-errors --retry-delay 3 "https://go.dev/dl/$GO.linux-amd64.tar.gz" -o /tmp/go.tgz
    rm -rf /usr/local/go && tar -C /usr/local -xzf /tmp/go.tgz
  }

  echo "== janis $JANIS_REF at $JANIS_COMMIT"
  # A clone cut off mid-way (2026-12-01: "Error in the HTTP2 framing layer",
  # "early EOF") is tried again, over HTTP/1.1 after the first failure.
  clone_janis() {
    for i in 1 2 3; do
      rm -rf /root/janis
      if [ "$i" = 1 ]; then
        git clone -q https://github.com/guregodevo/janis.git /root/janis && return 0
      else
        git -c http.version=HTTP/1.1 clone -q https://github.com/guregodevo/janis.git /root/janis && return 0
      fi
      echo "git clone failed (attempt $i)"; sleep 5
    done
    return 1
  }
  [ -d /root/janis ] || clone_janis
  cd /root/janis
  git cat-file -e "$JANIS_COMMIT^{commit}" 2>/dev/null || git fetch -q origin
  git checkout -q --detach "$JANIS_COMMIT"
  if [ "$(cat /root/.janis-built 2>/dev/null)" != "$JANIS_COMMIT" ] || ! [ -x /usr/local/bin/janis ]; then
    bash scripts/fetch-ggml.sh --cuda
    make tokenizer-lib
    go build -tags ggml -o /usr/local/bin/janis ./cmd/janis
    # A release's libraries would be loaded before the build's own.
    rm -rf /usr/local/lib/janis
    echo "$JANIS_COMMIT" > /root/.janis-built
  fi
fi
cd /root
# Some images list CUDA's compat libcuda in ld.so.conf. It runs only on data
# center GPUs: on a GeForce card CUDA then fails to start ("forward
# compatibility was attempted on non supported HW") and janis decodes on the
# CPU. When the driver's CUDA major is the toolkit's, the driver's own libcuda
# runs the toolkit (minor-version compatibility): drop the compat entry.
drv=$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: \([0-9]*\)\..*/\1/p' | head -1)
for conf in $(grep -l '/compat' /etc/ld.so.conf.d/*.conf 2>/dev/null); do
  tk=$(sed -n 's#.*/cuda-\([0-9]*\)\.[0-9]*/compat.*#\1#p' "$conf" | head -1)
  if [ -n "$drv" ] && [ "$drv" = "$tk" ]; then
    echo "removing $conf: driver CUDA $drv runs toolkit $tk without compat"
    rm -f "$conf" && ldconfig
  fi
done
echo "janis $JANIS_COMMIT (${JANIS_RELEASE:-$JANIS_REF})" >> /root/hyperscalr-manifest.new

echo "== $MODEL at $MODEL_REV"
# One connection reads 3-5 MB/s from some vast hosts: each file in 8
# ranges. A file already there at its full size is not read again; the
# model's other revisions are removed once this one is whole (janis loads
# whichever snapshot it finds).
REPO=mlx-community/$MODEL
repo=/root/.cache/huggingface/hub/models--${REPO/\//--}
snap=$repo/snapshots/$MODEL_REV
mkdir -p "$snap" "$repo/refs"
for f in $(curl -fsSL --retry 5 --retry-all-errors --retry-delay 3 "https://huggingface.co/api/models/$REPO/revision/$MODEL_REV" | python3 -c 'import json,sys; print(" ".join(s["rfilename"] for s in json.load(sys.stdin)["siblings"]))'); do
  u="https://huggingface.co/$REPO/resolve/$MODEL_REV/$f"
  n=$(curl -sIL "$u" | grep -i '^content-length' | tail -1 | tr -dc 0-9)
  [ -f "$snap/$f" ] && [ "$(stat -c %s "$snap/$f")" = "$n" ] && continue
  mkdir -p "$(dirname "$snap/$f")"; c=$(( (n + 7) / 8 ))
  for i in 0 1 2 3 4 5 6 7; do
    s=$((i*c)); e=$((s+c-1)); [ $e -ge $n ] && e=$((n-1))
    curl -sL --retry 5 -r $s-$e -o "$snap/$f.$i" "$u" &
  done
  wait
  cat "$snap/$f".[0-7] > "$snap/$f.tmp" && rm -f "$snap/$f".[0-7]
  [ "$(stat -c %s "$snap/$f.tmp")" = "$n" ] || { echo "$f: $(stat -c %s "$snap/$f.tmp") bytes of $n"; false; }
  mv "$snap/$f.tmp" "$snap/$f" && echo "$f $n"
done
for old in "$repo"/snapshots/*; do [ "$old" = "$snap" ] || rm -rf "$old"; done
echo "$MODEL_REV" > "$repo/refs/main"
echo "model $MODEL $MODEL_REV" >> /root/hyperscalr-manifest.new

# With --slots the box serves the model itself: no ssh to start janis. A
# janis already serving these versions and slots is left alone; another is
# replaced. The setup is ready only once /health answers, and fails when
# janis holds no GPU memory (it would decode on the CPU).
if [ -n "${JANIS_SLOTS:-}" ]; then
  echo "== janis serve: $MODEL, $JANIS_SLOTS slots, port $JANIS_PORT"
  serving="$JANIS_COMMIT $MODEL $MODEL_REV $JANIS_SLOTS $JANIS_PORT"
  health() { curl -fs -o /dev/null --max-time 5 "http://127.0.0.1:$JANIS_PORT/health"; }
  if [ "$(cat /root/.janis-serving 2>/dev/null)" != "$serving" ] || ! health; then
    rm -f /root/.janis-serving
    pkill -f "janis serve" || true
    sleep 2
    JANIS_PARALLEL=$JANIS_SLOTS JANIS_GGML_DEVICE=gpu setsid -f /usr/local/bin/janis serve \
      --host 127.0.0.1 --port "$JANIS_PORT" --model "$MODEL" < /dev/null >> "/root/janis-$JANIS_PORT.log" 2>&1
    for i in $(seq 1 200); do health && break; sleep 3; done
    health
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    if [ "${used:-0}" -lt 1000 ]; then
      echo "janis answers but holds ${used:-0} MiB of GPU memory: it is not on the GPU"
      false
    fi
    echo "$serving" > /root/.janis-serving
  fi
  echo "serve $MODEL slots $JANIS_SLOTS port $JANIS_PORT" >> /root/hyperscalr-manifest.new
fi
