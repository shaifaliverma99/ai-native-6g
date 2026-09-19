#!/usr/bin/env bash
# Serve the dashboard and expose it on a public HTTPS URL via a Cloudflare quick
# tunnel, restarting either half if it dies.
#
#   ./scripts/serve_public.sh
#
# The current URL is written to .public_url and reprinted whenever it changes.
#
# WHAT THIS IS NOT: a quick tunnel is anonymous and disposable. Cloudflare assigns a
# random hostname, a new one every time the tunnel restarts, and everything dies with
# this machine. Use it for a viva, a demo or a review link. For an address that
# survives a reboot, deploy to Streamlit Community Cloud or Hugging Face Spaces
# (see DEPLOY.md) or use a NAMED tunnel bound to a domain you control.
set -uo pipefail
cd "$(dirname "$0")/.."

PORT="${PORT:-8501}"
URL_FILE=".public_url"
CLOUDFLARED="${CLOUDFLARED:-cloudflared}"

if ! command -v "$CLOUDFLARED" >/dev/null 2>&1; then
  cat >&2 <<'EOF'
cloudflared not found. Install it:
  Linux   curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o cloudflared && chmod +x cloudflared && sudo mv cloudflared /usr/local/bin/
  macOS   brew install cloudflared
Or set CLOUDFLARED=/path/to/cloudflared
EOF
  exit 1
fi

app_pid=""; tun_pid=""; last_url=""
cleanup() { echo; echo "shutting down"; kill "$app_pid" "$tun_pid" 2>/dev/null; rm -f "$URL_FILE"; exit 0; }
trap cleanup INT TERM

healthy() { curl -fsS -o /dev/null --max-time 3 "http://127.0.0.1:${PORT}/_stcore/health" 2>/dev/null; }

start_app() {
  echo "== starting dashboard on :${PORT} =="
  PORT="$PORT" ./run_dashboard.sh >logs/dashboard.log 2>&1 &
  app_pid=$!
  for _ in $(seq 1 120); do healthy && { echo "   dashboard healthy (pid $app_pid)"; return 0; }; sleep 1; done
  echo "   dashboard did not become healthy in 120 s; see logs/dashboard.log" >&2
  return 1
}

# cloudflared logs its own registration endpoint, https://api.trycloudflare.com,
# before it logs the hostname it actually assigned you. Matching that endpoint makes
# the supervisor believe a tunnel came up when it had in fact failed to establish, so
# it is excluded explicitly. The assigned hostname arrives in a boxed banner line.
tunnel_url() {
  grep -oE 'https://[-a-z0-9]+\.trycloudflare\.com' logs/tunnel.log 2>/dev/null \
    | grep -vE '^https://api\.' | tail -1
}

start_tunnel() {
  echo "== opening public tunnel =="
  : >logs/tunnel.log
  "$CLOUDFLARED" tunnel --url "http://127.0.0.1:${PORT}" --no-autoupdate >>logs/tunnel.log 2>&1 &
  tun_pid=$!
  for _ in $(seq 1 60); do
    # A dead process will never produce a URL, so stop waiting the full minute for it.
    if ! kill -0 "$tun_pid" 2>/dev/null; then
      echo "   cloudflared exited before assigning a URL:" >&2
      tail -3 logs/tunnel.log >&2
      return 1
    fi
    url=$(tunnel_url)
    if [ -n "$url" ]; then
      printf '%s\n' "$url" >"$URL_FILE"; last_url="$url"
      echo; echo "   PUBLIC URL: $url"; echo "   (also in $URL_FILE — it changes on every restart)"; echo
      return 0
    fi
    sleep 1
  done
  echo "   tunnel produced no URL in 60 s; see logs/tunnel.log" >&2
  return 1
}

mkdir -p logs
start_app   || exit 1
start_tunnel || exit 1

echo "== supervising (Ctrl-C to stop) =="
while true; do
  sleep 15
  if ! kill -0 "$app_pid" 2>/dev/null || ! healthy; then
    echo "$(date '+%H:%M:%S') dashboard down — restarting"
    kill "$app_pid" 2>/dev/null; start_app || sleep 10
  fi
  if ! kill -0 "$tun_pid" 2>/dev/null; then
    echo "$(date '+%H:%M:%S') tunnel down — restarting (the URL will change)"
    if ! start_tunnel; then
      echo "$(date '+%H:%M:%S') tunnel could not be established; the app is still"
      echo "           serving locally on :${PORT}. Retrying in 30 s."
      sleep 30
    fi
  fi
done
