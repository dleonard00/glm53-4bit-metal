#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
PORT="${PORT:-${GLM53_PORT:-8119}}"
HOST="${HOST:-${GLM53_HOST:-0.0.0.0}}"
MAX_CTX="${MAX_CTX:-${GLM53_MAX_CTX:-32768}}"
SLOTS="${SLOTS:-${GLM53_SLOTS:-32}}"
if [[ -z "${MODEL_DIR:-}" && -z "${GLM53_MODEL:-}" ]]; then
    for cand in \
        "/Users/Shared/ai/models/zhipu/GLM-5.3-4bit-MTP" \
        "$HOME/apps/ai/models/zhipu/GLM-5.3-4bit-MTP" \
        "$HOME/models/zhipu/GLM-5.3-4bit-MTP"; do
        if [[ -d "$cand" ]]; then
            MODEL_DIR="$cand"
            break
        fi
    done
fi
MODEL_DIR="${MODEL_DIR:-${GLM53_MODEL:-$HOME/models/zhipu/GLM-5.3-4bit-MTP}}"
MODEL_NAME="${MODEL_NAME:-${GLM53_MODEL_NAME:-GLM-5.3-4bit}}"
MTP_DIR="${MTP_DIR:-${GLM53_MTP_DIR:-}}"
PID_FILE="$DIR/server.pid"
LOG_FILE="$DIR/server.log"

export GLM53_MTP_K="${GLM53_MTP_K:-3}"
export GLM53_C4_MTP_K="${GLM53_C4_MTP_K:-3}"
export GLM53_BAYES_PRUNE="${GLM53_BAYES_PRUNE:-2}"

usage() {
    cat <<EOF
Usage: $0 {start|stop|restart|status} [options]

Commands:
  start       Start the glm53-4bit-metal HTTP server in the background
  stop        Stop the running server
  restart     Stop and start the server
  status      Show server status and /health output

Options:
  --model PATH        Path to GLM-5.3-4bit(-MTP) model directory (default: \$MODEL_DIR or \$HOME/models/zhipu/GLM-5.3-4bit-MTP)
  --mtp-dir PATH      Optional external MTP head directory (sets GLM53_MTP_DIR)
  --model-name NAME   Model ID advertised by the API (default: $MODEL_NAME)
  --host ADDR         Bind address (default: $HOST)
  --port PORT         HTTP port (default: $PORT)
  --max-ctx N         Maximum KV context length (default: $MAX_CTX)
  --slots N           Maximum concurrent decode slots (default: $SLOTS)
  -h, --help          Show this help message

Environment variables:
  MODEL_DIR / GLM53_MODEL        Model directory path
  MTP_DIR / GLM53_MTP_DIR        External MTP directory (if not embedded in model dir)
  HOST / GLM53_HOST              Bind address (default: 0.0.0.0)
  PORT / GLM53_PORT              HTTP port (default: 8119)
  MAX_CTX / GLM53_MAX_CTX        Max context length (default: 32768)
  SLOTS / GLM53_SLOTS            Max concurrent slots (default: 4)
  GLM53_MTP_K                    Single-stream MTP draft depth (default: 3)
  GLM53_C4_MTP_K                 Multi-stream batched MTP depth (default: 2)
  GLM53_BAYES_PRUNE              Bayes pruner mode: 0=off, 1=c1, 2=c1+c4 (default: 2)
  GLM53_SINGLE_BANK              1=single-bank 16 GiB slabs (default), 0=3-bank split
EOF
}

cmd="${1:-start}"
if [[ "$cmd" == "-h" || "$cmd" == "--help" || "$cmd" == "help" ]]; then
    usage
    exit 0
fi
if [[ $# -gt 0 ]]; then
    shift
fi

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model|--model-dir) MODEL_DIR="$2"; shift 2 ;;
        --mtp-dir) MTP_DIR="$2"; shift 2 ;;
        --model-name) MODEL_NAME="$2"; shift 2 ;;
        --host) HOST="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --max-ctx) MAX_CTX="$2"; shift 2 ;;
        --slots) SLOTS="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
    esac
done

if [[ -n "$MTP_DIR" ]]; then
    export GLM53_MTP_DIR="$MTP_DIR"
fi

do_start() {
    if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
        echo "glm53-4bit-metal already running (PID $(cat "$PID_FILE"))"
        exit 0
    fi
    if [[ ! -d "$MODEL_DIR" ]]; then
        echo "ERROR: Model directory not found: $MODEL_DIR" >&2
        echo "Set MODEL_DIR or pass --model /path/to/GLM-5.3-4bit-MTP" >&2
        exit 1
    fi
    if [[ ! -x "$DIR/.venv/bin/python" ]]; then
        echo "Creating .venv with uv..."
        (cd "$DIR" && uv sync)
    fi
    if [[ ! -x "$DIR/build/glm53-http" ]]; then
        (cd "$DIR" && make binaries -j4)
    fi
    # Move 37 R5: Escape SSH Background launchd AGX DVFS throttling!
    /usr/bin/caffeinate -u -t 2 >/dev/null 2>&1 </dev/null &
    if [[ "${GLM53_USE_PYTHON_SERVER:-0}" == "1" ]]; then
        nohup /usr/sbin/taskpolicy -a -t 0 -l 0 "$DIR/.venv/bin/python" "$DIR/server.py" \
            --model "$MODEL_DIR" \
            --model-name "$MODEL_NAME" \
            --host "$HOST" \
            --port "$PORT" \
            --max-ctx "$MAX_CTX" \
            --slots "$SLOTS" \
            > "$LOG_FILE" 2>&1 &
    else
        nohup /usr/sbin/taskpolicy -a -t 0 -l 0 "$DIR/build/glm53-http" \
            --repo-dir "$DIR" \
            --model "$MODEL_DIR" \
            --model-name "$MODEL_NAME" \
            --host "$HOST" \
            --port "$PORT" \
            --max-ctx "$MAX_CTX" \
            --slots "$SLOTS" \
            > "$LOG_FILE" 2>&1 &
    fi
    srv_pid=$!
    echo "$srv_pid" > "$PID_FILE"
    nohup /usr/bin/caffeinate -dims -w "$srv_pid" >/dev/null 2>&1 </dev/null &
    echo "Starting glm53-4bit-metal (PID $srv_pid, port $PORT, model=$MODEL_DIR)..."
    for _ in $(seq 1 180); do
        if ! kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
            echo "ERROR: server exited early. Log:"
            tail -n 30 "$LOG_FILE"
            rm -f "$PID_FILE"
            exit 1
        fi
        if curl -sf "http://127.0.0.1:$PORT/health" > /dev/null 2>&1; then
            echo "glm53-4bit-metal ready on http://127.0.0.1:$PORT"
            exit 0
        fi
        sleep 1
    done
    echo "ERROR: timed out waiting for health on port $PORT"
    exit 1
}

do_stop() {
    if [[ -f "$PID_FILE" ]]; then
        pid="$(cat "$PID_FILE")"
        if kill -0 "$pid" 2>/dev/null; then
            kill -TERM "$pid" 2>/dev/null || true
            for _ in $(seq 1 30); do
                kill -0 "$pid" 2>/dev/null || break
                sleep 0.5
            done
            kill -9 "$pid" 2>/dev/null || true
        fi
        rm -f "$PID_FILE"
    fi
    echo "glm53-4bit-metal stopped."
}

case "$cmd" in
  start)
    do_start
    ;;
  stop)
    do_stop
    ;;
  restart)
    do_stop
    sleep 2
    do_start
    ;;
  status)
    if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
        echo "RUNNING (PID $(cat "$PID_FILE"))"
        curl -sf "http://127.0.0.1:$PORT/health" || true
        echo ""
    else
        echo "STOPPED"
    fi
    ;;
  *)
    usage >&2
    exit 1
    ;;
esac
