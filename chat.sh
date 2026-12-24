#!/usr/bin/env bash
# chat.sh : chat in the terminal; starts the server when it is not running. From another machine: ssh -t USER@SERVER llm-serve/qwen4-n300/chat.sh
# Arguments go to chat.py: a question for a single answer, --think low|high|xhigh, --max-tokens N, --system TEXT. The server keeps running; stop it with stop.sh.
cd "$(dirname "$(readlink -f "$0")")" || exit 1; source ./config.sh; url=http://127.0.0.1:${PORT:-8000}
[ "$(health $url)" = 200 ] || ./serve.sh || exit 1
[ "$(health $url)" = 200 ] || { echo "the server is not up; start it with $PWD/serve.sh" >&2; exit 1; }
exec python3 chat.py --url $url "$@"
