#!/usr/bin/env bash
# own-server/chat.sh : chat in the terminal with our own server; starts it when it is not running. Arguments as for ../chat.sh. The server keeps running; stop it with own-server/stop.sh.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1; source ./config.sh; export PORT=${PORT:-8010}; url=http://127.0.0.1:$PORT; log=$LLM_SERVE/logs/q4n300.log; c=$(health $url)
if [ "$c" != 200 ] && [ "$c" != 503 ]; then
  card_free || { echo "the n300 is busy with another job (its lock is held); try again when it is free" >&2; exit 1; }
  echo "starting the Qwen4 server (about 30 s) ..." >&2; setsid nohup own-server/serve.sh > "$log" 2>&1 < /dev/null &
fi
for i in $(seq 1 180); do [ "$(health $url)" = 200 ] && break; sleep 1; done
[ "$(health $url)" = 200 ] || { echo "the server did not come up; last lines of $log:" >&2; grep -vE "DEBUG|^Config" "$log" | tail -8 >&2; exit 1; }
exec python3 chat.py --url $url "$@"
