#!/bin/bash
# Run a command in its own session so Claude/terminal restarts don't kill it.
# Usage: scripts/detach.sh LOGFILE cmd args...
log="$1"; shift
/usr/bin/python3 -c 'import os,sys; os.setsid(); fd=os.open(sys.argv[1], os.O_WRONLY|os.O_CREAT|os.O_APPEND, 0o644); os.dup2(fd,1); os.dup2(fd,2); os.close(0) if False else None; os.execvp("caffeinate", ["caffeinate","-i"]+sys.argv[2:])' "$log" "$@" < /dev/null &
echo "started pid $!"
