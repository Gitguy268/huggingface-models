#!/bin/bash
# Run a job under launchd so terminal/Claude restarts can't kill it.
# Usage: scripts/launch.sh LABEL LOGFILE cmd args...   (stop: launchctl remove LABEL)
label="$1"; log="$2"; shift 2
launchctl remove "$label" 2>/dev/null
launchctl submit -l "$label" -o "$log" -e "$log" -- /usr/bin/caffeinate -i "$@"
launchctl list | grep "$label"
