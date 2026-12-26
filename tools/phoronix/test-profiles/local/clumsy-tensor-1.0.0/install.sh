#!/bin/sh
set -eu
cat > clumsy-tensor <<'RUN'
#!/bin/sh
set -u
cd "$CLUMSY_CHECKOUT" || exit 1
"$CLUMSY_PYTHON" -B tools/phoronix/benchmark.py --pts-job "$CLUMSY_PTS_JOB" > "$CLUMSY_PTS_JOB.log" 2>&1
status=$?
printf '%s\n' "$status" > "$HOME/test-exit-status"
exit "$status"
RUN
chmod +x clumsy-tensor
