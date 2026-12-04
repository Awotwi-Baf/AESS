#!/bin/bash
# Runs a proven flight script while tshark passively captures ALL port-5762
# traffic in parallel (no second MAVLink client involved -- tshark is a
# passive sniffer, sidestepping the earlier dual-connection crash entirely).
set -e
SCRIPT_DIR="/mnt/c/Users/awotw/AppData/Local/Temp/claude/c--Users-awotw-Documents-morgan-depa-Drone/6196e60d-62c2-4c43-96f5-56728a9ee8f2/scratchpad"
FLIGHT_SCRIPT="$1"; shift
PCAP_OUT="$1"; shift
# remaining args passed through to the flight script

source /home/awotw/.profile

echo "[+] Starting tshark capture -> $PCAP_OUT"
rm -f "$PCAP_OUT"
sudo tshark -i lo -f "tcp port 5762" -w "$PCAP_OUT" > /tmp/tshark_capture_stderr.log 2>&1 &
TSHARK_PID=$!
sleep 3
if [ -f "$PCAP_OUT" ]; then
  echo "[+] tshark started OK, pid=$TSHARK_PID, capture file exists"
else
  echo "[!] tshark FAILED to create capture file. stderr:"
  cat /tmp/tshark_capture_stderr.log
  exit 3
fi

echo "[+] Running flight script: $FLIGHT_SCRIPT $@"
python3 "$SCRIPT_DIR/$FLIGHT_SCRIPT" "$@"
FLIGHT_EXIT=$?

echo "[+] Flight done (exit $FLIGHT_EXIT), stopping tshark..."
sudo pkill -SIGTERM -f "tshark -i lo -f tcp port 5762 -w $PCAP_OUT" 2>/dev/null || true
sleep 2
sudo chown $(whoami):$(whoami) "$PCAP_OUT" 2>/dev/null || true
ls -la "$PCAP_OUT"
echo "[+] Capture complete"
exit $FLIGHT_EXIT
