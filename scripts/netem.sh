#!/usr/bin/env bash
# Shape a real link to validate the projected offloading numbers (needs sudo, Linux).
# Run on the SERVER (shapes its egress = device downlink) and on the DEVICE (its egress = uplink),
# or on one machine with IFACE=lo for a loopback test.
#   sudo IFACE=wlan0 bash scripts/netem.sh 4g        # apply profile
#   sudo IFACE=wlan0 bash scripts/netem.sh off       # remove
set -e
IFACE=${IFACE:-eth0}
case "$1" in
  lan_1g)     RATE=900mbit; DELAY=0.5ms ;;
  wifi_good)  RATE=50mbit;  DELAY=2.5ms ;;
  wifi_busy)  RATE=5mbit;   DELAY=15ms; EXTRA="loss 0.5%" ;;
  4g)         RATE=10mbit;  DELAY=25ms; EXTRA="delay 25ms 5ms distribution normal" ;;
  3g)         RATE=1mbit;   DELAY=75ms ;;
  rural_poor) RATE=250kbit; DELAY=150ms; EXTRA="loss 1%" ;;
  off) tc qdisc del dev $IFACE root 2>/dev/null || true; echo "netem removed from $IFACE"; exit 0 ;;
  *) echo "usage: IFACE=<if> $0 {lan_1g|wifi_good|wifi_busy|4g|3g|rural_poor|off}"; exit 1 ;;
esac
# delay is one-way on this interface; shape both ends for the full RTT.
tc qdisc del dev $IFACE root 2>/dev/null || true
if [[ "$EXTRA" == delay* ]]; then
  tc qdisc add dev $IFACE root netem rate $RATE $EXTRA
else
  tc qdisc add dev $IFACE root netem rate $RATE delay $DELAY ${EXTRA:-}
fi
tc qdisc show dev $IFACE
