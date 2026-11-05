#!/bin/bash
# One-time setup for Flip Finder on macOS.
#   1. creates a Python virtual env and installs dependencies
#   2. asks for your eBay keys and saves them to .env (only readable by you)
#   3. installs a launchd job that runs the collector every 4 hours
# Run it once in Terminal:   cd ~/PycharmProjects/flipfinder && bash setup_mac.sh
set -e
cd "$(dirname "$0")"
DIR="$(pwd)"
LABEL="com.armaan.flipfinder"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"

echo "== 1/3 Python environment"
python3 -m venv .venv
./.venv/bin/pip install -q --upgrade pip
./.venv/bin/pip install -q -r requirements.txt
chmod +x run_collector.sh

echo "== 2/3 eBay keys (Production keyset from developer.ebay.com)"
read -r -p "EBAY_CLIENT_ID (App ID): " CID
read -r -s -p "EBAY_CLIENT_SECRET (Cert ID): " SECRET; echo
printf 'EBAY_CLIENT_ID=%s\nEBAY_CLIENT_SECRET=%s\n' "$CID" "$SECRET" > .env
chmod 600 .env

echo "== 3/3 Scheduling every 4 hours"
mkdir -p "$HOME/Library/LaunchAgents" data
cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key>
  <array><string>/bin/bash</string><string>$DIR/run_collector.sh</string></array>
  <key>StartCalendarInterval</key>
  <array>
    <dict><key>Hour</key><integer>0</integer><key>Minute</key><integer>7</integer></dict>
    <dict><key>Hour</key><integer>4</integer><key>Minute</key><integer>7</integer></dict>
    <dict><key>Hour</key><integer>8</integer><key>Minute</key><integer>7</integer></dict>
    <dict><key>Hour</key><integer>12</integer><key>Minute</key><integer>7</integer></dict>
    <dict><key>Hour</key><integer>16</integer><key>Minute</key><integer>7</integer></dict>
    <dict><key>Hour</key><integer>20</integer><key>Minute</key><integer>7</integer></dict>
  </array>
  <key>StandardErrorPath</key><string>$DIR/data/launchd.err</string>
</dict>
</plist>
EOF
launchctl unload "$PLIST" 2>/dev/null || true
launchctl load "$PLIST"

echo "== Test run (takes a minute or two)..."
./run_collector.sh && tail -n 12 data/collector.log
echo
echo "Done. It now runs at :07 past 12am/4am/8am/12pm/4pm/8pm."
echo "If the Mac is asleep at run time, macOS runs the missed job when it wakes."
echo "Check progress any time:  tail data/collector.log"
echo "Stop it:                  launchctl unload $PLIST"
