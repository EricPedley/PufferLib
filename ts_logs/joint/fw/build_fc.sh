#!/bin/bash
# the flight controller image from the copy in this folder, as sim/fc/README.md builds it (2 cores, low priority)
cd "$(dirname "$0")/SimITL/extern/betaflight" || exit 1
nice -n 15 make -j2 BETAFPVG473_WING TOOLS_DIR=/home/forge/code/betaflight/tools OPTIONS="CLOUD_BUILD USE_DSHOT \
 USE_SERIALRX USE_SERIALRX_MAVLINK USE_TELEMETRY USE_TELEMETRY_MAVLINK USE_GPS USE_GPS_UBLOX USE_BLACKBOX \
 USE_FLIGHT_PLAN USE_RNN_POLICY" CONFIG_REVISION=c1b6966 CONFIG_REVISION_DEFINE="-D'__CONFIG_REVISION__=\"c1b6966\"'"
