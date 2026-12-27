#!/bin/bash
cd "$(dirname "$0")"
for r in c3 final_100pct c1; do ./low.sh $r n0h5s 5 0 101 102 103 104 105 106 107 108 109 110 111 112; ./low.sh $r n1h5s 5 1 121 122 123 124 125 126 127 128 129 130 131 132; done
for r in c3 c1; do ./battery.sh $r; done
