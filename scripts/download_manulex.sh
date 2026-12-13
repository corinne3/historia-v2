#!/bin/sh
# Manulex (Lété et al.) word frequencies per grade. Licence CC BY-NC-SA 3.0:
# not committed, downloaded locally. Commercial alternative: Lexique 3.83 (CC BY-SA 4.0).
set -e
cd "$(dirname "$0")/../data/lexicons"
curl -fsSLO https://www.manulex.org/docs/en/Manulex.xls
echo "Manulex.xls downloaded in data/lexicons/"
