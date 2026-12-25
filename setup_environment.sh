#!/bin/bash
set -e

echo "=== 1. Installing libraries ==="
pip install -r requirements.txt

echo "=== 2. Loading Ossetic-COT ==="
if [ ! -d "data" ]; then
    git clone https://github.com/ania3000/Ossetic-COT.git data
fi

echo "=== Finished. ==="
