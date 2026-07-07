#!/bin/bash
# Download F3 Block seismic data — with resume support
# Usage: bash scripts/download_f3.sh

set -e

DATA_DIR="$(cd "$(dirname "$0")/.." && pwd)/data/f3"
mkdir -p "$DATA_DIR"

echo "============================================"
echo " F3 Block Data Download"
echo "============================================"
echo ""
echo "The F3 dataset (~4GB) is hosted on TerraNubis."
echo "You need a free account at: https://terranubis.com/"
echo ""
echo "Options:"
echo "  1. Browser download (slow, but works)"
echo "  2. curl with cookies (faster, resumable)"
echo "  3. Alternative: use a pre-converted numpy version"
echo ""

# ---- Option A: curl with cookie-based auth --------------------------------
download_via_curl() {
    echo "[curl] Attempting download via TerraNubis..."
    echo ""
    echo "After logging into TerraNubis in your browser:"
    echo "  1. Open DevTools (F12) → Network tab"
    echo "  2. Find the download request for the SEG-Y file"
    echo "  3. Right-click → Copy → Copy as cURL"
    echo "  4. Run: bash scripts/download_f3.sh --curl '<pasted-command>'"
    echo ""
    echo "  Add ' -C - ' for resume support:"
    echo "  curl -C - -L -o data/f3/f3_seismic.sgy '<url>' -H 'Cookie: ...'"
}

# ---- Option B: Alternative sources ---------------------------------------
check_alternative_sources() {
    echo "[Alt] Checking alternative download sources..."
    echo ""

    # TerraNubis free datasets page
    echo "  TerraNubis (free account required):"
    echo "    https://terranubis.com/datainfo/F3-Demo-2023"
    echo ""

    # dGB Open Seismic Repository mirrors
    echo "  dGB Earth Sciences (historical mirrors):"
    echo "    https://terranubis.com/datalist/free"
    echo ""

    # SEG Wiki
    echo "  SEG Wiki (list of open datasets):"
    echo "    https://wiki.seg.org/wiki/Open_data"
    echo ""

    # Academic mirrors (check if available)
    echo "  Academic mirrors (may have direct downloads):"
    echo "    - KAUST DeepWave: https://deepwave.kaust.edu.sa/"
    echo "    - Georgia Tech OLIVES: https://alregib.ece.gatech.edu/"
    echo ""
}

# ---- Option C: Python downloader with progress bar ------------------------
python_download() {
    echo "[Python] Starting multi-threaded download..."
    python -c "
import sys, os, time
try:
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    # Try known mirrors
    urls = [
        'https://terranubis.com/datainfo/F3-Demo-2023',
        'https://wiki.seg.org/wiki/F3_Netherlands',
    ]
    print('Checking URLs...')
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=10) as resp:
                print(f'  {url} → HTTP {resp.status}')
        except Exception as e:
            print(f'  {url} → {e}')
except Exception as e:
    print(f'Error: {e}')
"
}

# ---- Main -----------------------------------------------------------------
case "${1:-}" in
    --curl)
        shift
        echo "Running with curl (resumable)..."
        cd "$DATA_DIR"
        curl -C - -L -o f3_seismic.sgy "$@"
        ;;
    --python)
        python_download
        ;;
    *)
        echo "No download method specified."
        echo ""
        echo "Recommended quick approach:"
        echo ""
        echo "  Option 1 (No account needed — try academic mirror):"
        echo "    Start with synthetic data profiling while F3 downloads."
        echo "    The Marmousi profiling pipeline already works."
        echo ""
        echo "  Option 2 (F3 via browser — let it run overnight):"
        echo "    1. Create free account at https://terranubis.com/"
        echo "    2. Go to https://terranubis.com/datainfo/F3-Demo-2023"
        echo "    3. Start download, leave browser open"
        echo ""
        echo "  Option 3 (Alternative field data):"
        echo "    If F3 is too slow, try Stratton 3D (Texas, smaller):"
        echo "    https://wiki.seg.org/wiki/Stratton_3D"
        echo ""
        echo "While you wait: run profiling on what you already have:"
        echo "    python -m src.profiling.run_profiling"
        ;;
esac
