#!/usr/bin/env bash
# Download the public raw FISH inputs with pinned URLs and verified payloads.
# Git Bash and WSL are supported. Run from any working directory.
set -euo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd -P)
FORCE=0
SCOPE=""
ACTIVE_PART=""
ACTIVE_PART_DIR=""
SHA256_MODE=""
MD5_MODE=""
VERIFY_FAILURES=0

usage() {
    cat <<'USAGE'
Usage: bash src/download_raw_data.sh [--force] SCOPE

Scopes:
  orca           Three commit-pinned ORCA tables (10-kb rpt1/rpt2 and 2-kb rpt1).
  bintu          Eight commit-pinned Bintu tables, including auxin conditions.
  takei          Takei archive, two selected CSV payloads, and Springer annotation.
  fig06          Only ORCA 10-kb rpt1/rpt2, untreated Bintu 28/34, and Takei.
  all-supported  Every source implemented here: GitHub, Zenodo, and Springer only.
                 This is NOT a downloader for the 4DN/GEO or other legacy inputs.
  verify         Check every supported file and archive without network access.

Options:
  --force        Redownload and re-extract the selected scope, replacing files only
                 after their replacements pass verification.
  -h, --help     Show this help.

Downloads use .part files and atomic rename after byte-size and checksum checks.
Existing valid files are skipped. The verified Takei ZIP is intentionally retained
at data/raw/archives/DNAseqFISH+.zip so extraction can be reproduced without another
large download; only the two registered CSV members are extracted.
USAGE
}

cleanup() {
    if [ -n "$ACTIVE_PART" ]; then
        rm -f -- "$ACTIVE_PART"
    fi
    if [ -n "$ACTIVE_PART_DIR" ]; then
        rm -rf -- "$ACTIVE_PART_DIR"
    fi
}
trap cleanup EXIT

while [ "$#" -gt 0 ]; do
    case "$1" in
        --force)
            FORCE=1
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            if [ "$#" -ne 1 ] || [ -n "$SCOPE" ]; then
                usage >&2
                exit 2
            fi
            SCOPE=$1
            ;;
        -*)
            printf 'Unknown option: %s\n' "$1" >&2
            usage >&2
            exit 2
            ;;
        *)
            if [ -n "$SCOPE" ]; then
                printf 'Only one scope may be supplied.\n' >&2
                usage >&2
                exit 2
            fi
            SCOPE=$1
            ;;
    esac
    shift
done

if [ -z "$SCOPE" ]; then
    usage >&2
    exit 2
fi
if [ "$SCOPE" = "verify" ] && [ "$FORCE" -ne 0 ]; then
    printf '%s\n' '--force cannot be combined with verify.' >&2
    exit 2
fi

# Fields: scopes, exact source URL, repository-relative destination, bytes,
# checksum algorithm, checksum. Whitespace in URLs is percent-encoded.
# Keeping the manifest separate from its parser makes review straightforward.
full_manifest() {
    cat <<'MANIFEST'
orca,fig06 https://media.githubusercontent.com/media/MinheeparkLab/BXC-ORCA-data/c565bf11ce23ecf3e32af23404af3a9bbb37a741/ORCA_WT_10kb_rpt1.csv data/raw/fish/ORCA_WT_10kb_rpt1.txt 73543694 sha256 0cf785864d2450158480a899afa63ad2148256e3f18ca8ee31e8b3658634f5d5
orca,fig06 https://media.githubusercontent.com/media/MinheeparkLab/BXC-ORCA-data/c565bf11ce23ecf3e32af23404af3a9bbb37a741/ORCA_WT_10kb_rpt2.csv data/raw/fish/ORCA_WT_10kb_rpt2.txt 269896785 sha256 b107e92ca386012bda51d82a1f0557d2253d4d0fa0a3877bf41d90931701f4bf
orca https://media.githubusercontent.com/media/MinheeparkLab/BXC-ORCA-data/c565bf11ce23ecf3e32af23404af3a9bbb37a741/ORCA_WT_2kb_rpt1.csv data/raw/fish/ORCA_WT_2kb_rpt1.txt 216500793 sha256 19e6ca0930e89e35876ac0414a8c7efa783f7aec867d5a1fa6ae01cbcadc2a7d
bintu https://raw.githubusercontent.com/BogdanBintu/ChromatinImaging/1371c5763c7afcbcdfd2fb03cf8c19ca8cb7ede8/Data/IMR90_chr21-18-20Mb.csv data/raw/fish/IMR90_chr21-18-20Mb.csv 2004967 sha256 aa8f82cd0f8087d5b75d2b14b8f7a80b5932b2ce8e79e16f0d42870a4df32538
bintu https://raw.githubusercontent.com/BogdanBintu/ChromatinImaging/1371c5763c7afcbcdfd2fb03cf8c19ca8cb7ede8/Data/IMR90_chr21-28-30Mb.csv data/raw/fish/IMR90_chr21-28-30Mb.csv 7795158 sha256 1dfeb57a71227d457bb78e3bb6e936911c371ab20dfd18bbeca8c19a233adfeb
bintu https://raw.githubusercontent.com/BogdanBintu/ChromatinImaging/1371c5763c7afcbcdfd2fb03cf8c19ca8cb7ede8/Data/A549_chr21-28-30Mb.csv data/raw/fish/A549_chr21-28-30Mb.csv 6278287 sha256 2880c861c0b2655f4cf45886995c606f6b9b3ee5c4721f6bc0d933356d94729a
bintu https://raw.githubusercontent.com/BogdanBintu/ChromatinImaging/1371c5763c7afcbcdfd2fb03cf8c19ca8cb7ede8/Data/K562_chr21-28-30Mb.csv data/raw/fish/K562_chr21-28-30Mb.csv 20080720 sha256 5dd6bc64c8a5756a959d8a418861fd4dca0cf31ad98efa1fee338c32bdd2e557
bintu,fig06 https://raw.githubusercontent.com/BogdanBintu/ChromatinImaging/1371c5763c7afcbcdfd2fb03cf8c19ca8cb7ede8/Data/HCT116_chr21-28-30Mb_untreated.csv data/raw/fish/HCT116_chr21-28-30Mb_untreated.csv 3122111 sha256 abb6214dcbd975daa145c9fda9e7e1a2c7dc4293a12d886e93dff01ea7f6deca
bintu https://raw.githubusercontent.com/BogdanBintu/ChromatinImaging/1371c5763c7afcbcdfd2fb03cf8c19ca8cb7ede8/Data/HCT116_chr21-28-30Mb_6h%20auxin.csv data/raw/fish/HCT116_chr21-28-30Mb_6h_auxin.csv 11786694 sha256 a737658afec6454ef53e897a1540f7813e2ebfb8eb503ed0aadc9345eee6297f
bintu,fig06 https://raw.githubusercontent.com/BogdanBintu/ChromatinImaging/1371c5763c7afcbcdfd2fb03cf8c19ca8cb7ede8/Data/HCT116_chr21-34-37Mb_untreated.csv data/raw/fish/HCT116_chr21-34-37Mb_untreated.csv 24183026 sha256 b6f4b9b6f4c881a487fda80cf5d7323b274cf2d6c2e534d41aea6bc7d6ff4a99
bintu https://raw.githubusercontent.com/BogdanBintu/ChromatinImaging/1371c5763c7afcbcdfd2fb03cf8c19ca8cb7ede8/Data/HCT116_chr21-34-37Mb_6h%20auxin.csv data/raw/fish/HCT116_chr21-34-37Mb_6h_auxin.csv 19454286 sha256 f26a006e9bcadb55b4d99b641302a2b64df234ca3d875101d1a0401e313ae6a0
takei,fig06 https://zenodo.org/api/records/3735329/files/DNAseqFISH+.zip/content data/raw/archives/DNAseqFISH+.zip 143955432 md5 c4e7b23df669bbc7ef9b1436712b4a2c
takei,fig06 https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-020-03126-2/MediaObjects/41586_2020_3126_MOESM2_ESM.xlsx data/raw/fish/takei_2021/41586_2020_3126_MOESM2_ESM.xlsx 103835 sha256 af71f55bc17657c4803291fd43a2fa00d77d5cebc7a6db608850b3d47c7bd6a2
MANIFEST
}

require_command() {
    if ! command -v "$1" >/dev/null 2>&1; then
        printf 'Required command is not installed: %s\n' "$1" >&2
        exit 127
    fi
}

ensure_sha256() {
    if [ -n "$SHA256_MODE" ]; then
        return
    fi
    if command -v sha256sum >/dev/null 2>&1; then
        SHA256_MODE=sha256sum
    elif command -v shasum >/dev/null 2>&1; then
        SHA256_MODE=shasum
    else
        printf '%s\n' 'Install sha256sum or shasum for SHA-256 verification.' >&2
        exit 127
    fi
}

ensure_md5() {
    if [ -n "$MD5_MODE" ]; then
        return
    fi
    if command -v md5sum >/dev/null 2>&1; then
        MD5_MODE=md5sum
    elif command -v md5 >/dev/null 2>&1; then
        MD5_MODE=md5
    else
        printf '%s\n' 'Install md5sum or md5 for Takei archive verification.' >&2
        exit 127
    fi
}

sha256_file() {
    ensure_sha256
    if [ "$SHA256_MODE" = "sha256sum" ]; then
        sha256sum "$1" | awk '{print $1}'
    else
        shasum -a 256 "$1" | awk '{print $1}'
    fi
}

md5_file() {
    ensure_md5
    if [ "$MD5_MODE" = "md5sum" ]; then
        md5sum "$1" | awk '{print $1}'
    else
        md5 -q "$1"
    fi
}

verify_file() {
    local path=$1
    local expected_bytes=$2
    local algorithm=$3
    local expected_sum=$4
    local actual_bytes actual_sum

    if [ ! -f "$path" ]; then
        printf 'Missing or not a regular file: %s\n' "$path" >&2
        return 1
    fi
    if [ "$expected_bytes" != "-" ]; then
        actual_bytes=$(wc -c < "$path")
        actual_bytes=${actual_bytes//[[:space:]]/}
        if [ "$actual_bytes" != "$expected_bytes" ]; then
            printf 'Size mismatch for %s: got %s, expected %s bytes\n' \
                "$path" "$actual_bytes" "$expected_bytes" >&2
            return 1
        fi
    fi
    case "$algorithm" in
        sha256)
            actual_sum=$(sha256_file "$path")
            ;;
        md5)
            actual_sum=$(md5_file "$path")
            ;;
        *)
            printf 'Unsupported checksum algorithm: %s\n' "$algorithm" >&2
            return 2
            ;;
    esac
    actual_sum=$(printf '%s' "$actual_sum" | tr 'A-F' 'a-f')
    if [ "$actual_sum" != "$expected_sum" ]; then
        printf '%s mismatch for %s: got %s, expected %s\n' \
            "$algorithm" "$path" "$actual_sum" "$expected_sum" >&2
        return 1
    fi
    return 0
}

fetch_file() {
    local url=$1
    local relative=$2
    local expected_bytes=$3
    local algorithm=$4
    local expected_sum=$5
    local destination="$ROOT/$relative"

    if [ "$FORCE" -eq 0 ] && verify_file "$destination" "$expected_bytes" "$algorithm" "$expected_sum"; then
        printf 'SKIP valid %s\n' "$relative"
        return
    fi
    if [ -e "$destination" ] && [ ! -f "$destination" ]; then
        printf 'Destination exists but is not a regular file: %s\n' "$destination" >&2
        exit 1
    fi
    mkdir -p -- "$(dirname -- "$destination")"
    ACTIVE_PART="$destination.part"
    rm -f -- "$ACTIVE_PART"
    printf 'GET %s\n  -> %s\n' "$url" "$relative"
    curl --fail --location --retry 3 --connect-timeout 30 \
        --output "$ACTIVE_PART" "$url"
    if ! verify_file "$ACTIVE_PART" "$expected_bytes" "$algorithm" "$expected_sum"; then
        printf 'Refusing to install unverified download: %s\n' "$relative" >&2
        exit 1
    fi
    mv -f -- "$ACTIVE_PART" "$destination"
    ACTIVE_PART=""
    printf 'OK verified %s\n' "$relative"
}

entry_selected() {
    local entry_scopes=$1
    local wanted=$2
    if [ "$wanted" = "all-supported" ]; then
        return 0
    fi
    case ",$entry_scopes," in
        *",$wanted,"*) return 0 ;;
        *) return 1 ;;
    esac
}

download_direct() {
    local wanted=$1
    local scopes url relative bytes algorithm checksum
    while read -r scopes url relative bytes algorithm checksum; do
        if entry_selected "$scopes" "$wanted"; then
            fetch_file "$url" "$relative" "$bytes" "$algorithm" "$checksum"
        fi
    done < <(full_manifest)
}

extract_takei_member() {
    local archive=$1
    local member=$2
    local relative=$3
    local expected_sum=$4
    local destination="$ROOT/$relative"
    local extracted

    if [ "$FORCE" -eq 0 ] && verify_file "$destination" - sha256 "$expected_sum"; then
        printf 'SKIP valid %s\n' "$relative"
        return
    fi
    if [ -e "$destination" ] && [ ! -f "$destination" ]; then
        printf 'Destination exists but is not a regular file: %s\n' "$destination" >&2
        exit 1
    fi
    mkdir -p -- "$(dirname -- "$destination")"
    ACTIVE_PART_DIR="$destination.part.d"
    rm -rf -- "$ACTIVE_PART_DIR"
    mkdir -p -- "$ACTIVE_PART_DIR"
    printf 'EXTRACT %s\n  -> %s\n' "$member" "$relative"
    unzip -j -o "$archive" "$member" -d "$ACTIVE_PART_DIR" >/dev/null
    extracted="$ACTIVE_PART_DIR/${member##*/}"
    if ! verify_file "$extracted" - sha256 "$expected_sum"; then
        printf 'Refusing to install unverified archive member: %s\n' "$member" >&2
        exit 1
    fi
    mv -f -- "$extracted" "$destination"
    rm -rf -- "$ACTIVE_PART_DIR"
    ACTIVE_PART_DIR=""
    printf 'OK verified %s\n' "$relative"
}

process_takei() {
    local archive="$ROOT/data/raw/archives/DNAseqFISH+.zip"
    printf '%s\n' 'Testing retained Takei ZIP integrity with unzip -t.'
    unzip -t "$archive" >/dev/null
    extract_takei_member "$archive" \
        'DNAseqFISH+/DNAseqFISH+25kbloci-E14-replicate1.csv' \
        'data/raw/fish/takei_2021/DNAseqFISH+25kbloci-E14-replicate1.csv' \
        '193c2964c0a2d0733f8933216755fec96e6e67db041bb1125c4cf915c1842702'
    extract_takei_member "$archive" \
        'DNAseqFISH+/DNAseqFISH+25kbloci-E14-replicate2.csv' \
        'data/raw/fish/takei_2021/DNAseqFISH+25kbloci-E14-replicate2.csv' \
        '67c91c6ed91e363bed4b785b60fa32387c7d25151606b075e22793a8492f7460'
    printf '%s\n' 'Takei archive retained at data/raw/archives/DNAseqFISH+.zip.'
}

check_file() {
    local relative=$1
    local bytes=$2
    local algorithm=$3
    local checksum=$4
    if verify_file "$ROOT/$relative" "$bytes" "$algorithm" "$checksum"; then
        printf 'OK %s\n' "$relative"
    else
        VERIFY_FAILURES=$((VERIFY_FAILURES + 1))
    fi
}

verify_all() {
    local scopes url relative bytes algorithm checksum
    while read -r scopes url relative bytes algorithm checksum; do
        check_file "$relative" "$bytes" "$algorithm" "$checksum"
    done < <(full_manifest)

    local archive="$ROOT/data/raw/archives/DNAseqFISH+.zip"
    if [ -f "$archive" ]; then
        if unzip -t "$archive" >/dev/null; then
            printf 'OK unzip -t data/raw/archives/DNAseqFISH+.zip\n'
        else
            printf 'Archive integrity check failed: %s\n' "$archive" >&2
            VERIFY_FAILURES=$((VERIFY_FAILURES + 1))
        fi
    fi
    check_file 'data/raw/fish/takei_2021/DNAseqFISH+25kbloci-E14-replicate1.csv' \
        - sha256 '193c2964c0a2d0733f8933216755fec96e6e67db041bb1125c4cf915c1842702'
    check_file 'data/raw/fish/takei_2021/DNAseqFISH+25kbloci-E14-replicate2.csv' \
        - sha256 '67c91c6ed91e363bed4b785b60fa32387c7d25151606b075e22793a8492f7460'

    if [ "$VERIFY_FAILURES" -ne 0 ]; then
        printf 'Verification failed for %d item(s).\n' "$VERIFY_FAILURES" >&2
        exit 1
    fi
    printf '%s\n' 'All supported downloads and extracted Takei payloads are valid.'
}

case "$SCOPE" in
    orca|bintu|takei|fig06|all-supported)
        require_command curl
        ensure_sha256
        if [ "$SCOPE" != "orca" ] && [ "$SCOPE" != "bintu" ]; then
            require_command unzip
            ensure_md5
        fi
        download_direct "$SCOPE"
        if [ "$SCOPE" = "takei" ] || [ "$SCOPE" = "fig06" ] || [ "$SCOPE" = "all-supported" ]; then
            process_takei
        fi
        ;;
    verify)
        require_command unzip
        ensure_sha256
        ensure_md5
        verify_all
        ;;
    *)
        printf 'Unknown scope: %s\n' "$SCOPE" >&2
        usage >&2
        exit 2
        ;;
esac
