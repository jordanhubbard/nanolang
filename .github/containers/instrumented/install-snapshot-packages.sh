#!/bin/bash
# I fetch package archives in parallel, then install from the verified cache.
set -euo pipefail

plan=$(mktemp)
trap 'rm -f "$plan" "$plan.queue"' EXIT

# I use the same solver options for the plan and the offline install.
install_options=(install -y --no-install-recommends)
export DEBIAN_FRONTEND=noninteractive
apt-get --print-uris -qq -o Acquire::ForceHash=SHA256 "${install_options[@]}" "$@" > "$plan"

# Each record contains APT's URI, cache basename, byte count, and SHA-256.
uri_pattern="^'https://snapshot\.ubuntu\.com/ubuntu/[0-9]{8}T[0-9]{6}Z/pool/[^'[:space:]]+'$"
while read -r uri filename size hash extra; do
    if [[ ! $uri =~ $uri_pattern || ! $filename =~ ^[a-zA-Z0-9][a-zA-Z0-9._+%~:-]*\.deb$ ||
          ! $size =~ ^[0-9]+$ || ! $hash =~ ^SHA256:[0-9a-f]{64}$ || -n $extra ]]; then
        echo "I require a pinned Ubuntu package URI and SHA-256 from APT." >&2
        exit 1
    fi
    printf '%s\0' "${uri:1:-1}" "$filename" "$hash"
done < "$plan" > "$plan.queue"

# I prepare APT's private staging directory before starting its sandboxed workers.
install -d -o _apt -g root -m 0700 /var/cache/apt/archives/partial
xargs -0 -r -n 3 -P 8 bash -ec '
    archive=/var/cache/apt/archives
    /usr/lib/apt/apt-helper -o Acquire::Retries=2 download-file "$1" "$archive/partial/$2" "$3"
    mv -- "$archive/partial/$2" "$archive/$2"
' snapshot-package < "$plan.queue"

apt-get --no-download "${install_options[@]}" "$@"
