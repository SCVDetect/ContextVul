#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
version=4.0.718
[[ "$(uname -sm)" == "Linux x86_64" ]] || { echo "Use Linux x86_64"; exit 1; }
java -version 2>&1 | grep -q 'version "21\.' || { echo "Use Java 21"; exit 1; }
dest=tools/joern-$version
mkdir -p tools
if [[ ! -x "$dest/joern" ]]; then
  tmp=$(mktemp -d tools/unpack.XXXXXX)
  trap 'rm -rf "$tmp"' EXIT
  zip=tools/joern-$version.zip
  sha=f3ce9f26b9809f1d814444c2b31909c1eef2a634892d47ce0c03af12b8dcfa2b
  if [[ ! -f $zip ]]; then
    curl -fsSL --retry 3 "https://github.com/joernio/joern/releases/download/v$version/joern-cli-linux-x86_64.zip" -o "$zip.part"
    echo "$sha  $zip.part" | sha256sum -c -
    mv "$zip.part" "$zip"
  fi
  echo "$sha  $zip" | sha256sum -c -
  unzip -q "$zip" -d "$tmp"
  root=$(dirname "$(find "$tmp" -name joern -type f |head -1)")
  test -f "$root/joern"
  chmod +x "$root/joern" "$root"/bin/*
  mv "$root" "$dest"
fi
