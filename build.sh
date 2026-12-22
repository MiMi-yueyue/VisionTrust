#!/usr/bin/env bash
# FewShotMed 构建脚本（Linux / macOS，纯 JDK，无第三方依赖）
set -e
cd "$(dirname "$0")"
OUT=out/classes
mkdir -p "$OUT"
find src -name "*.java" > out/sources.txt
javac -encoding UTF-8 -nowarn -d "$OUT" @out/sources.txt
echo "[build] OK -> $OUT"
if [ "${1:-}" = "test" ]; then
  java -cp "$OUT" medfsl.SelfTest
fi
