#!/usr/bin/env bash
# The macOS counterpart of check_windows_crt.sh: asserts properties of the shipped dylib that the
# linker does NOT enforce, so a regression would otherwise surface only on a user's machine.
#
#   1. minos <= 14.0 (LC_BUILD_VERSION). The runtime tarball is built for 14.0, and native/CMakeLists.txt
#      pins CMAKE_OSX_DEPLOYMENT_TARGET to match. Unset, Apple clang targets the BUILD host's SDK
#      (26.x on a current runner), and the result loads there and nowhere older -- ld64 says nothing,
#      because nothing about the link is wrong.
#   2. arm64 only. The runtime publishes no x86_64 or universal2 row, so any other slice is a
#      mis-configured build, never a feature.
#   3. Only system libraries in LC_LOAD_DYLIB. A Homebrew or toolchain path (/opt/homebrew, /usr/local,
#      a sanitizer runtime) loads on the build machine and fails with "Library not loaded" anywhere
#      else. The expected set is libSystem and libc++, both under /usr/lib.
#
# Mirrors executorch-runtime-dist's scripts/check-macos-minos.sh, which gates the runtime's own
# archives the same way. It is a positive check: a tool failure, or a missing LC_BUILD_VERSION, fails.
#
# Usage: native/tests/check_macos_dylib.sh [dylib]   (default: the staged macos-arm64 shim)
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
fail() { echo "FAIL: $1"; exit 1; }

MAX_MINOS="14.0"
LIB="${1:-src/main/resources/native/macos-arm64/libexecutorch_djl.dylib}"

if [ "$(uname -s)" != Darwin ]; then
  echo "SKIP: check_macos_dylib needs otool/lipo (macOS host)"; exit 0
fi
[ -f "${LIB}" ] || fail "no dylib at ${LIB}"

# 1. minos. otool prints "minos 14.0" inside the LC_BUILD_VERSION load command.
lc="$(otool -l "${LIB}")" || fail "otool -l failed on ${LIB}"
minos="$(awk '/cmd LC_BUILD_VERSION/ { inlc = 1 } inlc && $1 == "minos" { print $2; exit }' <<<"${lc}")"
[ -n "${minos}" ] || fail "${LIB} has no LC_BUILD_VERSION minos (built without a deployment target?)"
# sort -V is GNU; compare the major.minor fields numerically instead, which BSD sort can do.
newest="$(printf '%s\n%s\n' "${minos}" "${MAX_MINOS}" | sort -t. -k1,1n -k2,2n | tail -1)"
[ "${newest}" = "${MAX_MINOS}" ] \
  || fail "${LIB} minos ${minos} is newer than ${MAX_MINOS}: it would not load on macOS ${MAX_MINOS}"

# 2. Architecture.
archs="$(lipo -archs "${LIB}")" || fail "lipo -archs failed on ${LIB}"
[ "${archs}" = "arm64" ] || fail "${LIB} architectures '${archs}', expected exactly arm64"

# 3. Dependencies. otool -L line 1 is the file name and line 2 the library's own install name
#    (@rpath/libexecutorch_djl.dylib); everything after is a dependency.
deps="$(otool -L "${LIB}" | tail -n +3 | awk '{ print $1 }')" || fail "otool -L failed on ${LIB}"
bad="$(grep -vE '^/usr/lib/|^/System/Library/' <<<"${deps}" || true)"
[ -z "${bad}" ] || fail "${LIB} depends on non-system libraries (will not load elsewhere):
${bad}"

echo "PASS: macOS dylib (minos ${minos} <= ${MAX_MINOS}, ${archs}, $(wc -l <<<"${deps}" | tr -d ' ') system deps)"
