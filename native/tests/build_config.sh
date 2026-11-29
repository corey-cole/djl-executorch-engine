#!/usr/bin/env bash
# Host-fast test of build.sh's config seam via PRINT_BUILD_CONFIG, plus a guard that Stage-A is gone.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
fail() { echo "FAIL: $1"; exit 1; }

out="$(PRINT_BUILD_CONFIG=1 bash native/build.sh)"
# The shipped runtime variant is an engine-side decision keyed on the platform, not a mirror of what
# the pin publishes. All four shipped platforms are provisioned, so this asserts build.sh reaches
# the shared selector at all; native/tests/variant_select.sh covers the rule for every identity.
grep -q 'ET_RUNTIME_VARIANT=devtools' <<<"${out}" || fail "linux-x86_64 must default to devtools"
grep -q 'STAGE_SO=1'                  <<<"${out}" || fail "default STAGE_SO not 1"
grep -q 'NATIVE_BUILD_DIR=native/build\b' <<<"${out}" || fail "default NATIVE_BUILD_DIR changed"

out="$(ET_RUNTIME_VARIANT=bare STAGE_SO=0 NATIVE_BUILD_DIR=/tmp/nb ET_INSTALL=/tmp/xi \
       PRINT_BUILD_CONFIG=1 bash native/build.sh)"
grep -q 'ET_RUNTIME_VARIANT=bare'  <<<"${out}" || fail "variant override ignored"
grep -q 'STAGE_SO=0'               <<<"${out}" || fail "STAGE_SO override ignored"
grep -q 'NATIVE_BUILD_DIR=/tmp/nb\b' <<<"${out}" || fail "NATIVE_BUILD_DIR override ignored"
grep -q 'ET_INSTALL=/tmp/xi\b'     <<<"${out}" || fail "ET_INSTALL passthrough missing"
# Emptying the list is how a platform leaves it, so the list is what decides -- not a hardcoded
# platform name buried in the variant default. Host-independent: it removes the host's own entry
# rather than depending on which platform this runs on.
out="$(ET_DEVTOOLS_SUPPORTED_PLATFORMS= PRINT_BUILD_CONFIG=1 bash native/build.sh)"
grep -q 'ET_RUNTIME_VARIANT=logging' <<<"${out}" \
  || fail "a platform absent from ET_DEVTOOLS_SUPPORTED_PLATFORMS must fall back to logging"

# An explicit variant still wins over the list, so benchmarking is unaffected.
out="$(ET_RUNTIME_VARIANT=bare PRINT_BUILD_CONFIG=1 bash native/build.sh)"
grep -q 'ET_RUNTIME_VARIANT=bare' <<<"${out}" || fail "explicit variant must beat the platform list"

# Stage-A must be fully gone from build.sh.
grep -qE 'SKIP_ET_BUILD|EXECUTORCH_ENABLE_LOGGING|torch==2\.12|avx512vnni' native/build.sh \
  && fail "Stage-A remnants still present in build.sh"

# Requirement assertions must fail BY NAME, not as a confusing failure ten steps later. These drive
# the JAVA_HOME and ninja assertions; they are behavioural (run the script, read what it says) and
# host-independent, since each one removes a requirement rather than depending on what this host has.
rc=0
out="$(JAVA_HOME=/nonexistent bash native/build.sh 2>&1)" || rc=$?
test "${rc}" -ne 0 || fail "build.sh must fail when the JDK headers are absent"
grep -q 'jni_md.h\|JAVA_HOME' <<<"${out}" || fail "JDK failure must name what is missing"
# The remedy is per host: on Linux the pinned container supplies a JDK, on macOS (which has no
# container path) java_home is how a JDK is found.
if [ "$(uname -s)" = Darwin ]; then
  grep -q 'java_home' <<<"${out}" || fail "JDK failure on macOS must point at /usr/libexec/java_home"
else
  grep -q 'local_build_wrapper.sh' <<<"${out}" || fail "JDK failure must point at the wrapper"
fi

# Ninja must still be absent AFTER the JDK assertion passes, so supply a real JDK root derived
# host-independently from `java`; if the host has no java, the ninja path cannot be exercised
# (build.sh asserts JDK first) and the subtest is skipped.
JDK_ROOT="$(readlink -f "$(command -v java 2>/dev/null)" 2>/dev/null)" \
  && JDK_ROOT="$(dirname "$(dirname "${JDK_ROOT}")")"
# On macOS `java` is a /usr/bin stub, so readlink finds no JDK; java_home is the real lookup there.
# The PATH must keep /usr/bin:/bin on macOS: build.sh calls uname to pick the host arm, and with no
# uname it would take the Linux arm and fail on the JDK instead. Homebrew's ninja lives outside them.
JNI_MD=linux; NO_NINJA_PATH=/nonexistent-bin
if [ "$(uname -s)" = Darwin ]; then
  JDK_ROOT="$(/usr/libexec/java_home 2>/dev/null || true)"
  JNI_MD=darwin; NO_NINJA_PATH=/usr/bin:/bin:/usr/sbin:/sbin
fi
if [ -n "${JDK_ROOT:-}" ] && [ -f "${JDK_ROOT}/include/${JNI_MD}/jni_md.h" ]; then
  rc=0
  out="$(JAVA_HOME="${JDK_ROOT}" PATH="${NO_NINJA_PATH}" /bin/bash native/build.sh 2>&1)" || rc=$?
  test "${rc}" -ne 0 || fail "build.sh must fail when ninja is absent"
  grep -q 'ninja not on PATH' <<<"${out}" || fail "toolchain failure must name ninja"
fi

echo "PASS: build.sh config"
