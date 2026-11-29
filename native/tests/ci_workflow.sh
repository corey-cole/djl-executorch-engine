#!/usr/bin/env bash
# Host-fast assertions on the native-build workflow (no runner needed).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
fail() { echo "FAIL: $1"; exit 1; }

# The Windows job's own block: from its key to the next top-level job key. Scoped, so a check cannot
# pass on text from a later job (build-executorch-shim-macos follows it), and short enough to land in
# the pipe in one write -- streaming the whole file tail into `grep -q` raced under pipefail.
windows_job() {
  awk '/^  build-executorch-shim-windows:/{f=1; print; next} f && /^  [^ #]/{exit} f' "${WFJOB}"
}
# The caller workflow. The build steps themselves live in the reusable job below — asserting them
# against this file is what made this suite red on main.
WF=".github/workflows/native-build.yml"
# The reusable workflow that actually builds the shim (both platforms).
WFJOB=".github/workflows/native-build-job.yml"

grep -q 'pytorch/executorch' "${WFJOB}" && fail "ExecuTorch checkout must be removed"
grep -q 'gh attestation verify' "${WFJOB}" || fail "attestation verify step missing"
grep -q 'measly-java-learning/executorch-runtime-dist' "${WFJOB}" || fail "attestation repo missing"
grep -q 'native/build.sh' "${WFJOB}" || fail "shim build step missing"
grep -q 'native-build-job.yml' "${WF}" || fail "caller must delegate to the reusable job"

# Windows shim job: a sibling job in the reusable workflow (not a separate file), so publish.yml's
# single `uses:` + executorch-libs-* pattern keeps working unchanged.
grep -q 'build-executorch-shim-windows' "${WFJOB}" || fail "windows shim job missing"
grep -q 'runs-on: windows-2022'         "${WFJOB}" || fail "windows job must run on windows-2022"
grep -q 'vswhere'                       "${WFJOB}" || fail "windows job must discover VS via vswhere"
grep -q 'products \*'                   "${WFJOB}" || fail "vswhere must be edition-agnostic (-products *)"
# Discovery is hoisted into one step and shared via $GITHUB_ENV; the consuming steps only activate.
# If that step is dropped, VS_PATH is empty everywhere and each consumer throws — assert it exists so
# the regression is caught here rather than on a runner.
grep -q 'VS_PATH=\$vsPath'              "${WFJOB}" || fail "VS discovery must publish VS_PATH to GITHUB_ENV"
# Out-File -Encoding utf8 writes a BOM under Windows PowerShell 5.1, and a BOM in GITHUB_ENV makes the
# runner parse the first name as "<BOM>VS_PATH" — every consumer then sees an empty value.
grep -q 'Out-File.*GITHUB_ENV'          "${WFJOB}" && fail "write GITHUB_ENV with Add-Content, not Out-File (BOM risk)"
grep -q 'executorch-libs-windows-x86_64' "${WFJOB}" || fail "windows artifact name missing"
# Scope the QA assertion to the windows job block (it is the last job in the file, so from its header to
# EOF). A bare `grep build_qa.sh "${WFJOB}"` is vacuous — the linux job runs build_qa.sh too, so it would
# stay green even if the windows QA step were deleted.
windows_job | grep -q 'build_qa.sh' \
  || fail "windows QA step missing (build_qa.sh not invoked in the windows job)"
# linux-aarch64 is an active matrix row; its identity is the arm runner, asserted below.
grep -qE '^\s*- platform: linux-aarch64' "${WFJOB}" || fail "linux-aarch64 matrix row missing"
# awk prints only the row's own runner line and exits. Printing the rest of the file into `grep -q`
# raced under pipefail: grep exits on the first match, awk takes SIGPIPE writing the remainder, and
# the pipeline reports 141 -- a failure that appeared once the file grew past a pipe buffer.
awk '/platform: linux-aarch64/{f=1} f && /runner:/{print; exit}' "${WFJOB}" \
  | grep -q 'runner: ubuntu-24.04-arm' \
  || fail "aarch64 row must run on ubuntu-24.04-arm"

# The image is a manifest list, so the aarch64 row needs no image of its own and no arch-specific
# JDK -- it needs only an arm runner. Its identity is the runner, asserted just above.

# The image is pulled, never built here. Layer caching stays banned: its scopes collide across the
# arch rows (#38).
grep -q 'build-push-action'   "${WFJOB}" && fail "workflow must not build an image"
grep -q 'setup-buildx-action' "${WFJOB}" && fail "workflow must not set up buildx"
grep -q 'type=gha'            "${WFJOB}" && fail "workflow must not use the GHA layer cache"
grep -q 'corretto'            "${WFJOB}" && fail "workflow must not download a JDK (image supplies JAVA_HOME)"
grep -q 'ET_BUILD_IMAGE'      "${WFJOB}" || fail "workflow must run against the pinned image"
test -f .github/workflows/warm-build-image.yml && fail "warm-build-image.yml must be deleted"
test -d docker && fail "docker/ must be deleted"

# Digest, not tag: `:main` moves on every publish, which is the exact failure the pin exists to
# prevent -- a toolchain rebuilding underneath a green tree.
grep -q 'engine-build@sha256:' .engine-build-image || fail ".engine-build-image must pin a digest, not a tag"

# The Windows provenance gate must attest the row the build actually links (-static, /MT). The /MD row
# is still in the pin file, so a pattern without the suffix keeps matching and keeps PASSING while
# verifying the wrong tarball — a silent supply-chain hole, which is why this is asserted here.
# Scoped to the windows job block: the linux job has its own attestation step, so an unscoped grep
# would stay green even if the windows one regressed.
windows_job \
  | grep -q 'logging-windows-x86_64-static' \
  || fail "windows provenance gate must attest the -static tarball"

# The CRT gate is what stands in for the (unavailable) clean-image test, so its absence from the
# windows job would silently remove the only evidence behind the "no VC++ redist needed" claim.
windows_job \
  | grep -q 'check_windows_crt.sh' \
  || fail "windows CRT gate missing (check_windows_crt.sh not invoked in the windows job)"

# The QA tree needs its own scan: the workflow step above covers native/build (the shim), which does
# not contain Catch2. Scoped to build_qa.sh's windows branch — the linux branch neither has nor needs
# this, so an unscoped grep would stay green if the windows call were deleted.
awk '/ET_HOST_OS.*=.*"windows"/{f=1} f' native/build_qa.sh \
  | grep -q 'check_windows_crt.sh native/asan' \
  || fail "build_qa.sh windows branch must scan the QA tree (Catch2 CRT)"

# Python is optional; if present, assert the file is valid YAML.
if command -v python3 >/dev/null 2>&1 && python3 -c 'import yaml' 2>/dev/null; then
  python3 -c "import yaml,sys; yaml.safe_load(open('${WF}')); yaml.safe_load(open('${WFJOB}')); print('yaml ok')" \
    || fail "workflow is not valid YAML"
fi
echo "PASS: ci workflow"
