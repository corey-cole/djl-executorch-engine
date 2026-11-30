#!/usr/bin/env bash
# Portable replacements for the GNU-only idioms the native/ scripts used to call directly. macOS ships
# BSD userland: its grep has no -P (PCRE, so no \K) and no -z, and there is no nproc. Every script and
# test that ran those got the same opaque failure on a Mac ("grep: invalid option -- P"), so the
# replacements live in one place rather than as per-script copies that drift.
#
# Sourced, never executed. Written for bash 3.2 too: /bin/bash on macOS is 3.2, and the scripts with a
# `#!/bin/bash` shebang run under it.
#
# Mirrors executorch-runtime-dist's scripts/lib/portable.sh (its PR #67), which hit the same set.

# Host OS family: linux | macos | windows. Windows means Git-Bash/MSYS.
et_host_os() {
  case "$(uname -s)" in
    MINGW*|MSYS*) echo windows ;;
    Darwin)       echo macos ;;
    *)            echo linux ;;
  esac
}

# Logical CPU count: nproc (GNU coreutils), then sysctl (macOS/BSD), then NUMBER_OF_PROCESSORS
# (Windows), then 4.
et_ncpu() {
  nproc 2>/dev/null \
    || sysctl -n hw.ncpu 2>/dev/null \
    || echo "${NUMBER_OF_PROCESSORS:-4}"
}

# Verify FILE against an expected SHA-256. sha256sum is GNU coreutils; macOS before 26 has only
# shasum (Perl), which takes the same `<sha>  <file>` line with -a 256.
# Usage: et_sha256_check <sha> <file>
et_sha256_check() {
  if command -v sha256sum >/dev/null 2>&1; then
    echo "$1  $2" | sha256sum -c -
  else
    echo "$1  $2" | shasum -a 256 -c -
  fi
}

# The first quoted value of a `set(NAME "value")` in a CMake file, where the value may sit on the
# line after the name (the pin's URL rows do). Replaces `grep -oPz 'set\(NAME\s+"\K[^"]+'`.
#
# The name must be followed by whitespace or end of line, never another name character: the pin has
# both ET_RUNTIME_OPENVINO_URL_windows-x86_64 and ..._windows-x86_64-static, and a prefix match on
# the first would return the second's alias text. Prints nothing (and succeeds) when absent.
# Usage: et_cmake_set_value <NAME> <file>
et_cmake_set_value() {
  awk -v name="$1" '
    !found {
      p = index($0, "set(" name)
      if (p == 0) next
      rest = substr($0, p + length("set(" name))
      if (rest != "" && rest !~ /^[ \t]/) next
      found = 1
      $0 = rest
    }
    found {
      if (match($0, /"[^"]*"/)) { print substr($0, RSTART + 1, RLENGTH - 2); exit }
    }
  ' "$2"
}

# The value of a `key=value` line. Replaces `grep -oP '^key=\K.*'`. Prints nothing when absent.
# Usage: et_kv <key> <file>
et_kv() {
  awk -v k="$1" 'index($0, k "=") == 1 { print substr($0, length(k) + 2); exit }' "$2"
}
