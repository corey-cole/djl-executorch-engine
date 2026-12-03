# CI Native Build — ExecuTorch Desktop Binaries

> **Status:** design note (2026-06-28). Captures the CI/packaging implications discovered while
> executing the [native-build feasibility plan](superpowers/plans/2026-06-28-executorch-desktop-linux-native-build.md).
> Informs a future "Task 3" (production packaging) and the eventual engine release pipeline.
> Companion to the top-level [`djl-executorch-engine-design.md`](../djl-executorch-engine-design.md).

## Problem

The DJL ExecuTorch engine will bundle a native shared library (`libexecutorch_djl.so` and
its per-platform siblings) so users get inference without a local C++ toolchain. Producing that
binary required **non-standard build options**, so CI cannot simply pull a prebuilt runtime — it
must reproduce the build. This note records what that means.

## What we actually ship (measured)

The spike `.so` (linux-x86_64, built against ExecuTorch v1.3.1) is **self-contained**: the
ExecuTorch runtime, XNNPACK, and op kernels are statically linked in. Its only dynamic
dependencies are the universal C/C++ runtime libraries.

```
$ ldd libexecutorch_djl.so
    libstdc++.so.6, libm.so.6, libgcc_s.so.1, libc.so.6, ld-linux-x86-64.so.2
```

Implication: **distribution is one self-contained `.so` per platform**, dropped into the JAR
under `native/<platform>/`. No transitive native dependency chain to manage (unlike libtorch).

## The central constraint: the build environment sets the portability floor

Because the runtime + XNNPACK are statically baked in, the **glibc/libstdc++ versions of the
build host become the *minimum* the user's machine must have.** Measured on the spike artifact,
which was built on Ubuntu 24.04 (glibc 2.39):

```
$ objdump -T libexecutorch_djl.so | grep -oE 'GLIBC_[0-9.]+' | sort -V | tail -1
GLIBC_2.38
```

A floor of **glibc 2.38** excludes most deployment targets: RHEL/Rocky 8 (2.28), Ubuntu
20.04/22.04 (2.31/2.35), Debian 11 (2.31), Amazon Linux 2 (2.26). **A binary built on a dev box
is not distributable.**

**Fix (industry standard):** build inside an **old-glibc container** so the floor is low:
- `manylinux_2_28` → glibc 2.28 (covers RHEL 8+, modern Ubuntu/Debian). **This is the floor — see below.**
- `manylinux2014` → glibc 2.17 (maximum reach; matches what PyTorch/ONNX Runtime ship) — **not achievable for us, see below.**

**The floor is decided *for* us by a build-time dependency, not chosen.** ExecuTorch hard-pins torch
(`install_requirements.py`: `torch==2.13.0` at ET 1.4.1, `torch==2.14.0` at ET 1.5.1, `torch==2.15.0`
at the current ET 1.6.0), and the ExecuTorch runtime build *imports* torch at configure time
(`find_package_torch_headers`, `CMakeLists.txt:718` at ET 1.5.1). But `torch 2.13.0`'s `libtorch_cpu.so` requires **`GLIBC_2.28`**
(measured: `objdump -T` on the wheel's `.so`), and the `2.14.0+cpu` and `2.15.0+cpu` wheels are likewise tagged
`manylinux_2_28` (not re-measured). So `import torch` cannot load in a `manylinux2014` (glibc 2.17)
container — the ET runtime build fails there regardless of Python version. The build container must be
**`manylinux_2_28`** (and Python **3.12** / `cp312`, since torch 2.13.0 shipped no cp310 wheels). Because
the runtime + shim are statically combined in that container, the **shipped `.so` inherits the glibc
2.28 floor.** Note torch is *build-time only* — it is not linked into our `.so` (our artifact is
self-contained ExecuTorch, no torch); the floor propagates solely via the container's own glibc.
Reaching 2.17 would require building ET without importing a glibc-2.28 torch — not worth it against
ET's hard torch pin.

This applies to **both** the ExecuTorch runtime build **and** the shim build, since they are
statically combined into one object. macOS and Windows have analogous floors
(`MACOSX_DEPLOYMENT_TARGET`; the MSVC runtime version) that must be pinned the same way.

## Build container

**Baseline requirement:** a manylinux build environment (glibc floor as above). The canonical
choice is the **PyPA** base images — `quay.io/pypa/manylinux2014_x86_64` (glibc 2.17) and the
`_aarch64` variant — but note these ship **no JDK**, so we'd `yum install java-devel` to get the
`jni.h` headers our shim needs.

**Convenient prebuilt alternative:** the **`rayproject`** manylinux2014 image (Ray builds its
production wheels on it). Compared to stock PyPA it adds two things we want for free:
- a **bundled JDK**, which provides `jni.h` directly (slots into our headers-only `JAVA_HOME`
  CMake path), and
- **amd64 + arm64** coverage from one image lineage, knocking out two matrix rows and helping the
  aarch64 question.

It's a convenience, not a requirement — stock PyPA manylinux + `java-devel` is equivalent.

**Headers-only nuance (why the image's JDK version is irrelevant):** our shim includes
`jni.h`/`jni_md.h` and links **nothing** from the JDK — the JVM supplies those symbols at the
user's runtime. So the build image's JDK affects the build only, never what users run; any
JDK 8+ provides stable-enough headers.

**Both builds run in this container.** The ExecuTorch runtime build and the shim build are
statically combined, so the chosen image must satisfy the runtime build's needs too — not just
the shim's.

**Verify before adopting any image** (these double as in-container smoke checks):
1. **C++17 toolchain active.** manylinux2014's *system* gcc is 4.8; C++17 comes from a devtoolset
   (gcc 9/10) that must be enabled (`scl enable` / `/opt/rh/...`). Confirm `g++ --version` ≥ 7 once
   it's on PATH (ExecuTorch is C++17).
2. **Build deps present/installable:** `cmake`, `ninja`, `git`, and a Python 3.10–3.13 for
   `install_executorch.sh` (manylinux images carry several under `/opt/python`).
3. **JDK headers locatable on both arches:** `find "$JAVA_HOME/include" -name jni.h` and
   `include/linux/jni_md.h`; set `JAVA_HOME` accordingly.
4. **Prove the floor empirically** (not from the image's claims) — after building, run the
   portability gate below and assert `<= GLIBC_2.17` (or the floor we commit to).

`rayproject/manylinux2014:260624.8167734-jdk-x86_64` contains:
* gcc (GCC) 10.2.1 20210130 (Red Hat 10.2.1-11)
* g++ (GCC) 10.2.1 20210130 (Red Hat 10.2.1-11)
* Python 3.10.19 (as `python3`)
* cmake version 4.2.1
* openjdk version "1.8.0_412"
* git version 2.52.0

`ninja-build` is not present, so will have to work out whether it's easier to add ninja or use the `PyPA` image

`quay.io/pypa/manylinux2014_x86_64:latest` contains:
* gcc (GCC) 10.2.1 20210130 (Red Hat 10.2.1-11)
* g++ (GCC) 10.2.1 20210130 (Red Hat 10.2.1-11)
* Python 3.10.20 (main, Jun 19 2026, 23:23:54) [GCC 10.2.1 20210130 (Red Hat 10.2.1-11)] on linux (available via `python3.10`)
* Python 3.11.15 (available via `python3.11`)
* Python 3.12.13 (available via `python3.12`)
* cmake version 4.3.4
* git version 2.54.0

Neither `ninja-build` nor `JDK` are present.  Base OS for the PyPA image is CentOS 7, may have slight inconvenience finding packages for those.
(`ninja` is pip installable, so probably not a huge concern)
Amazon provides a stable Java 8 build via the Corretto project: https://corretto.aws/downloads/latest/amazon-corretto-8-x64-linux-jdk.rpm
(This is amd64, but there are also aarch64, Windows, and macOS binaries)

Note that local builds used GCC 13.x, and GCC 10.2.1, while supporting C++17 may have some quirks.



## Which "non-standard options" actually burden CI

| Category | Examples | CI burden |
|---|---|---|
| **Consumption-side** (live in *our* CMake) | `tokenizers_DIR` + prefix path; bare target names (no `executorch::`); rely on targets' self-`--whole-archive`; JNI headers-only via `JAVA_HOME`; config dir is `lib/cmake/ExecuTorch` | **None** — CI just runs our `CMakeLists.txt` |
| **Runtime build-side** (must be reproduced) | `-DCMAKE_POSITION_INDEPENDENT_CODE=ON`; `EXECUTORCH_BUILD_EXTENSION_{MODULE,TENSOR,DATA_LOADER}=ON`; `EXECUTORCH_BUILD_XNNPACK=ON`; `cmake --install` | **High** — forces building ExecuTorch from source (below) |

The CMake quirks we fought through during the spike are essentially free in CI. The cost is
entirely in **having to build the ExecuTorch runtime ourselves.**

## Why CI must build ExecuTorch from source

No consumable prebuilt desktop runtime exists:
- The Maven `org.pytorch:executorch-android` AAR is **Android-only** (and hard-gated; see the
  feasibility plan).
- The `executorch` **pip wheels are the AOT/Python side**, not the C++ static libs +
  `executorch-config.cmake` we link against — and not built with our PIC flag.

So CI must clone ExecuTorch + submodules at a pinned tag and compile it. XNNPACK is the slow
part (multi-minute, cold).

## Recommended pipeline: two stages, decoupled by cost of change

**Stage A — runtime (slow, changes rarely).**
In a manylinux container, per platform:
1. Clone ExecuTorch at a **pinned commit** (not just a tag) with submodules **locked to exact
   SHAs** for reproducibility.
2. Configure with our flags (PIC + extensions + XNNPACK), build, `cmake --install`.
3. Publish the install tree as a cache/artifact **keyed on `(ET_VERSION, flags-hash, platform,
   toolchain)`**. Heavy `ccache`.

   Re-runs only when the version, flags, or toolchain change.

**Stage B — shim + package (fast, per-commit).**
1. Restore the cached runtime install tree.
2. Build `libexecutorch_djl.so` from `native/jni/` against it (our `native/CMakeLists.txt`).
3. Run the JVM smoke test (`add.pte` → `RESULT=5.0`).
4. Stage the `.so` into `src/main/resources/native/<platform>/` for JAR bundling.

**Platform matrix** multiplies Stage A across `linux-x86_64`, `linux-aarch64`, `osx-x86_64`,
`osx-aarch64`, `win-x86_64` — each on a matching runner with its own runtime build.

**Distribution shape:** mirror DJL's own native layout — a separate `...-native-<platform>`
artifact per platform — so the heavy native build is fully decoupled from the pure-Java engine
build and release.

## CI guardrails to add

- **Portability gate.** Fail the build if the glibc floor regresses above the target:
  ```bash
  max=$(objdump -T libexecutorch_djl.so | grep -oE 'GLIBC_[0-9.]+' | sort -V | tail -1)
  # assert: $max <= GLIBC_2.28   (or whichever floor we commit to)
  ```
  Run the equivalent check for `GLIBCXX_`/`CXXABI_`.
- **Self-containment check.** Assert `ldd` shows no `libexecutorch*`/`libxnnpack*` deps — i.e.
  the static linking didn't silently regress to dynamic.
- **License bundling.** XNNPACK, cpuinfo, pthreadpool, eigen_blas (and tokenizers, if linked)
  are now *inside* the `.so`. Their (BSD-family) licenses and notices must ship in the JAR.
- **Native memory-leak gate.** A nightly/manual sanitizer run over a JNI-free harness — see
  [Native memory-leak gate](#native-memory-leak-gate-the-region-jvm-tools-cannot-see) below. The
  per-commit JVM-side leak stress test (constrained `-XX:MaxDirectMemorySize`) lives in the engine
  test suite and covers only the Java-heap + direct-buffer regions.

## Native memory-leak gate (the region JVM tools cannot see)

The engine has three memory regions; **JVM leak tooling reaches only two of them.** Java-heap
wrapper objects (`EtNDArray`, `EtModel`, …) and off-heap direct input buffers are visible to heap
histograms / JFR `OldObjectSample` / `BufferPoolMXBean`, and are covered by a JVM-side
constrained-memory stress test (run a predict loop under a small `-XX:MaxDirectMemorySize` +
`-Xmx` so a lifecycle leak becomes a deterministic `OutOfMemoryError`; see the engine test suite).

But the **pure-native ExecuTorch `Module`** allocated in our JNI (`new Module` in `loadModule`,
`from_blob` tensors / `EValue`s during `forward`) is **invisible to every JVM tool.** Per Oracle's
JDK 17 leak guide, Native Memory Tracking *"cannot track native memory allocated outside of the
JVM, for example by JNI code"* — and heap dumps / JFR / JMC are equally blind. A leaked `Module`
handle (a missing `destroy`) or a per-`forward` native allocation that isn't freed will not show up
in any Java-side gate.

**The gate: a JNI-free native harness under a leak sanitizer.** Extend `native/spike/cpp_smoke.cpp`
into a small harness that, in a loop, loads a `.pte`, runs `Module::forward`, and lets the `Module`
destruct — then build it with **AddressSanitizer + LeakSanitizer** (`-fsanitize=address`) or run it
under **Valgrind**. LSan reports unfreed allocations at process exit; CI fails on the non-zero exit
code. The loop catches both the load/destroy imbalance and per-`forward` native leaks.

**Why a JNI-free harness instead of sanitizing the JVM:** running ASan/Valgrind against a live JVM
drowns the signal — JIT, GC, and class loading produce enormous volumes of "still-reachable"/interior
allocations that demand large, brittle suppression files (the Oracle guide's valgrind-the-JVM path
exists precisely because of this). Exercising ExecuTorch in a plain C++ process with **no JVM** gives
clean sanitizer output and pinpoints leaks to our code. This is the first real customer for the
deferred Catch2 native suite (assertions optional — the sanitizer's exit code *is* the gate).

**Couple the C++ refactor to this harness — not to Phase 2b.** `executorch_djl_jni.cpp` is mostly
JNI boilerplate with a thin run of pure logic (read input `(void* data, shape, scalarType)` →
`from_blob` → `Module::forward` → output descriptors). Extracting that into a **JNIEnv-free
`EtRuntime`** core (JNI reduced to a translation shell) is worth doing precisely *because this
harness needs it*: you cannot ASan/LSan-test `load → forward → destroy` without a JVM unless that
path exists free of `JNIEnv`. So the extraction and the harness are the **same piece of work**, and
the harness is the core's first consumer. **Phase 2b does not trigger this** — 2b is a pure-Java
layer (`MapTranslator` / `model_spec.json` / `ParamSpec`) on the already-general 2a native surface
and adds essentially no C++. The genuine amplifiers of native logic are this harness and the
deferred native-heavy phases (autoregressive direct-buffer / native-lifecycle outputs; multi-method
or non-tensor `EValue` handling) — fold the `EtRuntime` split into whichever of those lands first.

**Concrete (two equivalent options):**
- **ASan/LSan (faster to run, needs an instrumented build):**
  ```bash
  cmake -B native/asan -S native \
    -DCMAKE_BUILD_TYPE=Debug \
    -DCMAKE_CXX_FLAGS="-fsanitize=address -fno-omit-frame-pointer -g"
  cmake --build native/asan --target et_leak_harness
  ./native/asan/et_leak_harness native/spike/add.pte 1000   # leak -> non-zero exit (LSan on by default on Linux)
  ```
  Note: for the cleanest report the ExecuTorch static libs should ideally also be ASan-built; an
  un-instrumented runtime still works but may surface interceptor noise.
- **Valgrind (no special build, slower at runtime):**
  ```bash
  valgrind --leak-check=full --error-exitcode=1 ./native/build/et_leak_harness native/spike/add.pte 1000
  ```

**Cadence:** a **nightly or manual** CI job, **not per-commit** — the instrumented build + sanitized
run is slow and (for ASan) requires a build distinct from the shipping artifact. It belongs with the
Stage-A native pipeline, not the fast per-commit Stage-B shim build.

### Fuzzing the load path (robustness against hostile `.pte` files)

The leak harness proves we don't *leak* on **valid** models; a fuzz harness proves we don't *crash*
on **invalid** ones. These are the same JNI-free core (`EtRuntime`), the same ASan-instrumented
build, and the same nightly cadence — one extra entry point, not a second gate.

**Where the fuzzable surface actually is.** Of the engine's three untrusted-input boundaries, only
one is a good coverage-guided-fuzzer target:

- **`.pte` → `Module` load → `method_meta` → `forward`** — **yes.** Model files arrive from a hub or
  the network, so a malformed/adversarial `.pte` is a real threat model. It is a byte stream into a
  (flatbuffer) parser — exactly what AFL++/libFuzzer eat. Two honest caveats: (1) most of that parser
  is **upstream** ExecuTorch, not our shim, so crashes are reported upstream even though we expose
  them — *"the engine segfaults on a corrupt model file"* is still ours to know about; (2) our own
  JNI code is thin and Java pre-validates the structured args, so the yield is in the wrapped runtime.
- **`model_spec.json`** — parsed in **Java/Gson**, not native. Out of scope for AFL++/libFuzzer; if we
  ever fuzz it, that is Jazzer/JQF territory, a different tool and gate.
- **JNI shim args** (`shape[]`, `scalarType`, buffer address) — validated **Java-side** before
  crossing JNI. Structured, not a byte stream; weak target.

**It rides on the `EtRuntime` harness.** You cannot fuzz `load → forward → destroy` through a live
JVM for the same reason you cannot cleanly ASan it (JIT/GC/classloader noise). Once the JNIEnv-free
core exists for the leak gate, the fuzz target is a thin entry point over it:

- **libFuzzer is the cheaper wire-up.** We already build with clang + sanitizers, and
  `-fsanitize=fuzzer,address` shares the exact ASan infrastructure. `LLVMFuzzerTestOneInput(buf, len)`
  writes the bytes as a temp `.pte`, loads it via `EtRuntime`, queries `method_meta`, and runs
  `forward` with derived inputs — ASan catches the memory errors the fuzzer drives out.
- **AFL++ is the fallback** for the file-based / persistent-mode case where the runtime can't be
  instrumented. Given we control the build, libFuzzer integrates with less friction; reach for AFL++
  only if an uninstrumentable runtime forces it.
- **Seed corpus is free:** `add.pte` and `priced.pte` are valid seeds; the flatbuffer magic makes a
  serviceable starting dictionary.

```bash
# libFuzzer + ASan over the EtRuntime core (instrumented build, shares the leak-gate toolchain)
cmake -B native/fuzz -S native \
  -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS="-fsanitize=fuzzer,address -fno-omit-frame-pointer -g"
cmake --build native/fuzz --target et_load_fuzzer
./native/fuzz/et_load_fuzzer -max_total_time=600 \
  native/fuzz/corpus  # seed corpus dir (add.pte, priced.pte) — crash -> non-zero exit + repro file
```

**Cadence:** a **long-running nightly/weekly** job, **never a blocking per-PR gate** —
corpus-building is open-ended and a fresh run finds little. Park it in the Stage-A native pipeline
beside the leak gate. Found crashes get a minimized repro committed to the corpus as a regression
seed (and, where the bug is upstream, an ExecuTorch issue).

## Open questions for the packaging task

- **Build the runtime in CI every release, or pre-build per `ET_VERSION` and store the install
  tree as a release asset / internal artifact?** The latter turns Stage A into a manual/scheduled
  job and makes per-commit CI cheap. Likely preferable given the build cost.
- ~~**Which glibc floor do we commit to?**~~ **RESOLVED: glibc 2.28 (`manylinux_2_28` + cp312).**
  Forced by torch (2.13.0 measured, 2.14.0 and 2.15.0 tagged) needing `GLIBC_2.28` at ET-build configure time — see
  "The floor is decided *for* us" above. 2.17/`manylinux2014` is off the table for ET 1.4.1 through 1.6.0.
- **aarch64 strategy** — native ARM runners vs. cross-compile vs. emulation (slow).
- **Reproducibility** — pin ExecuTorch submodule SHAs (the spike used `--depth 1
  --shallow-submodules`, which is *not* reproducible and must be replaced for CI).
- **Leak-gate depth** — run the native harness under **ASan/LSan** (requires an ASan-instrumented
  ExecuTorch runtime build for a clean report — extra build cost) or under **Valgrind** (no special
  build, but slow at runtime and needs a small ExecuTorch/XNNPACK suppression file)? Valgrind is the
  cheaper starting point; ASan is faster per-run once the instrumented runtime is cached.
