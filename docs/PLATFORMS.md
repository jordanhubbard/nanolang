# My platform compatibility matrix

I record here where I build, test and ship for **NanoLang 5.2.0**. The
declaration that the release gate enforces is the `required_platforms`,
`release_targets` and `release_policy` block in `vteam.project.json`. If this
page and that declaration disagree, the declaration governs.
`make test-release-platform-gate` checks the declaration, the workflow and the
gate script.

## Required release platforms (v5.2.0)

I promote a 5.2.0 release only when **every** required platform passes at the
same commit. `release_policy.allow_partial_platform_promotion` is `false`.

| Platform id | OS / arch | Hosted runner | Toolchain | Release artifacts | Latest evidence (2026-12-18) |
| --- | --- | --- | --- | --- | --- |
| `linux-amd64` | Linux x86_64 | `ubuntu-24.04` | GCC + GNU as 2.42 | `.deb`, `.tar.gz` | Passing: release leg (run 50269726063, on the #1685 qualification branch) and `make examples` (180 examples, run 50247892769) |
| `macos-arm64` | macOS arm64 (Apple Silicon) | `xcode-27` | Apple clang (Xcode 27) | `.tar.gz` | Passing: release leg on macOS 27 (run 50269726063) and `make examples` (180 examples, run 50247892769) |
| `windows-arm64` | Windows 11 arm64 | `windows-11-arm` | MSYS2 CLANGARM64 (in progress) | `.zip` | **Not yet passing.** I have no native Windows build on this branch (#1685) |

The evidence for each row is the `Release platform (<id>)` job of the
`Release platform matrix` workflow
(`.github/workflows/release-platform-matrix.yml`). Each leg builds stage 1,
compiles and runs `examples/language/nl_hello.nano`, and bundles `bin/`. Its
gate job, `Release promotion gate (all required platforms)`, and
`scripts/release_platform_gate.py ci-status` refuse promotion unless all three
legs passed at one commit.

### Windows on arm64

Windows/arm64 is a required 5.2.0 platform, and I cannot ship 5.2.0 until its
leg passes or the owner changes the required set. As of 2026-12-18 the leg still
fails. The first live run (50252216834) failed in `make stage1` because
`sys/wait.h` is missing and `strndup` is undeclared. The native port is being
qualified on `qualify/windows-arm64-1685`; its latest run (50269726063) passed
linux-amd64 and macos-arm64, failed windows-arm64, and the gate refused
promotion. The port's approach (a POSIX compatibility layer under
`src/platform/windows/`, built with MSYS2 CLANGARM64) is tracked in #1685.

Until that lands, I run on Windows through **WSL2 with Ubuntu**, which is the
`linux-amd64` (or Linux arm64) build. See [BUILDING_WSL2.md](BUILDING_WSL2.md).

## Pre-release qualification platforms

These workflows qualify a release candidate before I tag it. They are not
per-PR checks.

| Workflow | Linux x86_64 | Linux arm64 | macOS arm64 | Windows arm64 |
| --- | --- | --- | --- | --- |
| `pre-release-examples.yml` (`make examples`) | `ubuntu-24.04` | `ubuntu-24.04-arm` | `xcode-27` | not run |
| `litai-sdlc.yml` (literate-ai 1.5.2 SDLC cycle) | `ubuntu-24.04` | not run | `xcode-27` | `windows-11-arm` |
| `release-platform-matrix.yml` (promotion gate) | `ubuntu-24.04` | not run | `xcode-27` | `windows-11-arm` |

I built 194 examples on each of Linux x64, Linux ARM64 and macOS ARM64
with zero build, test or infrastructure failures in
[run 50439751551](https://github.com/jordanhubbard/nanolang/actions/runs/50439751551)
at `309e65ad30f87c4cb21f02eaba6a64066eb9c000`. I verified each leg's log
checksum against the aggregate receipt. The artifact
`examples-qualification-receipt` holds `examples-qualification-v5.2.0.json`
with SHA-256 `2159c6f30a132d665d5f8f11f024c4e18970e261c81deaa6db64f2c1fafc13ab`.
I require my tagged candidate to qualify at its own source commit.

My [earlier receipt](release-gates/examples-qualification-v5.2.0.json) records
180 examples per platform in run 50247892769 at `5c023d77`.

## Other platforms

| Platform | State |
| --- | --- |
| Linux arm64 (Ubuntu 24.04) | Qualified by `make examples` before each release. No release artifact. |
| macOS x86_64 | Not qualified. Hosted `macos-14` legs are retired. |
| FreeBSD | Builds with `gmake` and is not qualified by any workflow. |
| Windows x86_64 | Use WSL2. |

## Host requirements

- A C99 compiler (GCC or clang) and GNU make (`gmake` on the BSDs).
- On Linux the compiler-input capture admits GNU as 2.40 and 2.42. Stock
  GNU as 2.46 (`ubuntu-latest` today) is refused until #1157 closes, so I pin
  my hosted Linux legs to `ubuntu-24.04`.
- Python 3.11 or newer for the build helpers and the literate-ai driver.
- `libffi`, OpenSSL (`libcrypto`) and `pkg-config`. Optional modules (SDL,
  OpenGL, ncurses, SQLite, curl, libuv) need their own development packages.
- On macOS, Homebrew's keg-only `readline` must be on `PKG_CONFIG_PATH` for
  `sdl_mixer` (#1683).
