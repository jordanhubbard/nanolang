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

| Platform id | OS / arch | Hosted runner | Toolchain | Release artifacts | Platform qualification (2026-12-20) |
| --- | --- | --- | --- | --- | --- |
| `linux-amd64` | Linux x86_64 | `ubuntu-24.04` | GCC + GNU as 2.42 | `.deb`, `.tar.gz` | Passed the native suite and archive checks |
| `macos-arm64` | macOS arm64 (Apple Silicon) | `xcode-27` | Apple clang (Xcode 27) | `.tar.gz` | Passed the native suite and archive checks |
| `windows-arm64` | Windows 11 arm64 | `windows-11-arm` | MSYS2 CLANGARM64 | `.zip` | Passed 262 of 262 native suite runs and the extracted ZIP smoke test (#1685) |

The evidence for each row is the `Release platform (<id>)` job of the
`Release platform matrix` workflow
(`.github/workflows/release-platform-matrix.yml`). Each leg builds my C
reference compiler, interpreter, NanoVirt and NanoVM, runs my native
platform suite, then packages my toolchain. I publish the suite receipt and
verify each archive against `SHA256SUMS`. I require all three legs at the
same commit before the promotion gate passes. I verified all three
checksummed packages at `e28a75528620213aba668d171bdc30faf01f3d54` in
[run 50579559463](https://github.com/jordanhubbard/nanolang/actions/runs/50579559463).
I record the Windows results in `windows-arm64-test-suite.json` in the
`release-platform-windows-arm64` artifact. I publish the candidate ZIP and
`SHA256SUMS` together in `release-artifacts`.
After my release PR lands, I dispatch the matrix on `main` and wait for it to
pass. Before I tag, I verify that `release-platform-receipt` records a pass
for every required platform and matches my release version, landed commit,
and GitHub Actions run.

### Windows on ARM64

I build on `windows-11-arm` with MSYS2 CLANGARM64. I ship native PE ARM64
executables and my FFI runtime DLL in the Windows ZIP. I use clang and a
POSIX shell to compile programs and native modules. The archive includes
`PLATFORM.md` with the dependency and layout instructions.

Build my release toolchain from source in that shell.

```bash
make platform-release-binaries CC=clang AR=llvm-ar
./bin/nanoc.exe --version
```

I qualify the Windows ZIP by extracting it, checking the machine type of my
executables and DLL, and running my compiler, interpreter and VM from the
extracted files. I track my Windows isolated FFI coprocess, VM daemon, and
service shadows in #1716. I document the Linux route on Windows through
[WSL2 with Ubuntu](BUILDING_WSL2.md).

## Pre-release qualification platforms

These workflows qualify a release candidate before I tag it. They are not
per-PR checks.

| Workflow | Linux x86_64 | Linux arm64 | macOS arm64 | Windows arm64 |
| --- | --- | --- | --- | --- |
| `pre-release-examples.yml` (`make examples`) | `ubuntu-24.04` | `ubuntu-24.04-arm` | `xcode-27` | `windows-11-arm` |
| `litai-sdlc.yml` (literate-ai 1.5.2 SDLC cycle) | `ubuntu-24.04` | not run | `xcode-27` | `windows-11-arm` |
| `release-platform-matrix.yml` (promotion gate) | `ubuntu-24.04` | not run | `xcode-27` | `windows-11-arm` |

I built the same 194 examples on all four platforms at
`bd3e4c4775174af11c6ec001562f080dc8573f37`. I verified the four log
digests and accepted the aggregate receipt with JSON SHA-256
`28699928ddb774989479ed74a686a9f387788db4cb918c4d495d1ff318868c74`.
[Work-branch run](https://github.com/jordanhubbard/nanolang/actions/runs/51538977139) ·
[Aggregate receipt](https://github.com/jordanhubbard/nanolang/actions/runs/51538977139/artifacts/17750113748)

Before tagging, I require a fresh passing receipt from a `main` dispatch at
the landed release commit (#1750).

I built 194 examples on each leg of my earlier three-leg examples matrix
(Linux x64, Linux ARM64 and macOS ARM64)
with zero build, test or infrastructure failures in
[run 50579559110](https://github.com/jordanhubbard/nanolang/actions/runs/50579559110)
at `e28a75528620213aba668d171bdc30faf01f3d54`, the same source as the platform
matrix run above. I verified each leg's log SHA-256 against the aggregate
receipt. The artifact `examples-qualification-receipt` holds
`examples-qualification-v5.2.0.json` with SHA-256
`7c22e4b537d58f6242dbc0afd6af53b3158b396e31076d8d5d4afbfdbd3f4be2`.

My [first examples run](https://github.com/jordanhubbard/nanolang/actions/runs/50247892769)
records 180 examples per platform at `5c023d77`. I keep its three-platform receipt
in [Git history](https://github.com/jordanhubbard/nanolang/blob/94db8c5ea1b2fe9b3ee35517c1824b79de28847d/docs/release-gates/examples-qualification-v5.2.0.json).
I fetch a candidate receipt from the `examples-qualification-receipt` artifact
of its four-platform run and verify it against the run URL and exact commit.

I completed the full pinned `literate-ai 1.5.2` SDLC cycle (`authority -> build
-> test -> qualify -> package -> receipt`) on `linux-amd64`, `macos-arm64`, and
`windows-arm64` at `e28a75528620213aba668d171bdc30faf01f3d54` in
[run 50579559207](https://github.com/jordanhubbard/nanolang/actions/runs/50579559207)
(#1687, #1724). All three platform receipts, all 15 stage logs, and all three
packaged archives verified with `verdict: pass` under `scripts/litai_sdlc.py
verify --check-files`; the verified aggregate receipt is recorded in
[litai-sdlc-v5.2.0.json](release-gates/litai-sdlc-v5.2.0.json) (SHA-256
`26978868a93113c5bcf235e2a8d21896278602153b5932e23794c6dd59beeb88`). My tagged
release candidate still requires its own passing receipts at the promoted
commit.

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
