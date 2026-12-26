# My SDLC cycle under literate-ai 1.5.2

I pin literate-ai 1.5.2 as my build and SDLC driver (issue #1687). The pin in
`tools/litai/pin.json` names the exact release wheel, its sha256
(`63f713c5c1dc9681adc101b7cc6303cdff44752d3d1fc0eae45f84d0e1a668e9`) and the
upstream commit (`b0d7fd041e8baed7e85a34f4c22ae300013d2243`). The wheel's dependency
closure is pinned in `tools/litai/constraints.txt`. No workflow or script installs
an unpinned literate-ai.

## Native adoption

I adopted with `litai onboard adopt --profile native`. That profile keeps my
source, Make lifecycle and CI where they are. Original source remains my release
authority, and execution belongs to my repository's own tools. Framework
publication and regenerative conversion are not selected. So literate-ai owns the
pin, the authority and version gate, and the cycle's receipt. My Make targets
execute build, test, qualification and packaging.

## The cycle

`scripts/litai_sdlc.py cycle` runs the stages that `tools/litai/sdlc.json`
declares, in this order:

1. **authority**: I install the pinned wheel into `.litai-venv` after checking
   its sha256. `litai --version` must report 1.5.2 at the pinned commit. Then
   `litai project validate` must report a current authority review, and
   `litai status` must report an adopted project whose release authority is
   original-source and whose execution is repository-native. `src/version.h` must
   agree with this project definition's version.
2. **build**: on Linux and macOS, `make build` followed by `make bootstrap3`
   (full three-stage NanoISA bootstrap). On Windows ARM64,
   `make modules-index platform-release-binaries` followed by
   `make stage2 stage3` (C reference toolchain, NanoVirt/NanoVM, and the three
   self-hosted compiler components with their shadow suites).
3. **test**: on Linux and macOS, `make test-quick`. On Windows ARM64,
   `make test-litai-sdlc` plus `scripts/native_platform_suite.py` (all 92
   programs across C, interpreter, and NanoVM plus `make test-posix-compat`).
4. **qualify**: the release platform declaration, escaped-example regressions on
   Linux and macOS, and a hello-program compile and run with the built compiler.
5. **package**: `make install` into a fresh prefix on Linux and macOS, or
   `scripts/package_platform_release.py --stage-dir` with PE ARM64 header
   verification on Windows ARM64, the same smoke with the installed compiler,
   then an archive of the prefix with its sha256.
6. **receipt**: one `nanolang/litai-sdlc-receipt@1` per platform. It binds the
   litai identity, the authority identities, each step's argv, exit code and log
   digest, and each package digest under a self-identity.

The first failing stage stops the cycle, and I mark the remaining stages
`skipped`. `scripts/litai_sdlc.py verify --require-platforms` refuses unless
linux-amd64, macos-arm64 and windows-arm64 all passed at one commit.

## Where it runs

- Locally: `make litai-sdlc`, then `make litai-sdlc-verify`.
- Hosted: the `literate-ai SDLC` workflow (`.github/workflows/litai-sdlc.yml`) runs
  the cycle on ubuntu-24.04, xcode-27 and windows-11-arm, and its verify job joins
  the three receipts.
- `make test-litai-sdlc` (part of `make test-quick`) checks the pin, plan, workflow
  and verifier without network access.

On Windows ARM64 I use native CLANGARM64 for my Make commands and the hosted
ARM64 CPython for my pinned litai environment. I record the first failing
stage if the SDLC cycle stops. I require a passing SDLC receipt separately
from the native release ZIP in #1685.
