# Chapter 25: Contributing

**How to contribute to NanoLang.**

Contributions are welcome! Follow these guidelines.

## 25.1 Development Setup

```bash
# Clone repository
git clone https://github.com/jordanhubbard/nanolang.git
cd nanolang

# Build
make clean
make

# Run the per-PR test tier (what CI and scripts/release.sh run)
make test-quick

# Run the full suite when your change needs it (4+ hours; CI runs it daily)
make test
```

My build and SDLC driver is the pinned literate-ai 1.5.2. `make litai-sdlc`
runs authority, build (`make build`), test (`make test-quick`), qualify and
package, then writes a receipt. `make litai-sdlc-verify` re-checks it. The
contributor guide (`CONTRIBUTING.md`) describes the cycle and the pre-release
gates a release candidate must pass: strict examples on three platforms, the
release platform matrix and the literate-ai SDLC receipts.

## 25.2 Code Standards

**All changes must:**
- ✅ Compile with `-Wall -Wextra -Werror`
- ✅ Pass `make test-quick` and the per-PR CI checks
- ✅ Include shadow tests for new functions
- ✅ Follow canonical style
- ✅ Update documentation

## 25.3 Adding Features

**Before proposing language features, consider:**
- Is it worth 2× implementation cost? (C + NanoLang)
- Can it be a library function instead?
- Does it maintain LLM-first design?

**Prefer:**
- ✅ Library functions
- ✅ Simple, regular grammar
- ✅ Explicit constructs

**Avoid:**
- ❌ Syntax sugar
- ❌ Complex type inference
- ❌ Multiple ways to do same thing

## 25.4 Pull Request Process

1. Create feature branch
2. Make changes
3. Add tests
4. Update docs
5. Commit with descriptive message
6. Open PR with summary

## 25.5 Testing Requirements

```nano
# ✅ Every function needs shadow tests
fn new_feature(x: int) -> int {
    return (* x 2)
}

shadow new_feature {
    assert (== (new_feature 5) 10)
    assert (== (new_feature 0) 0)
    assert (== (new_feature -3) -6)
}
```

## Summary

**Contributing checklist:**
- ✅ Follow code standards
- ✅ Include shadow tests
- ✅ Update documentation
- ✅ Consider 2× implementation cost
- ✅ Maintain LLM-first design

**See also:** `CONTRIBUTING.md`, `.factory/PROJECT_RULES.md`

---

**Previous:** [Chapter 27: Self-Hosting](27_self_hosting.md)  
**Next:** [Appendix A: Examples Gallery](../appendices/a_examples_gallery.html)
