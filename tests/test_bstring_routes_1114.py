#!/usr/bin/env python3
"""Issue #1114: End-to-end verification of length-aware bstring identity and execution
across C, NanoVM, sanitized native (nvm2c), and source checker routes."""

import hashlib
import os
import subprocess
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NANOC_C = os.path.join(ROOT, "bin", "nanoc_c")
NANO_VIRT = os.path.join(ROOT, "bin", "nano_virt")
NANO_VM = os.path.join(ROOT, "bin", "nano_vm")
NVM2C = os.path.join(ROOT, "bin", "nvm2c")
TYPECHECK = os.path.join(ROOT, "bin", "typecheck")
FIXTURE = os.path.join(ROOT, "tests", "test_bstring.nano")
EXPECTED_FIXTURE_SHA256 = "f431bc38cdca1ec29b85754dacdb820612dd91d0953b05c4ad87d41ff598dc6c"

PROBE_SOURCE = """\
fn echo_bstr(v: bstring) -> bstring {
    return v
}

fn main() -> int {
    let a: u8 = 65
    let z: u8 = 0
    let b: u8 = 66
    let bytes: array<u8> = [a, z, b]
    let bin: bstring = (echo_bstr (bstr_new_binary bytes))
    (println (bstr_length bin))
    (println (bstr_byte_at bin 0))
    (println (bstr_byte_at bin 1))
    (println (bstr_byte_at bin 2))
    (println (bstr_byte_at bin -1))
    (println (bstr_byte_at bin 99))
    (println (str_length (bstr_to_cstr bin)))
    (println (bstr_utf8_length bin))
    (println (bstr_validate_utf8 bin))
    (println (bstr_utf8_length bin))
    (println (bstr_utf8_char_at bin 0))
    (println (bstr_utf8_char_at bin 1))
    (println (bstr_utf8_char_at bin 2))
    (println (bstr_utf8_char_at bin 3))
    let bad0: u8 = 255
    let bad1: u8 = 254
    let bad: bstring = (bstr_new_binary [bad0, bad1])
    (println (bstr_validate_utf8 bad))
    (println (bstr_utf8_length bad))
    let joined: bstring = (bstr_concat bin bin)
    (println (bstr_length joined))
    (println (bstr_byte_at joined 4))
    (println (bstr_byte_at joined 5))
    let sliced: bstring = (bstr_substring joined 1 4)
    (println (bstr_length sliced))
    (println (bstr_byte_at sliced 0))
    (println (bstr_byte_at sliced 1))
    (println (bstr_byte_at sliced 2))
    (println (bstr_byte_at sliced 3))
    let neg_sub: bstring = (bstr_substring bin -1 2)
    (println (bstr_length neg_sub))
    let huge_sub: bstring = (bstr_substring bin 1 9223372036854775806)
    (println (bstr_length huge_sub))
    let oob_sub: bstring = (bstr_substring bin 99 5)
    (println (bstr_length oob_sub))
    let bin_copy: bstring = (bstr_new_binary [a, z, b])
    let c_u8: u8 = 67
    let bin_diff: bstring = (bstr_new_binary [a, z, c_u8])
    (println (bstr_equals bin bin_copy))
    (println (bstr_equals bin bin_diff))
    (bstr_free bin)
    (bstr_free bad)
    (bstr_free joined)
    (bstr_free sliced)
    (bstr_free neg_sub)
    (bstr_free huge_sub)
    (bstr_free oob_sub)
    (bstr_free bin_copy)
    (bstr_free bin_diff)
    return 0
}
shadow main { assert true }
"""


def run(cmd):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)


class BStringRoutes1114Test(unittest.TestCase):
    def test_unchanged_fixture_matches_across_c_vm_and_sanitized_native(self):
        with tempfile.TemporaryDirectory() as tmp:
            c_bin = os.path.join(tmp, "fixture_c")
            nvm = os.path.join(tmp, "fixture.nvm")
            nvm_c = os.path.join(tmp, "fixture_nvm2c.c")

            r = run([NANOC_C, FIXTURE, "-o", c_bin])
            self.assertEqual(r.returncode, 0, r.stderr)
            c_out = run([c_bin])
            self.assertEqual(c_out.returncode, 0, c_out.stderr)
            self.assertEqual(hashlib.sha256(c_out.stdout.encode()).hexdigest(), EXPECTED_FIXTURE_SHA256)

            r = run([NANO_VIRT, FIXTURE, "--emit-nvm", "-o", nvm])
            self.assertEqual(r.returncode, 0, r.stderr)
            vm_out = run([NANO_VM, nvm])
            self.assertEqual(vm_out.returncode, 0, vm_out.stderr)
            self.assertEqual(vm_out.stdout, c_out.stdout)

            r = run([NVM2C, nvm, "-o", nvm_c])
            self.assertEqual(r.returncode, 0, r.stderr)
            for opt in ("-O0", "-O2"):
                native_bin = os.path.join(tmp, f"fixture_native_{opt.lstrip('-')}")
                cc = run(["cc", opt, "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                          nvm_c, "-lm", "-o", native_bin])
                self.assertEqual(cc.returncode, 0, cc.stderr)
                nat_out = run([native_bin])
                self.assertEqual(nat_out.returncode, 0, nat_out.stderr)
                self.assertEqual(nat_out.stdout, c_out.stdout)

    def test_embedded_nul_utf8_bounds_and_equality_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "probe.nano")
            with open(src, "w", encoding="utf-8") as f:
                f.write(PROBE_SOURCE)

            c_bin = os.path.join(tmp, "probe_c")
            nvm = os.path.join(tmp, "probe.nvm")
            nvm_c = os.path.join(tmp, "probe_nvm2c.c")

            r = run([NANOC_C, src, "-o", c_bin])
            self.assertEqual(r.returncode, 0, r.stderr)
            c_out = run([c_bin])
            self.assertEqual(c_out.returncode, 0, c_out.stderr)

            r = run([NANO_VIRT, src, "--emit-nvm", "-o", nvm])
            self.assertEqual(r.returncode, 0, r.stderr)
            vm_out = run([NANO_VM, nvm])
            self.assertEqual(vm_out.returncode, 0, vm_out.stderr)
            self.assertEqual(vm_out.stdout, c_out.stdout)

            r = run([NVM2C, nvm, "-o", nvm_c])
            self.assertEqual(r.returncode, 0, r.stderr)
            for opt in ("-O0", "-O2"):
                native_bin = os.path.join(tmp, f"probe_native_{opt.lstrip('-')}")
                cc = run(["cc", opt, "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                          nvm_c, "-lm", "-o", native_bin])
                self.assertEqual(cc.returncode, 0, cc.stderr)
                nat_out = run([native_bin])
                self.assertEqual(nat_out.returncode, 0, nat_out.stderr)
                self.assertEqual(nat_out.stdout, c_out.stdout)

    def test_refusals_preserve_prior_outputs(self):
        bad_cases = [
            "fn main() -> int { let s: string = (bstr_new \"Hi\") return (str_length s) }\n",
            "fn main() -> int { let n: int = (bstr_length \"Hi\") return n }\n",
            "fn main() -> int { let xs: array<int> = [65] let b: bstring = (bstr_new_binary xs) return (bstr_length b) }\n",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            sentinel = b"PRIOR_OUTPUT_SENTINEL"
            for idx, body in enumerate(bad_cases):
                src = os.path.join(tmp, f"bad_{idx}.nano")
                out_c = os.path.join(tmp, f"bad_{idx}_c")
                out_nvm = os.path.join(tmp, f"bad_{idx}.nvm")
                with open(src, "w", encoding="utf-8") as f:
                    f.write(body)
                with open(out_c, "wb") as f:
                    f.write(sentinel)
                with open(out_nvm, "wb") as f:
                    f.write(sentinel)

                r_c = run([NANOC_C, src, "-o", out_c])
                self.assertNotEqual(r_c.returncode, 0, f"C compiler should refuse case {idx}")
                with open(out_c, "rb") as f:
                    self.assertEqual(f.read(), sentinel)

                r_vm = run([NANO_VIRT, src, "--emit-nvm", "-o", out_nvm])
                self.assertNotEqual(r_vm.returncode, 0, f"NanoVirt should refuse case {idx}")
                with open(out_nvm, "rb") as f:
                    self.assertEqual(f.read(), sentinel)

    def test_native_source_typechecker_entry(self):
        if os.path.exists(TYPECHECK):
            r = run([TYPECHECK])
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("I passed my checker entry assertions.", r.stdout)


if __name__ == "__main__":
    unittest.main()
