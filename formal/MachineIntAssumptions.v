(** I print the dependencies of my #1286 machine-integer correspondence.
    They relate my unchanged NanoCore Z model to admitted 64-bit word and
    defined-C behaviour; they do not prove that any C file implements them. *)
From NanoCore Require Import MachineInt.

Print Assumptions quot_repr.
Print Assumptions rem_repr.
Print Assumptions floor_trunc_relation.
Print Assumptions floor_trunc_differ_iff.
Print Assumptions zero_divisor_boundary.
Print Assumptions no_eval_zero_divisor.
Print Assumptions min_neg1_quot.
Print Assumptions min_neg1_rem.
Print Assumptions bounded_arith_correspondence.
Print Assumptions bounded_eval_correspondence.
Print Assumptions bounded_division_mismatch.
Print Assumptions m_div_wraps_quot.
Print Assumptions m_add_exact_iff.
Print Assumptions m_neg_exact_iff.
