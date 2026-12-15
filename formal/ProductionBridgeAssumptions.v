(** I print the dependencies of my #1287 bridge theorems.  They concern my F1
    model, its reference NanoISA lowering and my certificate checker; they do
    not establish production compiler refinement. *)
From NanoCore Require Import ProductionBridge.

Print Assumptions lower_fun_typed.
Print Assumptions zden_body_eval.
Print Assumptions ranged_words_agree.
Print Assumptions compile_fun_correct.
Print Assumptions fragment_refines.
Print Assumptions check_certificate_sound.
Print Assumptions refuses_unscoped_let_export.
Print Assumptions accepts_let_chain.
