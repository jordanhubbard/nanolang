(** I validate one observed closed-scalar transformation, not a C compiler.
    My executable checker fails closed on stuck/fuel-exhausted evaluations,
    nonempty output environments, nonscalar values and differing scalar types.
    Parsing, AST export, extraction and host execution are separate boundaries. *)
From Stdlib Require Import ZArith String Bool.
From NanoCore Require Import Syntax Semantics EvalFn Determinism.

Definition scalar_equal (left right : val) : bool :=
  match left, right with
  | VInt x, VInt y => Z.eqb x y
  | VBool x, VBool y => Bool.eqb x y
  | VString x, VString y => String.eqb x y
  | VUnit, VUnit => true
  | _, _ => false
  end.

Lemma scalar_equal_sound : forall left right,
  scalar_equal left right = true -> left = right.
Proof.
  intros left right. destruct left; destruct right; simpl; intro H;
    try discriminate; try reflexivity.
  - apply Z.eqb_eq in H. now subst.
  - apply Bool.eqb_prop in H. now subst.
  - apply String.eqb_eq in H. now subst.
Qed.

Definition same_closed_scalar_result
  (before after : option (env * val)) : bool :=
  match before, after with
  | Some (ENil, left_value), Some (ENil, right_value) => scalar_equal left_value right_value
  | _, _ => false
  end.

Definition check_scalar_equiv (fuel : nat) (before after : expr) : bool :=
  same_closed_scalar_result
    (eval_fn fuel ENil before) (eval_fn fuel ENil after).

Theorem check_scalar_equiv_sound : forall fuel before after,
  check_scalar_equiv fuel before after = true ->
  exists result,
    eval ENil before ENil result /\ eval ENil after ENil result.
Proof.
  intros fuel before after H.
  unfold check_scalar_equiv, same_closed_scalar_result in H.
  destruct (eval_fn fuel ENil before) as [[before_env left]|] eqn:B;
    try discriminate.
  destruct before_env; try discriminate.
  destruct (eval_fn fuel ENil after) as [[after_env right]|] eqn:A;
    try discriminate.
  destruct after_env; try discriminate.
  apply scalar_equal_sound in H. subst right.
  exists left. split; eapply eval_fn_sound; eassumption.
Qed.

(** Acceptance preserves every relational result and its output environment,
    not merely an unchecked string comparison made by the command-line tool. *)
Theorem check_scalar_equiv_preserves : forall fuel before after renv result,
  check_scalar_equiv fuel before after = true ->
  eval ENil before renv result -> eval ENil after renv result.
Proof.
  intros fuel before after renv result H B.
  destruct (check_scalar_equiv_sound fuel before after H) as [v [Bv Av]].
  destruct (@eval_deterministic ENil before renv result B ENil v Bv) as [V E].
  subst. exact Av.
Qed.

Example refuses_nonempty_environment :
  same_closed_scalar_result
    (Some (ECons EmptyString (VInt 0%Z) ENil, VUnit))
    (Some (ENil, VUnit)) = false.
Proof. reflexivity. Qed.

Example refuses_stuck_pair :
  check_scalar_equiv 10 (EVar EmptyString) (EVar EmptyString) = false.
Proof. reflexivity. Qed.

Example refuses_exhausted_fuel :
  check_scalar_equiv 0 (EInt 1%Z) (EInt 1%Z) = false.
Proof. reflexivity. Qed.

Example refuses_different_scalar_types : scalar_equal (VInt 1%Z) (VBool true) = false.
Proof. reflexivity. Qed.
