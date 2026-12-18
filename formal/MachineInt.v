(** * MachineInt: my NanoCore integers versus admitted signed 64-bit words

    Issue #1286.  I keep my NanoCore model exactly as it is: unbounded [Z],
    [Z.div] / [Z.modulo] (floor division), and a zero divisor that makes
    [eval_arith_binop] return [None], so big-step [eval] has no derivation.
    This file states how that model relates to the integer behaviour my
    production routes already accept, and proves the bounded fragment on which
    they coincide.  It revises no NanoCore definition and no earlier theorem.

    The three machine views (see docs/MACHINE_INT_CORRESPONDENCE.md):

    - [m_*]: the total word semantics of bin/nano_vm (src/nanovm/vm.c
      OP_ADD/SUB/MUL/NEG/DIV/MOD and the OP_I64 family) and of nvm2c-generated C
      (src/nanoisa/nvm2c.c emit_binop / emit_integer_division).  Add, sub,
      mul and neg wrap modulo 2^64; division truncates toward zero
      ([Z.quot]); remainder takes the dividend's sign ([Z.rem]); a zero
      divisor yields 0; INT64_MIN / -1 yields INT64_MIN and INT64_MIN % -1
      yields 0.
    - [c_*]: ISO C signed [long long] arithmetic as the host constant folder
      (src/fold_constants.c) may use it.  It is defined only when the
      mathematical result is representable and the divisor is non-zero;
      INT64_MIN / -1 and INT64_MIN % -1 are undefined (C11 6.5.5p6).  [None]
      is "I must not fold", never a value.
    - NanoCore: [eval_arith_binop] from Semantics.v, unchanged.

    What I prove: representability of truncating quotient and remainder,
    the exact floor/truncation relation for both signs, the zero-divisor and
    INT64_MIN/-1 boundaries, and [bounded_arith_correspondence]: on the
    admitted fragment all three views produce the same representable value.

    What I do not prove: that the C files above implement [m_*] or [c_*];
    that the production parser produces these operands; OCaml extraction.
    Those are observed per run by tests/test_machine_int_correspondence.py,
    and a passing finite corpus is not universal refinement. *)

From Stdlib Require Import ZArith Bool Lia.
From NanoCore Require Import Syntax Semantics ProductionBridge.
Open Scope Z_scope.

(** ** 1. Representability *)

Definition repr (z : Z) : Prop := i64_min <= z <= i64_max.

Lemma in_i64_repr : forall z, in_i64 z = true <-> repr z.
Proof.
  intro z. unfold in_i64, repr. rewrite Bool.andb_true_iff, !Z.leb_le. tauto.
Qed.

Lemma i64_bounds : i64_min = - 9223372036854775808 /\ i64_max = 9223372036854775807.
Proof. split; reflexivity. Qed.

Lemma wrap_repr : forall z, repr (wrap z).
Proof.
  intro z. unfold repr, wrap, i64_max, i64_min.
  pose proof (Z.mod_pos_bound (z - - 2 ^ 63) (2 ^ 64)) as H.
  assert (P : 0 < 2 ^ 64) by (vm_compute; reflexivity).
  specialize (H P). change (2 ^ 64) with (2 ^ 63 * 2) in *.
  change (2 ^ 63) with 9223372036854775808 in *. lia.
Qed.

(** [wrap z] is congruent to [z] modulo 2^64. *)
Lemma wrap_congruent : forall z, wrap z = z - 2 ^ 64 * ((z - i64_min) / 2 ^ 64).
Proof.
  intro z. unfold wrap.
  pose proof (Z.div_mod (z - i64_min) (2 ^ 64)) as H.
  assert (P : 2 ^ 64 <> 0) by (vm_compute; discriminate).
  specialize (H P). lia.
Qed.

(** Wrapping is the identity exactly on representable integers. *)
Lemma wrap_id_iff : forall z, wrap z = z <-> repr z.
Proof.
  intro z. split.
  - intro H. rewrite <- H. apply wrap_repr.
  - intro H. apply wrap_id. now apply in_i64_repr.
Qed.

(** ** 2. Accepted machine word semantics (VM and nvm2c native) *)

Definition m_add (a b : Z) : Z := wrap (a + b).
Definition m_sub (a b : Z) : Z := wrap (a - b).
Definition m_mul (a b : Z) : Z := wrap (a * b).
Definition m_neg (a : Z) : Z := wrap (- a).

Definition m_div (a b : Z) : Z :=
  if Z.eqb b 0 then 0
  else if Z.eqb a i64_min && Z.eqb b (-1) then i64_min
  else Z.quot a b.

Definition m_rem (a b : Z) : Z :=
  if Z.eqb b 0 then 0
  else if Z.eqb a i64_min && Z.eqb b (-1) then 0
  else Z.rem a b.

(** ** 3. Defined ISO C signed arithmetic (host constant folder) *)

Definition c_checked (z : Z) : option Z := if in_i64 z then Some z else None.

Definition c_div_defined (a b : Z) : bool :=
  negb (Z.eqb b 0) && negb (Z.eqb a i64_min && Z.eqb b (-1)).

Definition c_arith (op : binop) (a b : Z) : option Z :=
  match op with
  | OpAdd => c_checked (a + b)
  | OpSub => c_checked (a - b)
  | OpMul => c_checked (a * b)
  | OpDiv => if c_div_defined a b then Some (Z.quot a b) else None
  | OpMod => if c_div_defined a b then Some (Z.rem a b) else None
  | _ => None
  end.

Definition m_arith (op : binop) (a b : Z) : option Z :=
  match op with
  | OpAdd => Some (m_add a b)
  | OpSub => Some (m_sub a b)
  | OpMul => Some (m_mul a b)
  | OpDiv => Some (m_div a b)
  | OpMod => Some (m_rem a b)
  | _ => None
  end.

(** ** 4. Add, sub, mul and neg: overflow is the only difference *)

Theorem m_add_exact_iff : forall a b, m_add a b = a + b <-> repr (a + b).
Proof. intros. apply wrap_id_iff. Qed.
Theorem m_sub_exact_iff : forall a b, m_sub a b = a - b <-> repr (a - b).
Proof. intros. apply wrap_id_iff. Qed.
Theorem m_mul_exact_iff : forall a b, m_mul a b = a * b <-> repr (a * b).
Proof. intros. apply wrap_id_iff. Qed.

Theorem m_neg_exact_iff : forall a, repr a -> (m_neg a = - a <-> a <> i64_min).
Proof.
  intros a Ha. unfold m_neg. rewrite wrap_id_iff.
  unfold repr, i64_min, i64_max in *. lia.
Qed.

(** VM [OP_NEG] / [OP_I64_NEG] special-case INT64_MIN; that is [wrap]. *)
Lemma m_neg_min : m_neg i64_min = i64_min.
Proof. vm_compute. reflexivity. Qed.

(** ** 5. Truncating division: representability *)

Lemma quot_abs_le : forall a b, b <> 0 -> Z.abs (Z.quot a b) <= Z.abs a.
Proof.
  intros a b Hb. rewrite <- Z.quot_abs by lia.
  assert (0 < Z.abs b) by lia.
  rewrite Z.quot_div_nonneg by lia.
  apply Z.div_le_upper_bound; [lia|]. nia.
Qed.

Lemma quot_abs_half : forall a b, Z.abs b >= 2 -> 2 * Z.abs (Z.quot a b) <= Z.abs a.
Proof.
  intros a b Hb. rewrite <- Z.quot_abs by lia.
  rewrite Z.quot_div_nonneg by lia.
  pose proof (Z.mul_div_le (Z.abs a) (Z.abs b)) as H. specialize (H ltac:(lia)).
  pose proof (Z.div_pos (Z.abs a) (Z.abs b)) as P.
  specialize (P ltac:(lia) ltac:(lia)). nia.
Qed.

Theorem quot_repr : forall a b,
  repr a -> repr b -> b <> 0 -> ~ (a = i64_min /\ b = -1) -> repr (Z.quot a b).
Proof.
  intros a b Ha Hb Hz Hx. unfold repr, i64_min, i64_max in *.
  destruct (Z.eq_dec b 1) as [->|N1]; [rewrite Z.quot_1_r; lia|].
  destruct (Z.eq_dec b (-1)) as [->|N2].
  - pose proof (Z.quot_opp_r a 1 ltac:(lia)) as Q. rewrite Z.quot_1_r in Q. change (- (1)) with (-1) in Q. rewrite Q. lia.
  - pose proof (quot_abs_half a b ltac:(lia)). lia.
Qed.

Theorem rem_repr : forall a b, repr b -> b <> 0 -> repr (Z.rem a b).
Proof.
  intros a b Hb Hz. pose proof (Z.rem_bound_abs a b Hz).
  unfold repr, i64_min, i64_max in *. lia.
Qed.

(** The single non-representable truncating quotient of two words. *)
Theorem min_neg1_quot : Z.quot i64_min (-1) = 2 ^ 63 /\ ~ repr (2 ^ 63)
  /\ m_div i64_min (-1) = wrap (2 ^ 63) /\ m_div i64_min (-1) = i64_min
  /\ c_arith OpDiv i64_min (-1) = None.
Proof. repeat split; try (vm_compute; reflexivity). unfold repr, i64_min, i64_max. lia. Qed.

Theorem min_neg1_rem : Z.rem i64_min (-1) = 0 /\ m_rem i64_min (-1) = 0
  /\ c_arith OpMod i64_min (-1) = None
  /\ eval_arith_binop OpMod i64_min (-1) = Some (VInt 0).
Proof. vm_compute. repeat split; reflexivity. Qed.

(** ** 6. Floor (model) versus truncation (machine) for both signs *)

(** Whenever the truncating remainder is zero or has the divisor's sign,
    floor and truncating division coincide; otherwise floor division is one
    less and the floor modulo is the truncating remainder plus the divisor.
    This is the entire model/implementation division boundary. *)
Theorem floor_trunc_relation : forall a b, b <> 0 ->
  (0 <= Z.rem a b * b -> Z.div a b = Z.quot a b /\ Z.modulo a b = Z.rem a b) /\
  (Z.rem a b * b < 0 -> Z.div a b = Z.quot a b - 1 /\ Z.modulo a b = Z.rem a b + b).
Proof.
  intros a b Hb.
  pose proof (Z.quot_rem' a b) as E.
  pose proof (Z.rem_bound_abs a b Hb) as B.
  split; intro S.
  - assert (R : 0 <= Z.rem a b < b \/ b < Z.rem a b <= 0).
    { destruct (Z.lt_trichotomy b 0) as [N|[Z0|P]]; [|lia|].
      - right. assert (Z.rem a b <= 0) by nia. lia.
      - left. assert (0 <= Z.rem a b) by nia. lia. }
    split.
    + symmetry. apply (Z.div_unique a b (Z.quot a b) (Z.rem a b)); [exact R|lia].
    + symmetry. apply (Z.mod_unique a b (Z.quot a b) (Z.rem a b)); [exact R|lia].
  - assert (R : 0 <= Z.rem a b + b < b \/ b < Z.rem a b + b <= 0).
    { destruct (Z.lt_trichotomy b 0) as [N|[Z0|P]]; [|lia|].
      - right. assert (0 < Z.rem a b) by nia. lia.
      - left. assert (Z.rem a b < 0) by nia. lia. }
    split.
    + symmetry. apply (Z.div_unique a b (Z.quot a b - 1) (Z.rem a b + b)); [exact R|lia].
    + symmetry. apply (Z.mod_unique a b (Z.quot a b - 1) (Z.rem a b + b)); [exact R|lia].
Qed.

(** The same boundary phrased on the operands: a non-zero remainder carries
    the dividend's sign, so floor and truncation differ exactly when the
    division is inexact and the operands have opposite signs. *)
Theorem floor_trunc_differ_iff : forall a b, b <> 0 ->
  (Z.div a b <> Z.quot a b <-> Z.rem a b <> 0 /\ a * b < 0).
Proof.
  intros a b Hb. pose proof (floor_trunc_relation a b Hb) as [Agree Differ].
  pose proof (Z.rem_sign_mul a b Hb) as Sa.
  assert (A0 : a = 0 -> Z.rem a b = 0) by (intros ->; now apply Z.rem_0_l).
  assert (Sign : Z.rem a b * b < 0 <-> Z.rem a b <> 0 /\ a * b < 0).
  { destruct (Z.lt_trichotomy (Z.rem a b) 0) as [r1|[r1|r1]];
    destruct (Z.lt_trichotomy a 0) as [a1|[a1|a1]];
    destruct (Z.lt_trichotomy b 0) as [b1|[b1|b1]];
    split; intros; try split; nia. }
  rewrite <- Sign. split.
  - intro D. destruct (Z_lt_le_dec (Z.rem a b * b) 0) as [L|L]; [exact L|].
    exfalso. apply D. now apply Agree.
  - intro L. destruct (Differ L) as [Q _]. lia.
Qed.

(** ** 7. Zero divisor: the model refuses, the machine is total *)

Theorem zero_divisor_boundary : forall a,
  eval_arith_binop OpDiv a 0 = None /\ eval_arith_binop OpMod a 0 = None /\
  c_arith OpDiv a 0 = None /\ c_arith OpMod a 0 = None /\
  m_div a 0 = 0 /\ m_rem a 0 = 0.
Proof. intro a. unfold c_arith, c_div_defined. simpl. repeat split. Qed.

Theorem no_eval_zero_divisor : forall op renv renv' v a,
  (op = OpDiv \/ op = OpMod) ->
  ~ eval renv (EBinOp op (EInt a) (EInt 0)) renv' v.
Proof.
  intros op renv renv' v a Hop H.
  inversion H; subst;
    repeat match goal with
    | H : eval _ (EInt _) _ _ |- _ => inversion H; subst; clear H
    end;
    destruct Hop; subst; simpl in *; discriminate.
Qed.

(** ** 8. The bounded arithmetic correspondence *)

(** The admitted fragment: representable operands; add/sub/mul with a
    representable mathematical result; div/mod with a non-zero divisor,
    excluding INT64_MIN / -1, whose truncating remainder is zero or has the
    divisor's sign.  Every other case is an explicit boundary above. *)
Definition admitted (op : binop) (a b : Z) : Prop :=
  repr a /\ repr b /\
  match op with
  | OpAdd => repr (a + b)
  | OpSub => repr (a - b)
  | OpMul => repr (a * b)
  | OpDiv | OpMod => b <> 0 /\ ~ (a = i64_min /\ b = -1) /\ 0 <= Z.rem a b * b
  | _ => False
  end.

Lemma c_checked_repr : forall z, repr z -> c_checked z = Some z.
Proof.
  intros z H. unfold c_checked. apply in_i64_repr in H. now rewrite H.
Qed.

Lemma c_div_defined_true : forall a b,
  b <> 0 -> ~ (a = i64_min /\ b = -1) -> c_div_defined a b = true.
Proof.
  intros a b Hz Hx. unfold c_div_defined.
  destruct (Z.eqb_spec b 0); [contradiction|].
  destruct (Z.eqb_spec a i64_min); destruct (Z.eqb_spec b (-1)); simpl; auto;
    exfalso; now apply Hx.
Qed.

Lemma m_div_defined : forall a b,
  b <> 0 -> ~ (a = i64_min /\ b = -1) -> m_div a b = Z.quot a b.
Proof.
  intros a b Hz Hx. unfold m_div.
  destruct (Z.eqb_spec b 0); [contradiction|].
  destruct (Z.eqb_spec a i64_min); destruct (Z.eqb_spec b (-1)); simpl; auto;
    exfalso; now apply Hx.
Qed.

Lemma m_rem_defined : forall a b, b <> 0 -> m_rem a b = Z.rem a b.
Proof.
  intros a b Hz. unfold m_rem.
  destruct (Z.eqb_spec b 0); [contradiction|].
  destruct (Z.eqb_spec a i64_min); destruct (Z.eqb_spec b (-1)); simpl; auto.
  subst. vm_compute. reflexivity.
Qed.

Theorem bounded_arith_correspondence : forall op a b,
  admitted op a b ->
  exists z, eval_arith_binop op a b = Some (VInt z) /\
            m_arith op a b = Some z /\ c_arith op a b = Some z /\ repr z.
Proof.
  intros op a b (Ha & Hb & H).
  destruct op; try contradiction; simpl.
  - exists (a + b). unfold m_add. rewrite (proj2 (wrap_id_iff _) H).
    rewrite c_checked_repr by exact H. auto.
  - exists (a - b). unfold m_sub. rewrite (proj2 (wrap_id_iff _) H).
    rewrite c_checked_repr by exact H. auto.
  - exists (a * b). unfold m_mul. rewrite (proj2 (wrap_id_iff _) H).
    rewrite c_checked_repr by exact H. auto.
  - destruct H as (Hz & Hx & S).
    destruct (proj1 (floor_trunc_relation a b Hz) S) as [D _].
    exists (Z.quot a b). destruct (Z.eqb_spec b 0); [contradiction|].
    rewrite D, m_div_defined, c_div_defined_true by assumption.
    repeat split; auto; now apply quot_repr.
  - destruct H as (Hz & Hx & S).
    destruct (proj1 (floor_trunc_relation a b Hz) S) as [_ M].
    exists (Z.rem a b). destruct (Z.eqb_spec b 0); [contradiction|].
    rewrite M, m_rem_defined, c_div_defined_true by assumption.
    repeat split; auto; now apply rem_repr.
Qed.

(** The same statement through NanoCore's relational [eval], from any
    environment, on literal operands. *)
Theorem bounded_eval_correspondence : forall op a b renv,
  admitted op a b ->
  exists z, eval renv (EBinOp op (EInt a) (EInt b)) renv (VInt z) /\
            m_arith op a b = Some z /\ c_arith op a b = Some z /\ repr z.
Proof.
  intros op a b renv H.
  destruct (bounded_arith_correspondence op a b H) as (z & E & M & C & R).
  exists z. split; [|auto].
  eapply E_BinArith; [apply E_Int | apply E_Int | exact E].
Qed.

(** Outside the fragment the mismatch is characterised, not unexplained:
    a representable inexact opposite-sign division differs by exactly one
    (quotient) or one divisor (remainder). *)
Theorem bounded_division_mismatch : forall a b,
  repr a -> repr b -> b <> 0 -> ~ (a = i64_min /\ b = -1) -> Z.rem a b * b < 0 ->
  eval_arith_binop OpDiv a b = Some (VInt (m_div a b - 1)) /\
  eval_arith_binop OpMod a b = Some (VInt (m_rem a b + b)) /\
  c_arith OpDiv a b = Some (m_div a b) /\ c_arith OpMod a b = Some (m_rem a b).
Proof.
  intros a b Ha Hb Hz Hx S.
  destruct (proj2 (floor_trunc_relation a b Hz) S) as [D M].
  simpl. destruct (Z.eqb_spec b 0); [contradiction|].
  rewrite D, M, m_div_defined, m_rem_defined, c_div_defined_true by assumption.
  repeat split.
Qed.

(** ** 9. Independent boundary examples, both signs *)

Example neg7_div_3 : eval_arith_binop OpDiv (-7) 3 = Some (VInt (-3)) /\
  m_div (-7) 3 = -2 /\ c_arith OpDiv (-7) 3 = Some (-2).
Proof. vm_compute. repeat split. Qed.

Example neg7_mod_3 : eval_arith_binop OpMod (-7) 3 = Some (VInt 2) /\
  m_rem (-7) 3 = -1 /\ c_arith OpMod (-7) 3 = Some (-1).
Proof. vm_compute. repeat split. Qed.

Example pos7_div_neg3 : eval_arith_binop OpDiv 7 (-3) = Some (VInt (-3)) /\
  m_div 7 (-3) = -2 /\ eval_arith_binop OpMod 7 (-3) = Some (VInt (-2)) /\
  m_rem 7 (-3) = 1.
Proof. vm_compute. repeat split. Qed.

Example neg7_div_neg3 : eval_arith_binop OpDiv (-7) (-3) = Some (VInt 2) /\
  m_div (-7) (-3) = 2 /\ eval_arith_binop OpMod (-7) (-3) = Some (VInt (-1)) /\
  m_rem (-7) (-3) = -1.
Proof. vm_compute. repeat split. Qed.

Example pos7_div_3 : eval_arith_binop OpDiv 7 3 = Some (VInt 2) /\
  m_div 7 3 = 2 /\ eval_arith_binop OpMod 7 3 = Some (VInt 1) /\ m_rem 7 3 = 1.
Proof. vm_compute. repeat split. Qed.

Example max_plus_one : m_add i64_max 1 = i64_min /\ c_arith OpAdd i64_max 1 = None /\
  eval_arith_binop OpAdd i64_max 1 = Some (VInt (2 ^ 63)).
Proof. vm_compute. repeat split. Qed.

Example min_minus_one : m_sub i64_min 1 = i64_max /\ c_arith OpSub i64_min 1 = None.
Proof. vm_compute. repeat split. Qed.

Example min_times_neg1 : m_mul i64_min (-1) = i64_min /\ c_arith OpMul i64_min (-1) = None.
Proof. vm_compute. repeat split. Qed.

Example min_div_1 : m_div i64_min 1 = i64_min /\ c_arith OpDiv i64_min 1 = Some i64_min /\
  eval_arith_binop OpDiv i64_min 1 = Some (VInt i64_min).
Proof. vm_compute. repeat split. Qed.

Example max_div_neg1 : m_div i64_max (-1) = - i64_max /\
  c_arith OpDiv i64_max (-1) = Some (- i64_max) /\
  eval_arith_binop OpDiv i64_max (-1) = Some (VInt (- i64_max)).
Proof. vm_compute. repeat split. Qed.

(** ** 10. Machine words as wrapped exact results

    For representable operands and a non-zero divisor, every machine
    operation is the wrapped mathematical (truncating) result; INT64_MIN / -1
    is the only division whose wrap is not the identity. *)
Lemma m_div_min_neg1_wraps : m_div i64_min (-1) = wrap (Z.quot i64_min (-1)).
Proof. vm_compute. reflexivity. Qed.

Lemma m_div_wraps_defined : forall a b,
  repr a -> repr b -> b <> 0 -> ~ (a = i64_min /\ b = -1) ->
  m_div a b = wrap (Z.quot a b).
Proof.
  intros a b Ha Hb Hz Hx. rewrite m_div_defined by assumption.
  symmetry. apply (proj2 (wrap_id_iff _)). now apply quot_repr.
Qed.

Theorem m_div_wraps_quot : forall a b,
  repr a -> repr b -> b <> 0 -> m_div a b = wrap (Z.quot a b).
Proof.
  intros a b Ha Hb Hz.
  destruct (Z.eq_dec a i64_min) as [Ea|Na]; [destruct (Z.eq_dec b (-1)) as [Eb|Nb]|].
  - rewrite Ea, Eb. exact m_div_min_neg1_wraps.
  - apply m_div_wraps_defined; auto. intros [_ E]. contradiction.
  - apply m_div_wraps_defined; auto. intros [E _]. contradiction.
Qed.

Theorem m_rem_exact : forall a b, b <> 0 -> m_rem a b = Z.rem a b.
Proof. exact m_rem_defined. Qed.
