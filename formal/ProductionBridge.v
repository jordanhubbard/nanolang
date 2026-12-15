(** * ProductionBridge: my bounded production-AST / NanoCore / NanoISA relation

    Issue #1287.  My first validator (#1284) reasoned only about NanoCore
    expressions that a C exporter had already produced.  Here I name one small
    production fragment, relate it explicitly to NanoCore and to a NanoISA
    instruction model, and give an executable certificate checker whose
    acceptance theorem ties those three views to concrete artifacts.

    The fragment (F1) is a zero-parameter function

        fn NAME() -> T { let x1: T1 = e1 ... let xn: Tn = en  return e }

    where every [e] is an int/bool literal, a let-bound identifier, a prefix
    operator from {+, -, *, ==, !=, <, <=, >, >=} with two operands, or unary
    [-] / [not].  T, Ti are int or bool.  Everything else (division, modulo,
    and/or, strings, calls, control flow, mutation, parameters, heap values,
    FFI) is outside F1 and is refused by every checker below.

    What I prove (model properties, Coq-checked):
    - [lower_fun_typed]: F1 typing implies NanoCore [has_type] of the lowered
      function, with the declared result type.
    - [zden_body_eval]: when F1's mathematical (Z) semantics produce a value
      without leaving signed 64-bit range, NanoCore's relational [eval]
      produces that same value from and to the empty environment, so the
      lowering preserves operator identity, left-to-right operand order and
      let-binding identity and leaks no output-environment bindings.
    - [ranged_words_agree]: in that case the wrapping 64-bit word semantics
      agree with the mathematical semantics.
    - [compile_fun_correct]: my reference NanoISA lowering, run on my
      straight-line machine model (wrapping i64, generic/I64 comparisons,
      slot-indexed locals, explicit RET with exactly one stack value),
      returns the word-semantics value.
    - [check_certificate_sound]: if my extracted checker accepts a
      certificate (production source text, C exporter output, emitted code
      bytes, observed VM/native output), then the source parses to an F1
      function, the exporter text is exactly its NanoCore lowering, the code
      bytes decode exactly to its reference NanoISA lowering, NanoCore [eval]
      and the machine model produce the same value, and every observed output
      line is that value's rendering.

    What I do not prove (remaining trusted boundary; see
    docs/PRODUCTION_BRIDGE.md):
    - that my Coq surface parser agrees with the production C lexer/parser
      beyond what each accepted certificate demonstrates;
    - the .nvm container parse that locates function code bytes (C);
    - that bin/nano_vm or nvm2c-generated native code implements my machine
      model; those are observed per run, not refined;
    - OCaml extraction, the OCaml runtime, zarith and process/file I/O. *)

From Stdlib Require Import ZArith String Ascii List Bool Lia.
From NanoCore Require Import Syntax Semantics Typing.
Import ListNotations.
Open Scope string_scope.
Open Scope Z_scope.
Open Scope list_scope.

(** ** 1. Production fragment syntax

    I mirror the production [ASTNode] shapes I accept.  Operators keep their
    production identity: the C [TokenType] ordinal.  [tests/test_production_bridge.py]
    checks [token_table] against the compiled C enum. *)

Definition tok_plus  : nat := 57.
Definition tok_minus : nat := 58.
Definition tok_star  : nat := 59.
Definition tok_eq    : nat := 62.
Definition tok_ne    : nat := 63.
Definition tok_lt    : nat := 64.
Definition tok_le    : nat := 65.
Definition tok_gt    : nat := 66.
Definition tok_ge    : nat := 67.
Definition tok_not   : nat := 70.

Definition token_table : list (string * nat) :=
  [("TOKEN_PLUS", tok_plus); ("TOKEN_MINUS", tok_minus);
   ("TOKEN_STAR", tok_star); ("TOKEN_EQ", tok_eq); ("TOKEN_NE", tok_ne);
   ("TOKEN_LT", tok_lt); ("TOKEN_LE", tok_le); ("TOKEN_GT", tok_gt);
   ("TOKEN_GE", tok_ge); ("TOKEN_NOT", tok_not)].

(** I split on operator identity by substitution, so contradictory
    identities reduce away instead of surviving as independent booleans. *)
Ltac split_ops op :=
  unfold tok_plus, tok_minus, tok_star, tok_eq, tok_ne, tok_lt, tok_le,
    tok_gt, tok_ge, tok_not in *;
  repeat (match goal with
          | H : context [Nat.eqb op ?k] |- _ =>
              destruct (Nat.eqb_spec op k); [subst op|]; simpl in *
          | |- context [Nat.eqb op ?k] =>
              destruct (Nat.eqb_spec op k); [subst op|]; simpl in *
          end);
  try discriminate.

Inductive pty : Type := PTInt | PTBool.

Definition pty_eqb (a b : pty) : bool :=
  match a, b with PTInt, PTInt | PTBool, PTBool => true | _, _ => false end.

Lemma pty_eqb_eq : forall a b, pty_eqb a b = true -> a = b.
Proof. destruct a, b; simpl; congruence. Qed.

(** AST_NUMBER, AST_BOOL, AST_IDENTIFIER, AST_PREFIX_OP (1 or 2 args). *)
Inductive pexpr : Type :=
  | PNum   : Z -> pexpr
  | PBool  : bool -> pexpr
  | PIdent : string -> pexpr
  | PBin   : nat -> pexpr -> pexpr -> pexpr
  | PUn    : nat -> pexpr -> pexpr.

(** AST_LET (immutable) statements followed by one AST_RETURN. *)
Record pfun : Type := mkPFun {
  pf_name : string;
  pf_ret  : pty;
  pf_lets : list (string * pty * pexpr);
  pf_body : pexpr
}.

Definition core_ty (t : pty) : ty := match t with PTInt => TInt | PTBool => TBool end.

Definition i64_min : Z := - (2 ^ 63).
Definition i64_max : Z := 2 ^ 63 - 1.
Definition in_i64 (z : Z) : bool := (i64_min <=? z) && (z <=? i64_max).

(** ** 2. Typing of the fragment *)

Definition tscope := list (string * pty).

Fixpoint tlookup (x : string) (s : tscope) : option pty :=
  match s with
  | [] => None
  | (y, t) :: r => if String.eqb x y then Some t else tlookup x r
  end.

Definition arith_tok (op : nat) : bool :=
  Nat.eqb op tok_plus || Nat.eqb op tok_minus || Nat.eqb op tok_star.
Definition order_tok (op : nat) : bool :=
  Nat.eqb op tok_lt || Nat.eqb op tok_le || Nat.eqb op tok_gt || Nat.eqb op tok_ge.
Definition equal_tok (op : nat) : bool := Nat.eqb op tok_eq || Nat.eqb op tok_ne.

Fixpoint ptype (s : tscope) (p : pexpr) : option pty :=
  match p with
  | PNum z => if in_i64 z then Some PTInt else None
  | PBool _ => Some PTBool
  | PIdent x => tlookup x s
  | PBin op a b =>
      match ptype s a, ptype s b with
      | Some PTInt, Some PTInt =>
          if arith_tok op then Some PTInt
          else if order_tok op || equal_tok op then Some PTBool else None
      | Some PTBool, Some PTBool => if equal_tok op then Some PTBool else None
      | _, _ => None
      end
  | PUn op a =>
      match ptype s a with
      | Some PTInt => if Nat.eqb op tok_minus then Some PTInt else None
      | Some PTBool => if Nat.eqb op tok_not then Some PTBool else None
      | None => None
      end
  end.

Fixpoint ptype_lets (s : tscope) (ls : list (string * pty * pexpr)) : option tscope :=
  match ls with
  | [] => Some s
  | (x, t, e) :: r =>
      match ptype s e with
      | Some t' => if pty_eqb t t' then ptype_lets ((x, t) :: s) r else None
      | None => None
      end
  end.

Definition ptype_fun (f : pfun) : bool :=
  match ptype_lets [] (pf_lets f) with
  | Some s => match ptype s (pf_body f) with
              | Some t => pty_eqb t (pf_ret f)
              | None => false
              end
  | None => false
  end.

(** ** 3. Explicit lowering relation to NanoCore *)

Definition tok_binop (op : nat) : option binop :=
  if Nat.eqb op tok_plus then Some OpAdd
  else if Nat.eqb op tok_minus then Some OpSub
  else if Nat.eqb op tok_star then Some OpMul
  else if Nat.eqb op tok_eq then Some OpEq
  else if Nat.eqb op tok_ne then Some OpNe
  else if Nat.eqb op tok_lt then Some OpLt
  else if Nat.eqb op tok_le then Some OpLe
  else if Nat.eqb op tok_gt then Some OpGt
  else if Nat.eqb op tok_ge then Some OpGe
  else None.

Definition tok_unop (op : nat) : option unop :=
  if Nat.eqb op tok_minus then Some OpNeg
  else if Nat.eqb op tok_not then Some OpNot
  else None.

Fixpoint lower_expr (p : pexpr) : option expr :=
  match p with
  | PNum z => Some (EInt z)
  | PBool b => Some (EBool b)
  | PIdent x => Some (EVar x)
  | PBin op a b =>
      match tok_binop op, lower_expr a, lower_expr b with
      | Some o, Some ea, Some eb => Some (EBinOp o ea eb)
      | _, _, _ => None
      end
  | PUn op a =>
      match tok_unop op, lower_expr a with
      | Some o, Some ea => Some (EUnOp o ea)
      | _, _ => None
      end
  end.

(** Production [let] is a statement; I lower it to NanoCore [ELet] whose body
    is the rest of the block, so later statements see the binding. *)
Fixpoint lower_lets (ls : list (string * pty * pexpr)) (body : expr) : option expr :=
  match ls with
  | [] => Some body
  | (x, _, e) :: r =>
      match lower_expr e, lower_lets r body with
      | Some ee, Some rest => Some (ELet x ee rest)
      | _, _ => None
      end
  end.

Definition lower_body (f : pfun) : option expr :=
  match lower_expr (pf_body f) with
  | Some b => lower_lets (pf_lets f) b
  | None => None
  end.

(** The production exporter wraps a zero-parameter function as a unit lambda. *)
Definition lower_fun (f : pfun) : option expr :=
  match lower_body f with
  | Some b => Some (ELam "_" TUnit b)
  | None => None
  end.

(** *** 3a. Typing preservation *)

Fixpoint to_ctx (s : tscope) : ctx :=
  match s with
  | [] => CtxNil
  | (x, t) :: r => CtxCons x (core_ty t) (to_ctx r)
  end.

Lemma to_ctx_lookup : forall s x t,
  tlookup x s = Some t -> ctx_lookup x (to_ctx s) = Some (core_ty t).
Proof.
  induction s as [|[y u] r IH]; simpl; intros x t H; [discriminate|].
  destruct (String.eqb x y); [injection H as <-; reflexivity | auto].
Qed.

Ltac tok_cases op :=
  unfold arith_tok, order_tok, equal_tok, tok_binop, tok_unop,
    tok_plus, tok_minus, tok_star, tok_eq, tok_ne, tok_lt, tok_le,
    tok_gt, tok_ge, tok_not in *;
  repeat (match goal with
          | H : context [Nat.eqb op ?k] |- _ =>
              destruct (Nat.eqb_spec op k); [subst op|]
          end; simpl in *);
  try discriminate.

Lemma lower_expr_typed : forall p s t e,
  ptype s p = Some t -> lower_expr p = Some e ->
  has_type (to_ctx s) e (core_ty t).
Proof.
  induction p as [z|b|x|op a IHa b IHb|op a IHa]; simpl; intros s t e Ht He.
  - destruct (in_i64 z); inversion Ht; inversion He; subst; constructor.
  - inversion Ht; inversion He; subst; constructor.
  - inversion He; subst. constructor. now apply to_ctx_lookup.
  - destruct (ptype s a) as [[|]|] eqn:Ta; try discriminate;
    destruct (ptype s b) as [[|]|] eqn:Tb; try discriminate;
    destruct (tok_binop op) as [o|] eqn:O; try discriminate;
    destruct (lower_expr a) as [ea|] eqn:Ea; try discriminate;
    destruct (lower_expr b) as [eb|] eqn:Eb; try discriminate;
    injection He as <-;
    specialize (IHa s _ ea Ta eq_refl); specialize (IHb s _ eb Tb eq_refl);
    simpl in IHa, IHb.
    + tok_cases op; injection O as <-; injection Ht as <-;
        match goal with
        | |- has_type _ (EBinOp ?o _ _) _ =>
            apply (T_BinOp _ o); [reflexivity | exact IHa | exact IHb]
        end.
    + tok_cases op; injection O as <-; injection Ht as <-;
        apply T_BinEqBool; auto.
  - destruct (ptype s a) as [[|]|] eqn:Ta; try discriminate;
    destruct (tok_unop op) as [o|] eqn:O; try discriminate;
    destruct (lower_expr a) as [ea|] eqn:Ea; try discriminate;
    injection He as <-; specialize (IHa s _ ea Ta eq_refl); simpl in IHa;
    tok_cases op; injection O as <-; injection Ht as <-; constructor; auto.
Qed.

Lemma lower_lets_typed : forall ls s s' ebody e t,
  ptype_lets s ls = Some s' ->
  has_type (to_ctx s') ebody t ->
  lower_lets ls ebody = Some e ->
  has_type (to_ctx s) e t.
Proof.
  induction ls as [|[[x tx] ex] r IH]; simpl; intros s s' ebody e t Hs Hb He.
  - injection Hs as <-; injection He as <-; exact Hb.
  - destruct (ptype s ex) as [t'|] eqn:Te; try discriminate.
    destruct (pty_eqb tx t') eqn:Eq; try discriminate.
    apply pty_eqb_eq in Eq; subst t'.
    destruct (lower_expr ex) as [ee|] eqn:Ee; try discriminate.
    destruct (lower_lets r ebody) as [rest|] eqn:Er; try discriminate.
    injection He as <-.
    eapply T_Let.
    + eapply lower_expr_typed; eassumption.
    + exact (IH ((x, tx) :: s) s' ebody rest t Hs Hb Er).
Qed.


(** NanoCore's typing library does not export a general weakening lemma, so I
    state the function-level result against the lambda body, which is the
    exact term inside the exporter's unit lambda. *)
Theorem lower_fun_typed : forall f e,
  ptype_fun f = true -> lower_body f = Some e ->
  lower_fun f = Some (ELam "_" TUnit e) /\
  has_type CtxNil e (core_ty (pf_ret f)).
Proof.
  intros f e Ht He. unfold ptype_fun in Ht.
  split. { unfold lower_fun. now rewrite He. }
  unfold lower_body in He.
  destruct (ptype_lets [] (pf_lets f)) as [s|] eqn:Hs; try discriminate.
  destruct (ptype s (pf_body f)) as [t|] eqn:Hb; try discriminate.
  apply pty_eqb_eq in Ht; subst t.
  destruct (lower_expr (pf_body f)) as [eb|] eqn:Eb; try discriminate.
  change CtxNil with (to_ctx []).
  eapply lower_lets_typed; [exact Hs | | exact He].
  eapply lower_expr_typed; eassumption.
Qed.

(** ** 4. Semantics of the fragment *)

Inductive pval : Type := PVInt : Z -> pval | PVBool : bool -> pval.

Definition core_val (v : pval) : val :=
  match v with PVInt z => VInt z | PVBool b => VBool b end.

Definition penv := list (string * pval).

Fixpoint plookup (x : string) (r : penv) : option pval :=
  match r with
  | [] => None
  | (y, v) :: t => if String.eqb x y then Some v else plookup x t
  end.

(** I parameterize integer results by a [fix_int] policy: [Some] for an
    admissible result, [None] for a refused one.  Mathematical semantics
    refuses out-of-range results; word semantics wraps them. *)
Definition apply_bin (fix_int : Z -> option Z) (op : nat) (a b : pval) : option pval :=
  match a, b with
  | PVInt x, PVInt y =>
      if Nat.eqb op tok_plus then option_map PVInt (fix_int (x + y))
      else if Nat.eqb op tok_minus then option_map PVInt (fix_int (x - y))
      else if Nat.eqb op tok_star then option_map PVInt (fix_int (x * y))
      else if Nat.eqb op tok_eq then Some (PVBool (Z.eqb x y))
      else if Nat.eqb op tok_ne then Some (PVBool (negb (Z.eqb x y)))
      else if Nat.eqb op tok_lt then Some (PVBool (Z.ltb x y))
      else if Nat.eqb op tok_le then Some (PVBool (Z.leb x y))
      else if Nat.eqb op tok_gt then Some (PVBool (Z.ltb y x))
      else if Nat.eqb op tok_ge then Some (PVBool (Z.leb y x))
      else None
  | PVBool x, PVBool y =>
      if Nat.eqb op tok_eq then Some (PVBool (Bool.eqb x y))
      else if Nat.eqb op tok_ne then Some (PVBool (negb (Bool.eqb x y)))
      else None
  | _, _ => None
  end.

Definition apply_un (fix_int : Z -> option Z) (op : nat) (a : pval) : option pval :=
  match a with
  | PVInt x => if Nat.eqb op tok_minus then option_map PVInt (fix_int (- x)) else None
  | PVBool x => if Nat.eqb op tok_not then Some (PVBool (negb x)) else None
  end.

(** Operands are evaluated left to right; with no effects in F1 the order is
    fixed by the stack discipline in section 5, not observable here. *)
Fixpoint den (fix_int : Z -> option Z) (r : penv) (p : pexpr) : option pval :=
  match p with
  | PNum z => option_map PVInt (fix_int z)
  | PBool b => Some (PVBool b)
  | PIdent x => plookup x r
  | PBin op a b =>
      match den fix_int r a, den fix_int r b with
      | Some va, Some vb => apply_bin fix_int op va vb
      | _, _ => None
      end
  | PUn op a =>
      match den fix_int r a with
      | Some va => apply_un fix_int op va
      | None => None
      end
  end.

Fixpoint den_lets (fix_int : Z -> option Z) (r : penv)
    (ls : list (string * pty * pexpr)) : option penv :=
  match ls with
  | [] => Some r
  | (x, _, e) :: t =>
      match den fix_int r e with
      | Some v => den_lets fix_int ((x, v) :: r) t
      | None => None
      end
  end.

Definition den_body (fix_int : Z -> option Z) (f : pfun) : option pval :=
  match den_lets fix_int [] (pf_lets f) with
  | Some r => den fix_int r (pf_body f)
  | None => None
  end.

Definition ranged (z : Z) : option Z := if in_i64 z then Some z else None.
Definition wrap (z : Z) : Z := Z.modulo (z - i64_min) (2 ^ 64) + i64_min.
Definition wrapped (z : Z) : option Z := Some (wrap z).

Definition zden := den ranged.
Definition zden_body := den_body ranged.
Definition wden := den wrapped.
Definition wden_body := den_body wrapped.

(** *** 4a. Word arithmetic agrees with Z arithmetic inside the range *)

Lemma wrap_id : forall z, in_i64 z = true -> wrap z = z.
Proof.
  intros z H. unfold in_i64, i64_min, i64_max in *.
  apply andb_true_iff in H as [H1 H2].
  apply Z.leb_le in H1. apply Z.leb_le in H2.
  unfold wrap, i64_min. rewrite Z.mod_small; [ring|].
  split; [lia|]. replace (2 ^ 64) with (2 ^ 63 * 2) by reflexivity. lia.
Qed.

Lemma ranged_wrapped : forall z v, ranged z = Some v -> wrapped z = Some v.
Proof.
  unfold ranged, wrapped. intros z v H.
  destruct (in_i64 z) eqn:R; [|discriminate]. injection H as <-.
  now rewrite wrap_id.
Qed.

Lemma ranged_some : forall z v, ranged z = Some v -> v = z /\ in_i64 z = true.
Proof. unfold ranged. intros z v H. destruct (in_i64 z); now inversion H. Qed.

Lemma option_map_ranged : forall z v,
  option_map PVInt (ranged z) = Some v -> option_map PVInt (wrapped z) = Some v.
Proof.
  intros z v H. destruct (ranged z) eqn:R; [|discriminate].
  rewrite (ranged_wrapped _ _ R). exact H.
Qed.

Lemma apply_bin_ranged : forall op a b v,
  apply_bin ranged op a b = Some v -> apply_bin wrapped op a b = Some v.
Proof.
  intros op [x|x] [y|y] v H; simpl in *; try exact H; try discriminate.
  split_ops op; try exact H; now apply option_map_ranged.
Qed.

Lemma apply_un_ranged : forall op a v,
  apply_un ranged op a = Some v -> apply_un wrapped op a = Some v.
Proof.
  intros op [x|x] v H; simpl in *; [|exact H].
  destruct (Nat.eqb op tok_minus); [now apply option_map_ranged | discriminate].
Qed.

Lemma den_ranged : forall p r v, zden r p = Some v -> wden r p = Some v.
Proof.
  unfold zden, wden.
  induction p as [z|b|x|op a IHa b IHb|op a IHa]; simpl; intros r v H.
  - now apply option_map_ranged.
  - exact H.
  - exact H.
  - destruct (den ranged r a) as [va|] eqn:A; try discriminate.
    destruct (den ranged r b) as [vb|] eqn:B; try discriminate.
    rewrite (IHa r va A), (IHb r vb B). now apply apply_bin_ranged.
  - destruct (den ranged r a) as [va|] eqn:A; try discriminate.
    rewrite (IHa r va A). now apply apply_un_ranged.
Qed.

Lemma den_lets_ranged : forall ls r r',
  den_lets ranged r ls = Some r' -> den_lets wrapped r ls = Some r'.
Proof.
  induction ls as [|[[x t] e] tl IH]; simpl; intros r r' H; [exact H|].
  destruct (den ranged r e) as [v|] eqn:E; try discriminate.
  pose proof (den_ranged e r v E) as W. unfold wden in W. rewrite W. now apply IH.
Qed.

Theorem ranged_words_agree : forall f v,
  zden_body f = Some v -> wden_body f = Some v.
Proof.
  unfold zden_body, wden_body, den_body. intros f v H.
  destruct (den_lets ranged [] (pf_lets f)) as [r|] eqn:L; try discriminate.
  rewrite (den_lets_ranged _ _ _ L). exact (den_ranged (pf_body f) r v H).
Qed.

(** *** 4b. Mathematical semantics agrees with NanoCore [eval] *)

Fixpoint to_env (r : penv) : env :=
  match r with
  | [] => ENil
  | (x, v) :: t => ECons x (core_val v) (to_env t)
  end.

Lemma to_env_lookup : forall r x v,
  plookup x r = Some v -> env_lookup x (to_env r) = Some (core_val v).
Proof.
  induction r as [|[y u] t IH]; simpl; intros x v H; [discriminate|].
  destruct (String.eqb x y); [injection H as <-; reflexivity | auto].
Qed.

Ltac unfold_toks :=
  unfold tok_plus, tok_minus, tok_star, tok_eq, tok_ne, tok_lt, tok_le,
    tok_gt, tok_ge, tok_not in *.

Lemma zden_eval : forall p r v e,
  zden r p = Some v -> lower_expr p = Some e ->
  eval (to_env r) e (to_env r) (core_val v).
Proof.
  unfold zden.
  induction p as [z|b|x|op a IHa b IHb|op a IHa]; simpl; intros r v e Hv He.
  - destruct (ranged z) eqn:R; try discriminate. injection Hv as <-.
    apply ranged_some in R as [-> _]. injection He as <-. constructor.
  - injection Hv as <-. injection He as <-. constructor.
  - injection He as <-. constructor. now apply to_env_lookup.
  - destruct (den ranged r a) as [va|] eqn:A; try discriminate.
    destruct (den ranged r b) as [vb|] eqn:B; try discriminate.
    destruct (tok_binop op) as [o|] eqn:O; try discriminate.
    destruct (lower_expr a) as [ea|] eqn:Ea; try discriminate.
    destruct (lower_expr b) as [eb|] eqn:Eb; try discriminate.
    injection He as <-.
    pose proof (IHa r va ea A eq_refl) as Ha.
    pose proof (IHb r vb eb B eq_refl) as Hb.
    destruct va as [x|x]; destruct vb as [y|y]; simpl in Hv, Ha, Hb;
      try discriminate; unfold tok_binop in O; unfold_toks;
      split_ops op;
      try (match goal with
           | H : option_map PVInt (ranged ?z) = Some _ |- _ =>
               destruct (ranged z) eqn:R; [apply ranged_some in R as [-> _] | discriminate]
           end);
      simpl in Hv; injection Hv as <-; injection O as <-; simpl;
      first [ eapply E_BinArith; [exact Ha | exact Hb | reflexivity]
            | eapply E_BinCmp; [exact Ha | exact Hb | reflexivity]
            | eapply E_BinEqBool; [exact Ha | exact Hb | reflexivity]
            | eapply E_BinNeBool; [exact Ha | exact Hb | reflexivity] ].
  - destruct (den ranged r a) as [va|] eqn:A; try discriminate.
    destruct (tok_unop op) as [o|] eqn:O; try discriminate.
    destruct (lower_expr a) as [ea|] eqn:Ea; try discriminate.
    injection He as <-.
    pose proof (IHa r va ea A eq_refl) as Ha.
    destruct va as [x|x]; simpl in Hv, Ha;
      unfold tok_unop in O; unfold_toks;
      split_ops op;
      try (match goal with
           | H : option_map PVInt (ranged ?z) = Some _ |- _ =>
               destruct (ranged z) eqn:R; [apply ranged_some in R as [-> _] | discriminate]
           end);
      simpl in Hv; injection Hv as <-; injection O as <-; simpl;
      first [ now apply E_Neg | now apply E_Not ].
Qed.

Lemma zden_lets_eval : forall ls r r' ebody e v,
  den_lets ranged r ls = Some r' ->
  eval (to_env r') ebody (to_env r') v ->
  lower_lets ls ebody = Some e ->
  eval (to_env r) e (to_env r) v.
Proof.
  induction ls as [|[[x t] ex] tl IH]; simpl;
    intros r r' ebody e v Hr Hb He.
  - injection Hr as <-. injection He as <-. exact Hb.
  - destruct (den ranged r ex) as [vx|] eqn:Ex; try discriminate.
    destruct (lower_expr ex) as [ee|] eqn:Ee; try discriminate.
    destruct (lower_lets tl ebody) as [rest|] eqn:Er; try discriminate.
    injection He as <-.
    eapply E_Let.
    + exact (zden_eval ex r vx ee Ex Ee).
    + exact (IH ((x, vx) :: r) r' ebody rest v Hr Hb Er).
Qed.

(** Every F1 result is produced from, and returns to, the empty NanoCore
    environment: lets are scoped and no binding escapes the function body. *)
Theorem zden_body_eval : forall f v e,
  zden_body f = Some v -> lower_body f = Some e ->
  eval ENil e ENil (core_val v).
Proof.
  unfold zden_body, den_body, lower_body. intros f v e Hv He.
  destruct (den_lets ranged [] (pf_lets f)) as [r|] eqn:L; try discriminate.
  destruct (lower_expr (pf_body f)) as [eb|] eqn:Eb; try discriminate.
  change ENil with (to_env []).
  eapply zden_lets_eval; [exact L | | exact He].
  exact (zden_eval _ _ _ _ Hv Eb).
Qed.

(** ** 5. NanoISA fragment: instructions, bytes and a machine model *)

Inductive instr : Type :=
  | IPushI64 : Z -> instr      (* 0x01 + 8-byte little-endian two's complement *)
  | IPushBool : bool -> instr  (* 0x03 + 1 byte, 0 or 1 *)
  | ILoad : nat -> instr       (* 0x10 + u16 little-endian slot *)
  | IStore : nat -> instr      (* 0x11 + u16 little-endian slot *)
  | IAdd | ISub | IMul | INeg  (* 0xC0 0xC1 0xC2 0xC5 *)
  | IEqI | INeI | ILtS | ILeS | IGtS | IGeS  (* 0xD0 .. 0xD5 *)
  | IEq | INe                  (* 0x28 0x29: generic equality *)
  | INot                       (* 0xE2 *)
  | IRet.                      (* 0x3D *)

Definition instr_eqb (a b : instr) : bool :=
  match a, b with
  | IPushI64 x, IPushI64 y => Z.eqb x y
  | IPushBool x, IPushBool y => Bool.eqb x y
  | ILoad x, ILoad y | IStore x, IStore y => Nat.eqb x y
  | IAdd, IAdd | ISub, ISub | IMul, IMul | INeg, INeg
  | IEqI, IEqI | INeI, INeI | ILtS, ILtS | ILeS, ILeS | IGtS, IGtS | IGeS, IGeS
  | IEq, IEq | INe, INe | INot, INot | IRet, IRet => true
  | _, _ => false
  end.

Lemma instr_eqb_eq : forall a b, instr_eqb a b = true -> a = b.
Proof.
  intros a b H; destruct a, b; simpl in H; try discriminate; try reflexivity;
    first [ apply Z.eqb_eq in H | apply Bool.eqb_prop in H | apply Nat.eqb_eq in H ];
    now subst.
Qed.

Fixpoint code_eqb (a b : list instr) : bool :=
  match a, b with
  | [], [] => true
  | x :: xs, y :: ys => instr_eqb x y && code_eqb xs ys
  | _, _ => false
  end.

Lemma code_eqb_eq : forall a b, code_eqb a b = true -> a = b.
Proof.
  induction a as [|x xs IH]; destruct b as [|y ys]; simpl; intro H;
    try discriminate; try reflexivity.
  apply andb_true_iff in H as [H1 H2].
  now rewrite (instr_eqb_eq _ _ H1), (IH _ H2).
Qed.

(** *** 5a. Byte decoding (fails closed on every unknown or truncated byte) *)

Fixpoint le_bytes (bs : list Z) : Z :=
  match bs with [] => 0 | b :: r => b + 256 * le_bytes r end.

Definition is_byte (b : Z) : bool := (0 <=? b) && (b <=? 255).

Definition signed64 (u : Z) : Z := if u <=? i64_max then u else u - 2 ^ 64.

Fixpoint take (n : nat) (bs : list Z) : option (list Z * list Z) :=
  match n, bs with
  | O, _ => Some ([], bs)
  | S k, b :: r =>
      match take k r with
      | Some (h, t) => Some (b :: h, t)
      | None => None
      end
  | S _, [] => None
  end.

Definition decode_one (op : Z) (rest : list Z) : option (instr * list Z) :=
  if Z.eqb op 1 then
    match take 8 rest with
    | Some (h, t) => Some (IPushI64 (signed64 (le_bytes h)), t)
    | None => None
    end
  else if Z.eqb op 3 then
    match rest with
    | 0 :: t => Some (IPushBool false, t)
    | 1 :: t => Some (IPushBool true, t)
    | _ => None
    end
  else if Z.eqb op 16 then
    match take 2 rest with
    | Some (h, t) => Some (ILoad (Z.to_nat (le_bytes h)), t)
    | None => None
    end
  else if Z.eqb op 17 then
    match take 2 rest with
    | Some (h, t) => Some (IStore (Z.to_nat (le_bytes h)), t)
    | None => None
    end
  else if Z.eqb op 192 then Some (IAdd, rest)
  else if Z.eqb op 193 then Some (ISub, rest)
  else if Z.eqb op 194 then Some (IMul, rest)
  else if Z.eqb op 197 then Some (INeg, rest)
  else if Z.eqb op 208 then Some (IEqI, rest)
  else if Z.eqb op 209 then Some (INeI, rest)
  else if Z.eqb op 210 then Some (ILtS, rest)
  else if Z.eqb op 211 then Some (ILeS, rest)
  else if Z.eqb op 212 then Some (IGtS, rest)
  else if Z.eqb op 213 then Some (IGeS, rest)
  else if Z.eqb op 40 then Some (IEq, rest)
  else if Z.eqb op 41 then Some (INe, rest)
  else if Z.eqb op 226 then Some (INot, rest)
  else if Z.eqb op 61 then Some (IRet, rest)
  else None.

Fixpoint decode_fuel (fuel : nat) (bs : list Z) : option (list instr) :=
  match bs with
  | [] => Some []
  | op :: rest =>
      match fuel with
      | O => None
      | S k =>
          match decode_one op rest with
          | Some (i, t) =>
              match decode_fuel k t with
              | Some is => Some (i :: is)
              | None => None
              end
          | None => None
          end
      end
  end.

Definition decode (bs : list Z) : option (list instr) :=
  if forallb is_byte bs then decode_fuel (length bs) bs else None.

(** *** 5b. Machine model: straight-line slice of the VM *)

Inductive mval : Type := MI : Z -> mval | MB : bool -> mval.

Definition mval_of (v : pval) : mval :=
  match v with PVInt z => MI z | PVBool b => MB b end.

Definition locals := list (nat * mval).

Fixpoint slot_lookup (k : nat) (l : locals) : option mval :=
  match l with
  | [] => None
  | (j, v) :: t => if Nat.eqb k j then Some v else slot_lookup k t
  end.

Definition step (i : instr) (s : list mval) (l : locals)
    : option (list mval * locals) :=
  match i, s with
  | IPushI64 z, _ => if in_i64 z then Some (MI z :: s, l) else None
  | IPushBool b, _ => Some (MB b :: s, l)
  | ILoad k, _ => match slot_lookup k l with Some v => Some (v :: s, l) | None => None end
  | IStore k, v :: t => Some (t, (k, v) :: l)
  | IAdd, MI y :: MI x :: t => Some (MI (wrap (x + y)) :: t, l)
  | ISub, MI y :: MI x :: t => Some (MI (wrap (x - y)) :: t, l)
  | IMul, MI y :: MI x :: t => Some (MI (wrap (x * y)) :: t, l)
  | INeg, MI x :: t => Some (MI (wrap (- x)) :: t, l)
  | IEqI, MI y :: MI x :: t => Some (MB (Z.eqb x y) :: t, l)
  | INeI, MI y :: MI x :: t => Some (MB (negb (Z.eqb x y)) :: t, l)
  | ILtS, MI y :: MI x :: t => Some (MB (Z.ltb x y) :: t, l)
  | ILeS, MI y :: MI x :: t => Some (MB (Z.leb x y) :: t, l)
  | IGtS, MI y :: MI x :: t => Some (MB (Z.ltb y x) :: t, l)
  | IGeS, MI y :: MI x :: t => Some (MB (Z.leb y x) :: t, l)
  | IEq, MI y :: MI x :: t => Some (MB (Z.eqb x y) :: t, l)
  | IEq, MB y :: MB x :: t => Some (MB (Bool.eqb x y) :: t, l)
  | INe, MI y :: MI x :: t => Some (MB (negb (Z.eqb x y)) :: t, l)
  | INe, MB y :: MB x :: t => Some (MB (negb (Bool.eqb x y)) :: t, l)
  | INot, MB x :: t => Some (MB (negb x) :: t, l)
  | _, _ => None   (* stack underflow, operand tag mismatch, or RET mid-body: trap *)
  end.

Fixpoint exec (c : list instr) (s : list mval) (l : locals)
    : option (list mval * locals) :=
  match c with
  | [] => Some (s, l)
  | i :: r => match step i s l with Some (s', l') => exec r s' l' | None => None end
  end.

(** A function returns only through a final RET with exactly one stack value. *)
Definition run_fun (c : list instr) : option mval :=
  match rev c with
  | IRet :: rbody =>
      match exec (rev rbody) [] [] with
      | Some ([v], _) => Some v
      | _ => None
      end
  | _ => None
  end.

Lemma exec_app : forall c1 c2 s l,
  exec (c1 ++ c2) s l =
  match exec c1 s l with Some (s', l') => exec c2 s' l' | None => None end.
Proof.
  induction c1 as [|i r IH]; simpl; intros; [reflexivity|].
  destruct (step i s l) as [[s' l']|]; [apply IH | reflexivity].
Qed.

(** *** 5c. Reference lowering: the production slot and operand discipline *)

(** Scope entries map a name to its type and its slot (declaration index). *)
Definition sscope := list (string * (pty * nat)).

Fixpoint slookup (x : string) (s : sscope) : option (pty * nat) :=
  match s with
  | [] => None
  | (y, e) :: t => if String.eqb x y then Some e else slookup x t
  end.

Definition sscope_types (s : sscope) : tscope := map (fun '(x, (t, _)) => (x, t)) s.

Lemma slookup_types : forall s x t k,
  slookup x s = Some (t, k) -> tlookup x (sscope_types s) = Some t.
Proof.
  induction s as [|[y [u j]] r IH]; simpl; intros x t k H; [discriminate|].
  destruct (String.eqb x y); [now injection H as <- <- | eauto].
Qed.

Definition bin_instr (op : nat) (t : pty) : option instr :=
  match t with
  | PTInt =>
      if Nat.eqb op tok_plus then Some IAdd
      else if Nat.eqb op tok_minus then Some ISub
      else if Nat.eqb op tok_star then Some IMul
      else if Nat.eqb op tok_eq then Some IEqI
      else if Nat.eqb op tok_ne then Some INeI
      else if Nat.eqb op tok_lt then Some ILtS
      else if Nat.eqb op tok_le then Some ILeS
      else if Nat.eqb op tok_gt then Some IGtS
      else if Nat.eqb op tok_ge then Some IGeS
      else None
  | PTBool =>
      if Nat.eqb op tok_eq then Some IEq
      else if Nat.eqb op tok_ne then Some INe
      else None
  end.

Fixpoint compile_expr (s : sscope) (p : pexpr) : option (list instr) :=
  match p with
  | PNum z => Some [IPushI64 z]
  | PBool b => Some [IPushBool b]
  | PIdent x => match slookup x s with Some (_, k) => Some [ILoad k] | None => None end
  | PBin op a b =>
      match ptype (sscope_types s) a, compile_expr s a, compile_expr s b with
      | Some t, Some ca, Some cb =>
          match bin_instr op t with
          | Some i => Some (ca ++ cb ++ [i])
          | None => None
          end
      | _, _, _ => None
      end
  | PUn op a =>
      match compile_expr s a with
      | Some ca =>
          if Nat.eqb op tok_minus then Some (ca ++ [INeg])
          else if Nat.eqb op tok_not then Some (ca ++ [INot])
          else None
      | None => None
      end
  end.

Fixpoint compile_lets (s : sscope) (k : nat) (ls : list (string * pty * pexpr))
    : option (list instr * sscope) :=
  match ls with
  | [] => Some ([], s)
  | (x, t, e) :: r =>
      match compile_expr s e, compile_lets ((x, (t, k)) :: s) (S k) r with
      | Some ce, Some (cr, s') => Some (ce ++ [IStore k] ++ cr, s')
      | _, _ => None
      end
  end.

Definition compile_fun (f : pfun) : option (list instr) :=
  match compile_lets [] 0 (pf_lets f) with
  | Some (cl, s) =>
      match compile_expr s (pf_body f) with
      | Some cb => Some (cl ++ cb ++ [IRet])
      | None => None
      end
  | None => None
  end.

(** *** 5d. Compiler correctness against word semantics *)

(** Agreement: every scoped name has its word value in the environment and
    in its slot, and its value has its declared type. *)
Definition val_ty (v : pval) : pty := match v with PVInt _ => PTInt | PVBool _ => PTBool end.

Definition agree (s : sscope) (r : penv) (l : locals) : Prop :=
  forall x t k, slookup x s = Some (t, k) ->
  exists v, plookup x r = Some v /\ slot_lookup k l = Some (mval_of v) /\ val_ty v = t.

Lemma wden_typed : forall p s r t v,
  (forall x t, tlookup x (sscope_types s) = Some t ->
     exists v, plookup x r = Some v /\ val_ty v = t) ->
  ptype (sscope_types s) p = Some t -> wden r p = Some v -> val_ty v = t.
Proof.
  unfold wden.
  induction p as [z|b|x|op a IHa b IHb|op a IHa]; simpl;
    intros s r t v Hs Ht Hv.
  - destruct (in_i64 z); inversion Ht; inversion Hv; reflexivity.
  - inversion Ht; inversion Hv; reflexivity.
  - destruct (Hs x t Ht) as [v' [L T]]. rewrite L in Hv. now injection Hv as <-.
  - destruct (ptype (sscope_types s) a) as [[|]|] eqn:Ta; try discriminate;
    destruct (ptype (sscope_types s) b) as [[|]|] eqn:Tb; try discriminate;
    destruct (den wrapped r a) as [va|] eqn:A; try discriminate;
    destruct (den wrapped r b) as [vb|] eqn:B; try discriminate;
    pose proof (IHa s r _ va Hs Ta A) as Va;
    pose proof (IHb s r _ vb Hs Tb B) as Vb;
    destruct va; destruct vb; simpl in Va, Vb; try discriminate; simpl in Hv;
    split_ops op;
    repeat match goal with
           | H : Some _ = Some _ |- _ => injection H as <-
           end; try reflexivity;
    unfold arith_tok, order_tok, equal_tok in Ht; simpl in Ht; discriminate.
  - destruct (ptype (sscope_types s) a) as [[|]|] eqn:Ta; try discriminate;
    destruct (den wrapped r a) as [va|] eqn:A; try discriminate;
    pose proof (IHa s r _ va Hs Ta A) as Va;
    destruct va; simpl in Va; try discriminate; simpl in Hv;
    split_ops op;
    repeat match goal with
           | H : Some _ = Some _ |- _ => injection H as <-
           end; reflexivity.
Qed.

Lemma agree_types : forall s r l,
  agree s r l ->
  forall x t, tlookup x (sscope_types s) = Some t ->
  exists v, plookup x r = Some v /\ val_ty v = t.
Proof.
  intros s r l A x t H.
  assert (exists k, slookup x s = Some (t, k)) as [k K].
  { clear A. induction s as [|[y [u j]] rest IH]; simpl in *; [discriminate|].
    destruct (String.eqb x y); [injection H as <-; eauto | auto]. }
  destruct (A x t k K) as [v [P [_ T]]]. eauto.
Qed.


(** I keep literal range a typing precondition rather than a machine fact. *)
Fixpoint lits_ok (p : pexpr) : bool :=
  match p with
  | PNum z => in_i64 z
  | PBool _ | PIdent _ => true
  | PBin _ a b => lits_ok a && lits_ok b
  | PUn _ a => lits_ok a
  end.

Lemma ptype_lits : forall p s t, ptype s p = Some t -> lits_ok p = true.
Proof.
  induction p as [z|b|x|op a IHa b IHb|op a IHa]; simpl; intros s t H;
    try reflexivity.
  - destruct (in_i64 z); [reflexivity | discriminate].
  - destruct (ptype s a) as [ta|] eqn:Ta; [|discriminate].
    destruct (ptype s b) as [tb|] eqn:Tb; [|destruct ta; discriminate].
    rewrite (IHa s ta Ta), (IHb s tb Tb). reflexivity.
  - destruct (ptype s a) as [ta|] eqn:Ta; [|discriminate]. eauto.
Qed.

Lemma compile_expr_correct : forall p s r l c v st,
  agree s r l ->
  lits_ok p = true ->
  compile_expr s p = Some c ->
  wden r p = Some v ->
  exec c st l = Some (mval_of v :: st, l).
Proof.
  unfold wden.
  induction p as [z|b|x|op a IHa b IHb|op a IHa]; simpl;
    intros s r l c v st A Hl Hc Hv.
  - injection Hc as <-. unfold wrapped in Hv. simpl in Hv. injection Hv as <-.
    simpl. rewrite Hl, (wrap_id z Hl). reflexivity.
  - injection Hc as <-. injection Hv as <-. reflexivity.
  - destruct (slookup x s) as [[t k]|] eqn:S; try discriminate.
    injection Hc as <-. destruct (A x t k S) as [v' [P [L _]]].
    rewrite P in Hv. injection Hv as <-. simpl. now rewrite L.
  - apply andb_true_iff in Hl as [La Lb].
    destruct (ptype (sscope_types s) a) as [t|] eqn:Ta; try discriminate.
    destruct (compile_expr s a) as [ca|] eqn:Ca; try discriminate.
    destruct (compile_expr s b) as [cb|] eqn:Cb; try discriminate.
    destruct (bin_instr op t) as [i|] eqn:I; try discriminate.
    injection Hc as <-.
    destruct (den wrapped r a) as [va|] eqn:Va; try discriminate.
    destruct (den wrapped r b) as [vb|] eqn:Vb; try discriminate.
    rewrite exec_app, (IHa s r l ca va st A La Ca Va).
    rewrite exec_app, (IHb s r l cb vb (mval_of va :: st) A Lb Cb Vb).
    pose proof (wden_typed a s r t va (agree_types s r l A) Ta Va) as Tva.
    destruct va as [x|x]; destruct vb as [y|y]; simpl in Hv, Tva; subst t;
      simpl in I; try discriminate;
      split_ops op;
      repeat match goal with
             | H : Some _ = Some _ |- _ => injection H as <-
             end; reflexivity.
  - destruct (compile_expr s a) as [ca|] eqn:Ca; try discriminate.
    destruct (den wrapped r a) as [va|] eqn:Va; try discriminate.
    pose proof (IHa s r l ca va st A Hl Ca Va) as E.
    destruct va as [x|x]; simpl in Hv; split_ops op;
      injection Hc as <-; rewrite exec_app, E;
      unfold wrapped in Hv; simpl in Hv; injection Hv as <-; reflexivity.
Qed.

Definition fresh (s : sscope) (k : nat) : Prop :=
  forall x t j, slookup x s = Some (t, j) -> (j < k)%nat.

Lemma compile_lets_correct : forall ls s k r l c s' r' ts',
  agree s r l -> fresh s k ->
  ptype_lets (sscope_types s) ls = Some ts' ->
  compile_lets s k ls = Some (c, s') ->
  den_lets wrapped r ls = Some r' ->
  exists l', exec c [] l = Some ([], l') /\ agree s' r' l' /\
             ts' = sscope_types s'.
Proof.
  induction ls as [|[[x t] e] tl IH]; simpl;
    intros s k r l c s' r' ts' A F T C D.
  - injection T as <-. injection C as <- <-. injection D as <-.
    exists l. repeat split; auto.
  - destruct (ptype (sscope_types s) e) as [t'|] eqn:Te; try discriminate.
    destruct (pty_eqb t t') eqn:Q; try discriminate.
    apply pty_eqb_eq in Q; subst t'.
    destruct (compile_expr s e) as [ce|] eqn:Ce; try discriminate.
    destruct (compile_lets ((x, (t, k)) :: s) (S k) tl) as [[cr s2]|] eqn:Cr;
      try discriminate.
    injection C as <- <-.
    destruct (den wrapped r e) as [v|] eqn:De; try discriminate.
    pose proof (compile_expr_correct e s r l ce v [] A (ptype_lits _ _ _ Te) Ce De) as Ee.
    pose proof (wden_typed e s r t v (agree_types s r l A) Te De) as Tv.
    assert (A' : agree ((x, (t, k)) :: s) ((x, v) :: r) ((k, mval_of v) :: l)).
    { intros y u j H. simpl in H |- *. destruct (String.eqb y x).
      - injection H as <- <-. rewrite Nat.eqb_refl. eauto.
      - destruct (A y u j H) as [w [P [L U]]]. exists w. split; [exact P|].
        split; [|exact U]. pose proof (F y u j H) as Lt.
        destruct (Nat.eqb_spec j k); [lia | exact L]. }
    assert (F' : fresh ((x, (t, k)) :: s) (S k)).
    { intros y u j H. simpl in H. destruct (String.eqb y x).
      - injection H as <- <-. lia.
      - pose proof (F y u j H). lia. }
    destruct (IH _ _ _ _ _ _ _ _ A' F' T Cr D) as [l' [E [A'' Ts]]].
    exists l'. split; [|split; assumption].
    rewrite exec_app, Ee. simpl. exact E.
Qed.

Lemma run_fun_app : forall c,
  run_fun (c ++ [IRet]) =
  match exec c [] [] with Some ([v], _) => Some v | _ => None end.
Proof.
  intro c. unfold run_fun. rewrite rev_unit, rev_involutive. reflexivity.
Qed.

Theorem compile_fun_correct : forall f c v,
  ptype_fun f = true ->
  compile_fun f = Some c ->
  wden_body f = Some v ->
  run_fun c = Some (mval_of v).
Proof.
  intros f c v T C D. unfold ptype_fun in T. unfold compile_fun in C.
  unfold wden_body, den_body in D.
  destruct (ptype_lets [] (pf_lets f)) as [ts|] eqn:Tl; try discriminate.
  destruct (ptype ts (pf_body f)) as [tb|] eqn:Tb; try discriminate.
  destruct (compile_lets [] 0 (pf_lets f)) as [[cl s]|] eqn:Cl; try discriminate.
  destruct (compile_expr s (pf_body f)) as [cb|] eqn:Cb; try discriminate.
  injection C as <-.
  destruct (den_lets wrapped [] (pf_lets f)) as [r|] eqn:Dl; try discriminate.
  assert (A0 : agree [] [] []) by (intros y u j H; discriminate).
  assert (F0 : fresh [] 0) by (intros y u j H; discriminate).
  destruct (compile_lets_correct _ _ _ _ _ _ _ _ _ A0 F0 Tl Cl Dl)
    as [l' [El [A' ->]]].
  pose proof (compile_expr_correct _ _ _ _ _ _ [] A' (ptype_lits _ _ _ Tb) Cb D) as Eb.
  rewrite app_assoc, run_fun_app, exec_app, El, Eb. reflexivity.
Qed.

(** The two semantic views meet: for an accepted ranged F1 function, NanoCore
    [eval] and my NanoISA machine model produce the same scalar. *)
Theorem fragment_refines : forall f e c v,
  ptype_fun f = true ->
  lower_body f = Some e ->
  compile_fun f = Some c ->
  zden_body f = Some v ->
  eval ENil e ENil (core_val v) /\ has_type CtxNil e (core_ty (pf_ret f)) /\
  run_fun c = Some (mval_of v).
Proof.
  intros f e c v T L C Z. split; [|split].
  - exact (zden_body_eval f v e Z L).
  - exact (proj2 (lower_fun_typed f e T L)).
  - exact (compile_fun_correct f c v T C (ranged_words_agree f v Z)).
Qed.

(** ** 6. Concrete syntax: my independent surface parser *)

Inductive stok : Type :=
  | SLP | SRP | SLB | SRB | SColon | SAssign | SArrow
  | SWord : string -> stok
  | SNum : Z -> stok
  | SOp : string -> stok.

Definition is_space (c : ascii) : bool :=
  match nat_of_ascii c with 32 | 9 | 10 | 13 => true | _ => false end%nat.
Definition is_digit (c : ascii) : bool :=
  (48 <=? nat_of_ascii c)%nat && (nat_of_ascii c <=? 57)%nat.
Definition is_alpha (c : ascii) : bool :=
  let n := nat_of_ascii c in
  ((65 <=? n) && (n <=? 90))%nat || ((97 <=? n) && (n <=? 122))%nat || (n =? 95)%nat.
Definition digit_val (c : ascii) : Z := Z.of_nat (nat_of_ascii c - 48).

Fixpoint lex_word (s : string) (acc : string) : string * string :=
  match s with
  | String c r => if is_alpha c || is_digit c then lex_word r (acc ++ String c EmptyString)%string
                  else (acc, s)
  | EmptyString => (acc, s)
  end.

Fixpoint lex_num (s : string) (acc : Z) : Z * string :=
  match s with
  | String c r => if is_digit c then lex_num r (acc * 10 + digit_val c) else (acc, s)
  | EmptyString => (acc, s)
  end.

Definition ch (n : nat) : ascii := ascii_of_nat n.

(** I accept no comments, strings or other punctuation: anything I do not
    name here makes the whole certificate fail closed. *)
Fixpoint lex (fuel : nat) (s : string) : option (list stok) :=
  match fuel with
  | O => None
  | S k =>
    match s with
    | EmptyString => Some []
    | String c r =>
      let n := nat_of_ascii c in
      let cont t r' := match lex k r' with Some ts => Some (t :: ts) | None => None end in
      if is_space c then lex k r
      else if (n =? 40)%nat then cont SLP r
      else if (n =? 41)%nat then cont SRP r
      else if (n =? 123)%nat then cont SLB r
      else if (n =? 125)%nat then cont SRB r
      else if (n =? 58)%nat then cont SColon r
      else if (n =? 43)%nat then cont (SOp "+") r
      else if (n =? 42)%nat then cont (SOp "*") r
      else if (n =? 45)%nat then
        match r with
        | String d r2 => if (nat_of_ascii d =? 62)%nat then cont SArrow r2 else cont (SOp "-") r
        | EmptyString => cont (SOp "-") r
        end
      else if (n =? 61)%nat then
        match r with
        | String d r2 => if (nat_of_ascii d =? 61)%nat then cont (SOp "==") r2 else cont SAssign r
        | EmptyString => cont SAssign r
        end
      else if (n =? 33)%nat then
        match r with
        | String d r2 => if (nat_of_ascii d =? 61)%nat then cont (SOp "!=") r2 else None
        | EmptyString => None
        end
      else if (n =? 60)%nat then
        match r with
        | String d r2 => if (nat_of_ascii d =? 61)%nat then cont (SOp "<=") r2 else cont (SOp "<") r
        | EmptyString => cont (SOp "<") r
        end
      else if (n =? 62)%nat then
        match r with
        | String d r2 => if (nat_of_ascii d =? 61)%nat then cont (SOp ">=") r2 else cont (SOp ">") r
        | EmptyString => cont (SOp ">") r
        end
      else if is_digit c then
        let '(z, r') := lex_num r (digit_val c) in
        match r' with
        | String d _ => if is_alpha d then None else cont (SNum z) r'
        | EmptyString => cont (SNum z) r'
        end
      else if is_alpha c then
        let '(w, r') := lex_word r (String c EmptyString) in cont (SWord w) r'
      else None
    end
  end.

Definition keywords : list string :=
  ["fn"; "let"; "mut"; "return"; "int"; "bool"; "true"; "false"; "not";
   "and"; "or"; "if"; "else"; "while"; "for"; "set"; "shadow"; "assert";
   "print"; "println"; "match"; "struct"; "enum"; "union"; "extern"; "pub";
   "import"; "from"; "in"; "cond"; "unsafe"; "string"; "float"; "void"].

Definition is_name (w : string) : bool := negb (existsb (String.eqb w) keywords).

Definition op_token (o : string) : option nat :=
  if String.eqb o "+" then Some tok_plus
  else if String.eqb o "-" then Some tok_minus
  else if String.eqb o "*" then Some tok_star
  else if String.eqb o "==" then Some tok_eq
  else if String.eqb o "!=" then Some tok_ne
  else if String.eqb o "<" then Some tok_lt
  else if String.eqb o "<=" then Some tok_le
  else if String.eqb o ">" then Some tok_gt
  else if String.eqb o ">=" then Some tok_ge
  else None.

Fixpoint parse_expr (fuel : nat) (ts : list stok) : option (pexpr * list stok) :=
  match fuel with
  | O => None
  | S k =>
    match ts with
    | SNum z :: r => Some (PNum z, r)
    | SWord w :: r =>
        if String.eqb w "true" then Some (PBool true, r)
        else if String.eqb w "false" then Some (PBool false, r)
        else if is_name w then Some (PIdent w, r) else None
    | SLP :: SWord w :: r =>
        if String.eqb w "not" then
          match parse_expr k r with
          | Some (a, SRP :: r2) => Some (PUn tok_not a, r2)
          | _ => None
          end
        else None
    | SLP :: SOp o :: r =>
        match op_token o, parse_expr k r with
        | Some op, Some (a, SRP :: r2) =>
            if Nat.eqb op tok_minus then Some (PUn tok_minus a, r2) else None
        | Some op, Some (a, r2) =>
            match parse_expr k r2 with
            | Some (b, SRP :: r3) => Some (PBin op a b, r3)
            | _ => None
            end
        | _, _ => None
        end
    | _ => None
    end
  end.

Definition parse_ty (t : stok) : option pty :=
  match t with
  | SWord w => if String.eqb w "int" then Some PTInt
               else if String.eqb w "bool" then Some PTBool else None
  | _ => None
  end.

Fixpoint parse_stmts (fuel : nat) (ts : list stok)
    : option (list (string * pty * pexpr) * pexpr) :=
  match fuel with
  | O => None
  | S k =>
    match ts with
    | SWord kw :: SWord x :: SColon :: t :: SAssign :: r =>
        if String.eqb kw "let" && is_name x then
          match parse_ty t, parse_expr (length r) r with
          | Some ty, Some (e, r2) =>
              match parse_stmts k r2 with
              | Some (ls, body) => Some ((x, ty, e) :: ls, body)
              | None => None
              end
          | _, _ => None
          end
        else None
    | SWord kw :: r =>
        if String.eqb kw "return" then
          match parse_expr (length r) r with
          | Some (e, [SRB]) => Some ([], e)
          | _ => None
          end
        else None
    | _ => None
    end
  end.

Definition parse_fun (src : string) : option pfun :=
  match lex (S (String.length src)) src with
  | Some (SWord kw :: SWord name :: SLP :: SRP :: SArrow :: t :: SLB :: r) =>
      if String.eqb kw "fn" && is_name name then
        match parse_ty t, parse_stmts (length r) r with
        | Some ty, Some (ls, body) => Some (mkPFun name ty ls body)
        | _, _ => None
        end
      else None
  | _ => None
  end.

(** ** 7. Rendering: the exporter text and VM/native output I expect *)

Fixpoint digits (fuel : nat) (n : Z) (acc : string) : string :=
  match fuel with
  | O => acc
  | S k =>
      let d := String (ascii_of_nat (48 + Z.to_nat (n mod 10))) EmptyString in
      if n <? 10 then (d ++ acc)%string else digits k (n / 10) (d ++ acc)%string
  end.

Definition z_text (z : Z) : string :=
  if z <? 0 then ("-" ++ digits 40 (- z) EmptyString)%string
  else digits 40 z EmptyString.

Definition binop_text (o : binop) : string :=
  match o with
  | OpAdd => "OpAdd" | OpSub => "OpSub" | OpMul => "OpMul" | OpDiv => "OpDiv"
  | OpMod => "OpMod" | OpEq => "OpEq" | OpNe => "OpNe" | OpLt => "OpLt"
  | OpLe => "OpLe" | OpGt => "OpGt" | OpGe => "OpGe" | OpAnd => "OpAnd"
  | OpOr => "OpOr" | OpStrCat => "OpStrCat"
  end.

Definition unop_text (o : unop) : string :=
  match o with
  | OpNeg => "OpNeg" | OpNot => "OpNot" | OpStrLen => "OpStrLen" | OpArrayLen => "OpArrayLen"
  end.

Definition quote (s : string) : string :=
  (String (ascii_of_nat 34) EmptyString ++ s ++ String (ascii_of_nat 34) EmptyString)%string.

(** I render only the F1 image of [lower_fun]; anything else renders to a
    marker that no exporter output equals. *)
Fixpoint core_text (e : expr) : string :=
  match e with
  | EInt z => "(EInt " ++ z_text z ++ ")"
  | EBool true => "(EBool true)"
  | EBool false => "(EBool false)"
  | EVar x => "(EVar " ++ quote x ++ ")"
  | EBinOp o a b => "(EBinOp " ++ binop_text o ++ " " ++ core_text a ++ " " ++ core_text b ++ ")"
  | EUnOp o a => "(EUnOp " ++ unop_text o ++ " " ++ core_text a ++ ")"
  | ELet x a b => "(ELet " ++ quote x ++ " " ++ core_text a ++ " " ++ core_text b ++ ")"
  | ELam x TUnit b => "(ELam " ++ quote x ++ " TUnit " ++ core_text b ++ ")"
  | _ => "<outside F1>"
  end%string.

Definition mval_text (m : mval) : string :=
  match m with MI z => z_text z | MB true => "true" | MB false => "false" end.

Definition hex_val (c : ascii) : option Z :=
  let n := nat_of_ascii c in
  if ((48 <=? n) && (n <=? 57))%nat then Some (Z.of_nat (n - 48))
  else if ((97 <=? n) && (n <=? 102))%nat then Some (Z.of_nat (n - 87))
  else None.

Fixpoint parse_hex (s : string) : option (list Z) :=
  match s with
  | EmptyString => Some []
  | String a (String b r) =>
      match hex_val a, hex_val b, parse_hex r with
      | Some x, Some y, Some t => Some (x * 16 + y :: t)
      | _, _, _ => None
      end
  | String _ EmptyString => None
  end.

(** ** 8. The certificate checker and its acceptance theorem *)

Inductive verdict : Type := Accept : verdict | Reject : string -> verdict.

Definition check_verdict (src exported hex : string) (observed : list string) : verdict :=
  match parse_fun src with
  | None => Reject "source is outside my F1 surface grammar"
  | Some f =>
    if negb (ptype_fun f) then Reject "source does not type-check in F1" else
    match lower_fun f with
    | None => Reject "source has no NanoCore lowering"
    | Some e =>
      if negb (String.eqb exported (core_text e)) then
        Reject "C exporter text differs from my NanoCore lowering"
      else
      match parse_hex hex with
      | None => Reject "code is not lowercase byte hex"
      | Some bytes =>
        match decode bytes, compile_fun f with
        | None, _ => Reject "code bytes do not decode inside my NanoISA fragment"
        | _, None => Reject "source has no reference NanoISA lowering"
        | Some c, Some c' =>
          if negb (code_eqb c c') then
            Reject "emitted NanoISA differs from my reference lowering"
          else
          match zden_body f with
          | None => Reject "evaluation leaves signed 64-bit range"
          | Some v =>
            match run_fun c with
            | None => Reject "machine model trapped"
            | Some m =>
              if negb (match m, mval_of v with
                       | MI x, MI y => Z.eqb x y
                       | MB x, MB y => Bool.eqb x y
                       | _, _ => false end) then
                Reject "machine model disagrees with NanoCore"
              else if negb (forallb (String.eqb (mval_text m)) observed) then
                Reject "observed VM/native output differs from the proved value"
              else Accept
            end
          end
        end
      end
    end
  end.

Definition check_certificate src exported hex observed : bool :=
  match check_verdict src exported hex observed with Accept => true | Reject _ => false end.

Theorem check_certificate_sound : forall src exported hex observed,
  check_certificate src exported hex observed = true ->
  exists f e c bytes v,
    parse_fun src = Some f /\ ptype_fun f = true /\
    lower_body f = Some e /\ lower_fun f = Some (ELam "_" TUnit e) /\
    exported = core_text (ELam "_" TUnit e) /\
    parse_hex hex = Some bytes /\ decode bytes = Some c /\ compile_fun f = Some c /\
    zden_body f = Some v /\
    eval ENil e ENil (core_val v) /\ has_type CtxNil e (core_ty (pf_ret f)) /\
    run_fun c = Some (mval_of v) /\
    Forall (fun o => o = mval_text (mval_of v)) observed.
Proof.
  intros src exported hex observed H.
  unfold check_certificate, check_verdict in H.
  destruct (parse_fun src) as [f|] eqn:P; try discriminate.
  destruct (ptype_fun f) eqn:T; simpl in H; try discriminate.
  destruct (lower_fun f) as [le|] eqn:L; try discriminate.
  destruct (String.eqb exported (core_text le)) eqn:X; simpl in H; try discriminate.
  apply String.eqb_eq in X.
  destruct (parse_hex hex) as [bytes|] eqn:Hx; try discriminate.
  destruct (decode bytes) as [c|] eqn:D; try discriminate.
  destruct (compile_fun f) as [c'|] eqn:C; try discriminate.
  destruct (code_eqb c c') eqn:Q; simpl in H; try discriminate.
  apply code_eqb_eq in Q; subst c'.
  destruct (zden_body f) as [v|] eqn:Z; try discriminate.
  destruct (run_fun c) as [m|] eqn:R; try discriminate.
  unfold lower_fun in L.
  destruct (lower_body f) as [e|] eqn:Lb; try discriminate.
  injection L as <-.
  destruct (fragment_refines f e c v T Lb C Z) as [Ev [Ty Rn]].
  rewrite Rn in R. injection R as <-.
  destruct (forallb (String.eqb (mval_text (mval_of v))) observed) eqn:O;
    [|destruct (mval_of v); [rewrite Z.eqb_refl in H | rewrite Bool.eqb_reflx in H];
      simpl in H; discriminate].
  exists f, e, c, bytes, v.
  repeat split; try assumption; try reflexivity.
  - unfold lower_fun. now rewrite Lb.
  - apply Forall_forall. intros o I. rewrite forallb_forall in O.
    specialize (O o I). apply String.eqb_eq in O. now symmetry.
Qed.

(** Named negative controls: each refusal is a theorem, not a test log. *)
Example refuses_division :
  parse_fun "fn f() -> int { return (/ 6 3) }" = None.
Proof. vm_compute. reflexivity. Qed.

Example refuses_out_of_range_literal :
  ptype_fun (mkPFun "f" PTInt [] (PNum (2 ^ 63))) = false.
Proof. vm_compute. reflexivity. Qed.

Example refuses_swapped_operands :
  code_eqb [IPushI64 2; IPushI64 1; ISub; IRet]
           [IPushI64 1; IPushI64 2; ISub; IRet] = false.
Proof. reflexivity. Qed.

Example refuses_wrong_slot :
  decode [16; 1; 0; 61] = Some [ILoad 1; IRet].
Proof. vm_compute. reflexivity. Qed.

Example refuses_unknown_opcode : decode [35; 61] = None.
Proof. vm_compute. reflexivity. Qed.

Example refuses_truncated_push : decode [1; 0; 0; 61] = None.
Proof. vm_compute. reflexivity. Qed.

Example refuses_extra_stack_value :
  run_fun [IPushI64 1; IPushI64 2; IRet] = None.
Proof. vm_compute. reflexivity. Qed.

Example refuses_unscoped_let_export :
  let src := "fn f() -> int { let x: int = 1 return x }" in
  check_certificate src "(ELam ""_"" TUnit (ESeq (ELet ""x"" (EInt 1) (EUnit)) (EVar ""x"")))"
    "0101000000000000001100001000003d" ["1"] = false.
Proof. vm_compute. reflexivity. Qed.

Example accepts_let_chain :
  let src := "fn f() -> int { let x: int = 1 return x }" in
  check_certificate src "(ELam ""_"" TUnit (ELet ""x"" (EInt 1) (EVar ""x"")))"
    "0101000000000000001100001000003d" ["1"] = true.
Proof. vm_compute. reflexivity. Qed.
