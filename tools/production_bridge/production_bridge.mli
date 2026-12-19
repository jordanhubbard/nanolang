
val negb : bool -> bool

type nat =
| O
| S of nat

val option_map : ('a1 -> 'a2) -> 'a1 option -> 'a2 option

val length : 'a1 list -> nat

val app : 'a1 list -> 'a1 list -> 'a1 list

type comparison =
| Eq
| Lt
| Gt

val add : nat -> nat -> nat

val sub : nat -> nat -> nat

val eqb : bool -> bool -> bool

module Nat :
 sig
  val eqb : nat -> nat -> bool

  val leb : nat -> nat -> bool
 end

module Pos :
 sig
  val succ : Big_int_Z.big_int -> Big_int_Z.big_int

  val add : Big_int_Z.big_int -> Big_int_Z.big_int -> Big_int_Z.big_int

  val add_carry : Big_int_Z.big_int -> Big_int_Z.big_int -> Big_int_Z.big_int

  val pred_double : Big_int_Z.big_int -> Big_int_Z.big_int

  val mul : Big_int_Z.big_int -> Big_int_Z.big_int -> Big_int_Z.big_int

  val iter : ('a1 -> 'a1) -> 'a1 -> Big_int_Z.big_int -> 'a1

  val compare_cont :
    comparison -> Big_int_Z.big_int -> Big_int_Z.big_int -> comparison

  val compare : Big_int_Z.big_int -> Big_int_Z.big_int -> comparison

  val eqb : Big_int_Z.big_int -> Big_int_Z.big_int -> bool

  val iter_op : ('a1 -> 'a1 -> 'a1) -> Big_int_Z.big_int -> 'a1 -> 'a1

  val to_nat : Big_int_Z.big_int -> nat

  val of_succ_nat : nat -> Big_int_Z.big_int
 end

module N :
 sig
  val add : Big_int_Z.big_int -> Big_int_Z.big_int -> Big_int_Z.big_int

  val mul : Big_int_Z.big_int -> Big_int_Z.big_int -> Big_int_Z.big_int

  val to_nat : Big_int_Z.big_int -> nat

  val of_nat : nat -> Big_int_Z.big_int
 end

module Z :
 sig
  val double : Big_int_Z.big_int -> Big_int_Z.big_int

  val succ_double : Big_int_Z.big_int -> Big_int_Z.big_int

  val pred_double : Big_int_Z.big_int -> Big_int_Z.big_int

  val pos_sub : Big_int_Z.big_int -> Big_int_Z.big_int -> Big_int_Z.big_int

  val add : Big_int_Z.big_int -> Big_int_Z.big_int -> Big_int_Z.big_int

  val opp : Big_int_Z.big_int -> Big_int_Z.big_int

  val sub : Big_int_Z.big_int -> Big_int_Z.big_int -> Big_int_Z.big_int

  val mul : Big_int_Z.big_int -> Big_int_Z.big_int -> Big_int_Z.big_int

  val pow_pos : Big_int_Z.big_int -> Big_int_Z.big_int -> Big_int_Z.big_int

  val pow : Big_int_Z.big_int -> Big_int_Z.big_int -> Big_int_Z.big_int

  val compare : Big_int_Z.big_int -> Big_int_Z.big_int -> comparison

  val leb : Big_int_Z.big_int -> Big_int_Z.big_int -> bool

  val ltb : Big_int_Z.big_int -> Big_int_Z.big_int -> bool

  val eqb : Big_int_Z.big_int -> Big_int_Z.big_int -> bool

  val to_nat : Big_int_Z.big_int -> nat

  val of_nat : nat -> Big_int_Z.big_int

  val pos_div_eucl :
    Big_int_Z.big_int -> Big_int_Z.big_int ->
    Big_int_Z.big_int * Big_int_Z.big_int

  val div_eucl :
    Big_int_Z.big_int -> Big_int_Z.big_int ->
    Big_int_Z.big_int * Big_int_Z.big_int

  val div : Big_int_Z.big_int -> Big_int_Z.big_int -> Big_int_Z.big_int

  val modulo : Big_int_Z.big_int -> Big_int_Z.big_int -> Big_int_Z.big_int
 end

val rev : 'a1 list -> 'a1 list

val map : ('a1 -> 'a2) -> 'a1 list -> 'a2 list

val existsb : ('a1 -> bool) -> 'a1 list -> bool

val forallb : ('a1 -> bool) -> 'a1 list -> bool

val zero : char

val one : char

val shift : bool -> char -> char

val ascii_of_pos : Big_int_Z.big_int -> char

val ascii_of_N : Big_int_Z.big_int -> char

val ascii_of_nat : nat -> char

val n_of_digits : bool list -> Big_int_Z.big_int

val n_of_ascii : char -> Big_int_Z.big_int

val nat_of_ascii : char -> nat

val eqb0 : char list -> char list -> bool

val append : char list -> char list -> char list

val length0 : char list -> nat

type ty =
| TInt
| TBool
| TString
| TUnit
| TArrow of ty * ty
| TArray of ty
| TRecord of (char list * ty) list
| TVariant of (char list * ty) list
| TTuple of ty list

type binop =
| OpAdd
| OpSub
| OpMul
| OpDiv
| OpMod
| OpEq
| OpNe
| OpLt
| OpLe
| OpGt
| OpGe
| OpAnd
| OpOr
| OpStrCat

type unop =
| OpNeg
| OpNot
| OpStrLen
| OpArrayLen

type expr =
| EInt of Big_int_Z.big_int
| EBool of bool
| EString of char list
| EUnit
| EVar of char list
| EBinOp of binop * expr * expr
| EUnOp of unop * expr
| EIf of expr * expr * expr
| ELet of char list * expr * expr
| ESet of char list * expr
| ESeq of expr * expr
| EWhile of expr * expr
| ELam of char list * ty * expr
| EApp of expr * expr
| EFix of char list * char list * ty * ty * expr
| EArray of expr list
| EIndex of expr * expr
| EArraySet of expr * expr * expr
| EArrayPush of expr * expr
| ERecord of (char list * expr) list
| EField of expr * char list
| ESetField of char list * char list * expr
| EConstruct of char list * expr * ty
| EMatch of expr * ((char list * char list) * expr) list
| EStrIndex of expr * expr
| ETuple of expr list
| ETupleIndex of expr * nat

val tok_plus : nat

val tok_minus : nat

val tok_star : nat

val tok_eq : nat

val tok_ne : nat

val tok_lt : nat

val tok_le : nat

val tok_gt : nat

val tok_ge : nat

val tok_not : nat

val token_table : (char list * nat) list

type pty =
| PTInt
| PTBool

val pty_eqb : pty -> pty -> bool

type pexpr =
| PNum of Big_int_Z.big_int
| PBool of bool
| PIdent of char list
| PBin of nat * pexpr * pexpr
| PUn of nat * pexpr

type pfun = { pf_name : char list; pf_ret : pty;
              pf_lets : ((char list * pty) * pexpr) list; pf_body : pexpr }

val i64_min : Big_int_Z.big_int

val i64_max : Big_int_Z.big_int

val in_i64 : Big_int_Z.big_int -> bool

type tscope = (char list * pty) list

val tlookup : char list -> tscope -> pty option

val arith_tok : nat -> bool

val order_tok : nat -> bool

val equal_tok : nat -> bool

val ptype : tscope -> pexpr -> pty option

val ptype_lets : tscope -> ((char list * pty) * pexpr) list -> tscope option

val ptype_fun : pfun -> bool

val tok_binop : nat -> binop option

val tok_unop : nat -> unop option

val lower_expr : pexpr -> expr option

val lower_lets : ((char list * pty) * pexpr) list -> expr -> expr option

val lower_body : pfun -> expr option

val lower_fun : pfun -> expr option

type pval =
| PVInt of Big_int_Z.big_int
| PVBool of bool

type penv = (char list * pval) list

val plookup : char list -> penv -> pval option

val apply_bin :
  (Big_int_Z.big_int -> Big_int_Z.big_int option) -> nat -> pval -> pval ->
  pval option

val apply_un :
  (Big_int_Z.big_int -> Big_int_Z.big_int option) -> nat -> pval -> pval
  option

val den :
  (Big_int_Z.big_int -> Big_int_Z.big_int option) -> penv -> pexpr -> pval
  option

val den_lets :
  (Big_int_Z.big_int -> Big_int_Z.big_int option) -> penv ->
  ((char list * pty) * pexpr) list -> penv option

val den_body :
  (Big_int_Z.big_int -> Big_int_Z.big_int option) -> pfun -> pval option

val ranged : Big_int_Z.big_int -> Big_int_Z.big_int option

val wrap : Big_int_Z.big_int -> Big_int_Z.big_int

val zden_body : pfun -> pval option

type instr =
| IPushI64 of Big_int_Z.big_int
| IPushBool of bool
| ILoad of nat
| IStore of nat
| IAdd
| ISub
| IMul
| INeg
| IEqI
| INeI
| ILtS
| ILeS
| IGtS
| IGeS
| IEq
| INe
| INot
| IRet

val instr_eqb : instr -> instr -> bool

val code_eqb : instr list -> instr list -> bool

val le_bytes : Big_int_Z.big_int list -> Big_int_Z.big_int

val is_byte : Big_int_Z.big_int -> bool

val signed64 : Big_int_Z.big_int -> Big_int_Z.big_int

val take :
  nat -> Big_int_Z.big_int list -> (Big_int_Z.big_int
  list * Big_int_Z.big_int list) option

val decode_one :
  Big_int_Z.big_int -> Big_int_Z.big_int list -> (instr * Big_int_Z.big_int
  list) option

val decode_fuel : nat -> Big_int_Z.big_int list -> instr list option

val decode : Big_int_Z.big_int list -> instr list option

type mval =
| MI of Big_int_Z.big_int
| MB of bool

val mval_of : pval -> mval

type locals = (nat * mval) list

val slot_lookup : nat -> locals -> mval option

val step : instr -> mval list -> locals -> (mval list * locals) option

val exec : instr list -> mval list -> locals -> (mval list * locals) option

val run_fun : instr list -> mval option

type sscope = (char list * (pty * nat)) list

val slookup : char list -> sscope -> (pty * nat) option

val sscope_types : sscope -> tscope

val bin_instr : nat -> pty -> instr option

val compile_expr : sscope -> pexpr -> instr list option

val compile_lets :
  sscope -> nat -> ((char list * pty) * pexpr) list -> (instr list * sscope)
  option

val compile_fun : pfun -> instr list option

type stok =
| SLP
| SRP
| SLB
| SRB
| SColon
| SAssign
| SArrow
| SWord of char list
| SNum of Big_int_Z.big_int
| SOp of char list

val is_space : char -> bool

val is_digit : char -> bool

val is_alpha : char -> bool

val digit_val : char -> Big_int_Z.big_int

val lex_word : char list -> char list -> char list * char list

val lex_num : char list -> Big_int_Z.big_int -> Big_int_Z.big_int * char list

val lex : nat -> char list -> stok list option

val keywords : char list list

val is_name : char list -> bool

val op_token : char list -> nat option

val parse_expr : nat -> stok list -> (pexpr * stok list) option

val parse_ty : stok -> pty option

val parse_stmts :
  nat -> stok list -> (((char list * pty) * pexpr) list * pexpr) option

val parse_fun : char list -> pfun option

val digits : nat -> Big_int_Z.big_int -> char list -> char list

val z_text : Big_int_Z.big_int -> char list

val binop_text : binop -> char list

val unop_text : unop -> char list

val quote : char list -> char list

val core_text : expr -> char list

val mval_text : mval -> char list

val hex_val : char -> Big_int_Z.big_int option

val parse_hex : char list -> Big_int_Z.big_int list option

type verdict =
| Accept
| Reject of char list

val check_verdict :
  char list -> char list -> char list -> char list list -> verdict
