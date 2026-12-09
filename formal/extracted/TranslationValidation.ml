open BinInt
open Bool
open EvalFn
open String
open Syntax

(** val scalar_equal : coq_val -> coq_val -> bool **)

let scalar_equal left right =
  match left with
  | VInt x -> (match right with
               | VInt y -> Z.eqb x y
               | _ -> false)
  | VBool x -> (match right with
                | VBool y -> Bool.eqb x y
                | _ -> false)
  | VString x -> (match right with
                  | VString y -> eqb x y
                  | _ -> false)
  | VUnit -> (match right with
              | VUnit -> true
              | _ -> false)
  | _ -> false

(** val same_closed_scalar_result :
    (env * coq_val) option -> (env * coq_val) option -> bool **)

let same_closed_scalar_result before after =
  match before with
  | Some p ->
    let e,left_value = p in
    (match e with
     | ENil ->
       (match after with
        | Some p0 ->
          let e0,right_value = p0 in
          (match e0 with
           | ENil -> scalar_equal left_value right_value
           | ECons (_, _, _) -> false)
        | None -> false)
     | ECons (_, _, _) -> false)
  | None -> false

(** val check_scalar_equiv : int -> expr -> expr -> bool **)

let check_scalar_equiv fuel before after =
  same_closed_scalar_result (eval_fn fuel ENil before)
    (eval_fn fuel ENil after)
