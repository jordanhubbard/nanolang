
(** val negb : bool -> bool **)

let negb = function
| true -> false
| false -> true

type nat =
| O
| S of nat

(** val option_map : ('a1 -> 'a2) -> 'a1 option -> 'a2 option **)

let option_map f = function
| Some a -> Some (f a)
| None -> None

(** val length : 'a1 list -> nat **)

let rec length = function
| [] -> O
| _::l' -> S (length l')

(** val app : 'a1 list -> 'a1 list -> 'a1 list **)

let rec app l m =
  match l with
  | [] -> m
  | a::l1 -> a::(app l1 m)

type comparison =
| Eq
| Lt
| Gt

module Coq__1 = struct
 (** val add : nat -> nat -> nat **)

 let rec add n0 m =
   match n0 with
   | O -> m
   | S p -> S (add p m)
end
include Coq__1

(** val sub : nat -> nat -> nat **)

let rec sub n0 m =
  match n0 with
  | O -> n0
  | S k -> (match m with
            | O -> n0
            | S l -> sub k l)

(** val eqb : bool -> bool -> bool **)

let eqb b1 b2 =
  if b1 then b2 else if b2 then false else true

module Nat =
 struct
  (** val eqb : nat -> nat -> bool **)

  let rec eqb n0 m =
    match n0 with
    | O -> (match m with
            | O -> true
            | S _ -> false)
    | S n' -> (match m with
               | O -> false
               | S m' -> eqb n' m')

  (** val leb : nat -> nat -> bool **)

  let rec leb n0 m =
    match n0 with
    | O -> true
    | S n' -> (match m with
               | O -> false
               | S m' -> leb n' m')
 end

module Pos =
 struct
  (** val succ : Big_int_Z.big_int -> Big_int_Z.big_int **)

  let rec succ = Big_int_Z.succ_big_int

  (** val add :
      Big_int_Z.big_int -> Big_int_Z.big_int -> Big_int_Z.big_int **)

  let rec add = Big_int_Z.add_big_int

  (** val add_carry :
      Big_int_Z.big_int -> Big_int_Z.big_int -> Big_int_Z.big_int **)

  and add_carry x y =
    (fun f2p1 f2p f1 p ->
  if Big_int_Z.le_big_int p Big_int_Z.unit_big_int then f1 () else
  let (q,r) = Big_int_Z.quomod_big_int p (Big_int_Z.big_int_of_int 2) in
  if Big_int_Z.eq_big_int r Big_int_Z.zero_big_int then f2p q else f2p1 q)
      (fun p ->
      (fun f2p1 f2p f1 p ->
  if Big_int_Z.le_big_int p Big_int_Z.unit_big_int then f1 () else
  let (q,r) = Big_int_Z.quomod_big_int p (Big_int_Z.big_int_of_int 2) in
  if Big_int_Z.eq_big_int r Big_int_Z.zero_big_int then f2p q else f2p1 q)
        (fun q ->
        (fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
        (add_carry p q))
        (fun q -> Big_int_Z.mult_int_big_int 2 (add_carry p q))
        (fun _ ->
        (fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
        (succ p))
        y)
      (fun p ->
      (fun f2p1 f2p f1 p ->
  if Big_int_Z.le_big_int p Big_int_Z.unit_big_int then f1 () else
  let (q,r) = Big_int_Z.quomod_big_int p (Big_int_Z.big_int_of_int 2) in
  if Big_int_Z.eq_big_int r Big_int_Z.zero_big_int then f2p q else f2p1 q)
        (fun q -> Big_int_Z.mult_int_big_int 2 (add_carry p q))
        (fun q ->
        (fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
        (add p q))
        (fun _ -> Big_int_Z.mult_int_big_int 2 (succ p))
        y)
      (fun _ ->
      (fun f2p1 f2p f1 p ->
  if Big_int_Z.le_big_int p Big_int_Z.unit_big_int then f1 () else
  let (q,r) = Big_int_Z.quomod_big_int p (Big_int_Z.big_int_of_int 2) in
  if Big_int_Z.eq_big_int r Big_int_Z.zero_big_int then f2p q else f2p1 q)
        (fun q ->
        (fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
        (succ q))
        (fun q -> Big_int_Z.mult_int_big_int 2 (succ q))
        (fun _ ->
        (fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
        Big_int_Z.unit_big_int)
        y)
      x

  (** val pred_double : Big_int_Z.big_int -> Big_int_Z.big_int **)

  let rec pred_double x =
    (fun f2p1 f2p f1 p ->
  if Big_int_Z.le_big_int p Big_int_Z.unit_big_int then f1 () else
  let (q,r) = Big_int_Z.quomod_big_int p (Big_int_Z.big_int_of_int 2) in
  if Big_int_Z.eq_big_int r Big_int_Z.zero_big_int then f2p q else f2p1 q)
      (fun p ->
      (fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
      (Big_int_Z.mult_int_big_int 2 p))
      (fun p ->
      (fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
      (pred_double p))
      (fun _ -> Big_int_Z.unit_big_int)
      x

  (** val mul :
      Big_int_Z.big_int -> Big_int_Z.big_int -> Big_int_Z.big_int **)

  let rec mul = Big_int_Z.mult_big_int

  (** val iter : ('a1 -> 'a1) -> 'a1 -> Big_int_Z.big_int -> 'a1 **)

  let rec iter f x n0 =
    (fun f2p1 f2p f1 p ->
  if Big_int_Z.le_big_int p Big_int_Z.unit_big_int then f1 () else
  let (q,r) = Big_int_Z.quomod_big_int p (Big_int_Z.big_int_of_int 2) in
  if Big_int_Z.eq_big_int r Big_int_Z.zero_big_int then f2p q else f2p1 q)
      (fun n' -> f (iter f (iter f x n') n'))
      (fun n' -> iter f (iter f x n') n')
      (fun _ -> f x)
      n0

  (** val compare_cont :
      comparison -> Big_int_Z.big_int -> Big_int_Z.big_int -> comparison **)

  let rec compare_cont = (fun c x y -> let s = Big_int_Z.compare_big_int x y in
  if s = 0 then c else if s < 0 then Lt else Gt)

  (** val compare : Big_int_Z.big_int -> Big_int_Z.big_int -> comparison **)

  let compare = (fun x y -> let s = Big_int_Z.compare_big_int x y in
  if s = 0 then Eq else if s < 0 then Lt else Gt)

  (** val eqb : Big_int_Z.big_int -> Big_int_Z.big_int -> bool **)

  let rec eqb p q =
    (fun f2p1 f2p f1 p ->
  if Big_int_Z.le_big_int p Big_int_Z.unit_big_int then f1 () else
  let (q,r) = Big_int_Z.quomod_big_int p (Big_int_Z.big_int_of_int 2) in
  if Big_int_Z.eq_big_int r Big_int_Z.zero_big_int then f2p q else f2p1 q)
      (fun p0 ->
      (fun f2p1 f2p f1 p ->
  if Big_int_Z.le_big_int p Big_int_Z.unit_big_int then f1 () else
  let (q,r) = Big_int_Z.quomod_big_int p (Big_int_Z.big_int_of_int 2) in
  if Big_int_Z.eq_big_int r Big_int_Z.zero_big_int then f2p q else f2p1 q)
        (fun q0 -> eqb p0 q0)
        (fun _ -> false)
        (fun _ -> false)
        q)
      (fun p0 ->
      (fun f2p1 f2p f1 p ->
  if Big_int_Z.le_big_int p Big_int_Z.unit_big_int then f1 () else
  let (q,r) = Big_int_Z.quomod_big_int p (Big_int_Z.big_int_of_int 2) in
  if Big_int_Z.eq_big_int r Big_int_Z.zero_big_int then f2p q else f2p1 q)
        (fun _ -> false)
        (fun q0 -> eqb p0 q0)
        (fun _ -> false)
        q)
      (fun _ ->
      (fun f2p1 f2p f1 p ->
  if Big_int_Z.le_big_int p Big_int_Z.unit_big_int then f1 () else
  let (q,r) = Big_int_Z.quomod_big_int p (Big_int_Z.big_int_of_int 2) in
  if Big_int_Z.eq_big_int r Big_int_Z.zero_big_int then f2p q else f2p1 q)
        (fun _ -> false)
        (fun _ -> false)
        (fun _ -> true)
        q)
      p

  (** val iter_op : ('a1 -> 'a1 -> 'a1) -> Big_int_Z.big_int -> 'a1 -> 'a1 **)

  let rec iter_op op p a =
    (fun f2p1 f2p f1 p ->
  if Big_int_Z.le_big_int p Big_int_Z.unit_big_int then f1 () else
  let (q,r) = Big_int_Z.quomod_big_int p (Big_int_Z.big_int_of_int 2) in
  if Big_int_Z.eq_big_int r Big_int_Z.zero_big_int then f2p q else f2p1 q)
      (fun p0 -> op a (iter_op op p0 (op a a)))
      (fun p0 -> iter_op op p0 (op a a))
      (fun _ -> a)
      p

  (** val to_nat : Big_int_Z.big_int -> nat **)

  let to_nat x =
    iter_op Coq__1.add x (S O)

  (** val of_succ_nat : nat -> Big_int_Z.big_int **)

  let rec of_succ_nat = function
  | O -> Big_int_Z.unit_big_int
  | S x -> succ (of_succ_nat x)
 end

module N =
 struct
  (** val add :
      Big_int_Z.big_int -> Big_int_Z.big_int -> Big_int_Z.big_int **)

  let add = Big_int_Z.add_big_int

  (** val mul :
      Big_int_Z.big_int -> Big_int_Z.big_int -> Big_int_Z.big_int **)

  let mul = Big_int_Z.mult_big_int

  (** val to_nat : Big_int_Z.big_int -> nat **)

  let to_nat a =
    (fun fO fp n -> if Big_int_Z.sign_big_int n <= 0 then fO () else fp n)
      (fun _ -> O)
      (fun p -> Pos.to_nat p)
      a

  (** val of_nat : nat -> Big_int_Z.big_int **)

  let of_nat = function
  | O -> Big_int_Z.zero_big_int
  | S n' -> (Pos.of_succ_nat n')
 end

module Z =
 struct
  (** val double : Big_int_Z.big_int -> Big_int_Z.big_int **)

  let double x =
    (fun fO fp fn z -> let s = Big_int_Z.sign_big_int z in
  if s = 0 then fO () else if s > 0 then fp z
  else fn (Big_int_Z.minus_big_int z))
      (fun _ -> Big_int_Z.zero_big_int)
      (fun p -> (Big_int_Z.mult_int_big_int 2 p))
      (fun p -> Big_int_Z.minus_big_int (Big_int_Z.mult_int_big_int 2 p))
      x

  (** val succ_double : Big_int_Z.big_int -> Big_int_Z.big_int **)

  let succ_double x =
    (fun fO fp fn z -> let s = Big_int_Z.sign_big_int z in
  if s = 0 then fO () else if s > 0 then fp z
  else fn (Big_int_Z.minus_big_int z))
      (fun _ -> Big_int_Z.unit_big_int)
      (fun p ->
      ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
      p))
      (fun p -> Big_int_Z.minus_big_int (Pos.pred_double p))
      x

  (** val pred_double : Big_int_Z.big_int -> Big_int_Z.big_int **)

  let pred_double x =
    (fun fO fp fn z -> let s = Big_int_Z.sign_big_int z in
  if s = 0 then fO () else if s > 0 then fp z
  else fn (Big_int_Z.minus_big_int z))
      (fun _ -> Big_int_Z.minus_big_int Big_int_Z.unit_big_int)
      (fun p -> (Pos.pred_double p))
      (fun p -> Big_int_Z.minus_big_int
      ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x)) p))
      x

  (** val pos_sub :
      Big_int_Z.big_int -> Big_int_Z.big_int -> Big_int_Z.big_int **)

  let rec pos_sub x y =
    (fun f2p1 f2p f1 p ->
  if Big_int_Z.le_big_int p Big_int_Z.unit_big_int then f1 () else
  let (q,r) = Big_int_Z.quomod_big_int p (Big_int_Z.big_int_of_int 2) in
  if Big_int_Z.eq_big_int r Big_int_Z.zero_big_int then f2p q else f2p1 q)
      (fun p ->
      (fun f2p1 f2p f1 p ->
  if Big_int_Z.le_big_int p Big_int_Z.unit_big_int then f1 () else
  let (q,r) = Big_int_Z.quomod_big_int p (Big_int_Z.big_int_of_int 2) in
  if Big_int_Z.eq_big_int r Big_int_Z.zero_big_int then f2p q else f2p1 q)
        (fun q -> double (pos_sub p q))
        (fun q -> succ_double (pos_sub p q))
        (fun _ -> (Big_int_Z.mult_int_big_int 2 p))
        y)
      (fun p ->
      (fun f2p1 f2p f1 p ->
  if Big_int_Z.le_big_int p Big_int_Z.unit_big_int then f1 () else
  let (q,r) = Big_int_Z.quomod_big_int p (Big_int_Z.big_int_of_int 2) in
  if Big_int_Z.eq_big_int r Big_int_Z.zero_big_int then f2p q else f2p1 q)
        (fun q -> pred_double (pos_sub p q))
        (fun q -> double (pos_sub p q))
        (fun _ -> (Pos.pred_double p))
        y)
      (fun _ ->
      (fun f2p1 f2p f1 p ->
  if Big_int_Z.le_big_int p Big_int_Z.unit_big_int then f1 () else
  let (q,r) = Big_int_Z.quomod_big_int p (Big_int_Z.big_int_of_int 2) in
  if Big_int_Z.eq_big_int r Big_int_Z.zero_big_int then f2p q else f2p1 q)
        (fun q -> Big_int_Z.minus_big_int (Big_int_Z.mult_int_big_int 2
        q))
        (fun q -> Big_int_Z.minus_big_int (Pos.pred_double q))
        (fun _ -> Big_int_Z.zero_big_int)
        y)
      x

  (** val add :
      Big_int_Z.big_int -> Big_int_Z.big_int -> Big_int_Z.big_int **)

  let add = Big_int_Z.add_big_int

  (** val opp : Big_int_Z.big_int -> Big_int_Z.big_int **)

  let opp = Big_int_Z.minus_big_int

  (** val sub :
      Big_int_Z.big_int -> Big_int_Z.big_int -> Big_int_Z.big_int **)

  let sub = Big_int_Z.sub_big_int

  (** val mul :
      Big_int_Z.big_int -> Big_int_Z.big_int -> Big_int_Z.big_int **)

  let mul = Big_int_Z.mult_big_int

  (** val pow_pos :
      Big_int_Z.big_int -> Big_int_Z.big_int -> Big_int_Z.big_int **)

  let pow_pos z0 =
    Pos.iter (mul z0) Big_int_Z.unit_big_int

  (** val pow :
      Big_int_Z.big_int -> Big_int_Z.big_int -> Big_int_Z.big_int **)

  let pow x y =
    (fun fO fp fn z -> let s = Big_int_Z.sign_big_int z in
  if s = 0 then fO () else if s > 0 then fp z
  else fn (Big_int_Z.minus_big_int z))
      (fun _ -> Big_int_Z.unit_big_int)
      (fun p -> pow_pos x p)
      (fun _ -> Big_int_Z.zero_big_int)
      y

  (** val compare : Big_int_Z.big_int -> Big_int_Z.big_int -> comparison **)

  let compare = (fun x y -> let s = Big_int_Z.compare_big_int x y in
  if s = 0 then Eq else if s < 0 then Lt else Gt)

  (** val leb : Big_int_Z.big_int -> Big_int_Z.big_int -> bool **)

  let leb x y =
    match compare x y with
    | Gt -> false
    | _ -> true

  (** val ltb : Big_int_Z.big_int -> Big_int_Z.big_int -> bool **)

  let ltb x y =
    match compare x y with
    | Lt -> true
    | _ -> false

  (** val eqb : Big_int_Z.big_int -> Big_int_Z.big_int -> bool **)

  let eqb = Big_int_Z.eq_big_int

  (** val to_nat : Big_int_Z.big_int -> nat **)

  let to_nat z0 =
    (fun fO fp fn z -> let s = Big_int_Z.sign_big_int z in
  if s = 0 then fO () else if s > 0 then fp z
  else fn (Big_int_Z.minus_big_int z))
      (fun _ -> O)
      (fun p -> Pos.to_nat p)
      (fun _ -> O)
      z0

  (** val of_nat : nat -> Big_int_Z.big_int **)

  let of_nat = function
  | O -> Big_int_Z.zero_big_int
  | S n1 -> (Pos.of_succ_nat n1)

  (** val pos_div_eucl :
      Big_int_Z.big_int -> Big_int_Z.big_int ->
      Big_int_Z.big_int * Big_int_Z.big_int **)

  let rec pos_div_eucl a b =
    (fun f2p1 f2p f1 p ->
  if Big_int_Z.le_big_int p Big_int_Z.unit_big_int then f1 () else
  let (q,r) = Big_int_Z.quomod_big_int p (Big_int_Z.big_int_of_int 2) in
  if Big_int_Z.eq_big_int r Big_int_Z.zero_big_int then f2p q else f2p1 q)
      (fun a' ->
      let q,r = pos_div_eucl a' b in
      let r' =
        add (mul (Big_int_Z.mult_int_big_int 2 Big_int_Z.unit_big_int) r)
          Big_int_Z.unit_big_int
      in
      if ltb r' b
      then (mul (Big_int_Z.mult_int_big_int 2 Big_int_Z.unit_big_int) q),r'
      else (add (mul (Big_int_Z.mult_int_big_int 2 Big_int_Z.unit_big_int) q)
             Big_int_Z.unit_big_int),(sub r' b))
      (fun a' ->
      let q,r = pos_div_eucl a' b in
      let r' = mul (Big_int_Z.mult_int_big_int 2 Big_int_Z.unit_big_int) r in
      if ltb r' b
      then (mul (Big_int_Z.mult_int_big_int 2 Big_int_Z.unit_big_int) q),r'
      else (add (mul (Big_int_Z.mult_int_big_int 2 Big_int_Z.unit_big_int) q)
             Big_int_Z.unit_big_int),(sub r' b))
      (fun _ ->
      if leb (Big_int_Z.mult_int_big_int 2 Big_int_Z.unit_big_int) b
      then Big_int_Z.zero_big_int,Big_int_Z.unit_big_int
      else Big_int_Z.unit_big_int,Big_int_Z.zero_big_int)
      a

  (** val div_eucl :
      Big_int_Z.big_int -> Big_int_Z.big_int ->
      Big_int_Z.big_int * Big_int_Z.big_int **)

  let div_eucl = Big_int_Z.(fun x y ->
  match sign_big_int y with
  | 0 -> (zero_big_int, x)
  | 1 -> quomod_big_int x y
  | _ -> let (q, r) = quomod_big_int (add_int_big_int (-1) x) y in
          (add_int_big_int (-1) q, add_big_int (add_int_big_int 1 y) r))

  (** val div :
      Big_int_Z.big_int -> Big_int_Z.big_int -> Big_int_Z.big_int **)

  let div = Big_int_Z.(fun x y ->
  match sign_big_int y with
  | 0 -> zero_big_int
  | 1 -> div_big_int x y
  | _ -> add_int_big_int (-1) (div_big_int (add_int_big_int (-1) x) y))

  (** val modulo :
      Big_int_Z.big_int -> Big_int_Z.big_int -> Big_int_Z.big_int **)

  let modulo = Big_int_Z.(fun x y ->
  match sign_big_int y with
  | 0 -> x
  | 1 -> mod_big_int x y
  | _ -> add_big_int y (add_int_big_int 1 (mod_big_int (add_int_big_int (-1) x) y)))
 end

(** val rev : 'a1 list -> 'a1 list **)

let rec rev = function
| [] -> []
| x::l' -> app (rev l') (x::[])

(** val map : ('a1 -> 'a2) -> 'a1 list -> 'a2 list **)

let rec map f = function
| [] -> []
| a::t -> (f a)::(map f t)

(** val existsb : ('a1 -> bool) -> 'a1 list -> bool **)

let rec existsb f = function
| [] -> false
| a::l0 -> (||) (f a) (existsb f l0)

(** val forallb : ('a1 -> bool) -> 'a1 list -> bool **)

let rec forallb f = function
| [] -> true
| a::l0 -> (&&) (f a) (forallb f l0)

(** val zero : char **)

let zero = '\000'

(** val one : char **)

let one = '\001'

(** val shift : bool -> char -> char **)

let shift = fun b c -> Char.chr (((Char.code c) lsl 1) land 255 + if b then 1 else 0)

(** val ascii_of_pos : Big_int_Z.big_int -> char **)

let ascii_of_pos =
  let rec loop n0 p =
    match n0 with
    | O -> zero
    | S n' ->
      ((fun f2p1 f2p f1 p ->
  if Big_int_Z.le_big_int p Big_int_Z.unit_big_int then f1 () else
  let (q,r) = Big_int_Z.quomod_big_int p (Big_int_Z.big_int_of_int 2) in
  if Big_int_Z.eq_big_int r Big_int_Z.zero_big_int then f2p q else f2p1 q)
         (fun p' -> shift true (loop n' p'))
         (fun p' -> shift false (loop n' p'))
         (fun _ -> one)
         p)
  in loop (S (S (S (S (S (S (S (S O))))))))

(** val ascii_of_N : Big_int_Z.big_int -> char **)

let ascii_of_N n0 =
  (fun fO fp n -> if Big_int_Z.sign_big_int n <= 0 then fO () else fp n)
    (fun _ -> zero)
    (fun p -> ascii_of_pos p)
    n0

(** val ascii_of_nat : nat -> char **)

let ascii_of_nat a =
  ascii_of_N (N.of_nat a)

(** val n_of_digits : bool list -> Big_int_Z.big_int **)

let rec n_of_digits = function
| [] -> Big_int_Z.zero_big_int
| b::l' ->
  N.add (if b then Big_int_Z.unit_big_int else Big_int_Z.zero_big_int)
    (N.mul (Big_int_Z.mult_int_big_int 2 Big_int_Z.unit_big_int)
      (n_of_digits l'))

(** val n_of_ascii : char -> Big_int_Z.big_int **)

let n_of_ascii a =
  (* If this appears, you're using Ascii internals. Please don't *)
 (fun f c ->
  let n = Char.code c in
  let h i = (n land (1 lsl i)) <> 0 in
  f (h 0) (h 1) (h 2) (h 3) (h 4) (h 5) (h 6) (h 7))
    (fun a0 a1 a2 a3 a4 a5 a6 a7 ->
    n_of_digits (a0::(a1::(a2::(a3::(a4::(a5::(a6::(a7::[])))))))))
    a

(** val nat_of_ascii : char -> nat **)

let nat_of_ascii a =
  N.to_nat (n_of_ascii a)

(** val eqb0 : char list -> char list -> bool **)

let rec eqb0 s1 s2 =
  match s1 with
  | [] -> (match s2 with
           | [] -> true
           | _::_ -> false)
  | c1::s1' ->
    (match s2 with
     | [] -> false
     | c2::s2' -> if (=) c1 c2 then eqb0 s1' s2' else false)

(** val append : char list -> char list -> char list **)

let rec append s1 s2 =
  match s1 with
  | [] -> s2
  | c::s1' -> c::(append s1' s2)

(** val length0 : char list -> nat **)

let rec length0 = function
| [] -> O
| _::s' -> S (length0 s')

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

(** val tok_plus : nat **)

let tok_plus =
  S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
    (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
    (S (S (S (S (S (S (S (S
    O))))))))))))))))))))))))))))))))))))))))))))))))))))))))

(** val tok_minus : nat **)

let tok_minus =
  S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
    (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
    (S (S (S (S (S (S (S (S (S
    O)))))))))))))))))))))))))))))))))))))))))))))))))))))))))

(** val tok_star : nat **)

let tok_star =
  S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
    (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
    (S (S (S (S (S (S (S (S (S (S
    O))))))))))))))))))))))))))))))))))))))))))))))))))))))))))

(** val tok_eq : nat **)

let tok_eq =
  S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
    (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
    (S (S (S (S (S (S (S (S (S (S (S (S (S
    O)))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))

(** val tok_ne : nat **)

let tok_ne =
  S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
    (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
    (S (S (S (S (S (S (S (S (S (S (S (S (S (S
    O))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))

(** val tok_lt : nat **)

let tok_lt =
  S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
    (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
    (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
    O)))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))

(** val tok_le : nat **)

let tok_le =
  S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
    (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
    (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
    O))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))

(** val tok_gt : nat **)

let tok_gt =
  S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
    (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
    (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
    O)))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))

(** val tok_ge : nat **)

let tok_ge =
  S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
    (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
    (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
    O))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))

(** val tok_not : nat **)

let tok_not =
  S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
    (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
    (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
    O)))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))

(** val token_table : (char list * nat) list **)

let token_table =
  (('T'::('O'::('K'::('E'::('N'::('_'::('P'::('L'::('U'::('S'::[])))))))))),tok_plus)::((('T'::('O'::('K'::('E'::('N'::('_'::('M'::('I'::('N'::('U'::('S'::[]))))))))))),tok_minus)::((('T'::('O'::('K'::('E'::('N'::('_'::('S'::('T'::('A'::('R'::[])))))))))),tok_star)::((('T'::('O'::('K'::('E'::('N'::('_'::('E'::('Q'::[])))))))),tok_eq)::((('T'::('O'::('K'::('E'::('N'::('_'::('N'::('E'::[])))))))),tok_ne)::((('T'::('O'::('K'::('E'::('N'::('_'::('L'::('T'::[])))))))),tok_lt)::((('T'::('O'::('K'::('E'::('N'::('_'::('L'::('E'::[])))))))),tok_le)::((('T'::('O'::('K'::('E'::('N'::('_'::('G'::('T'::[])))))))),tok_gt)::((('T'::('O'::('K'::('E'::('N'::('_'::('G'::('E'::[])))))))),tok_ge)::((('T'::('O'::('K'::('E'::('N'::('_'::('N'::('O'::('T'::[]))))))))),tok_not)::[])))))))))

type pty =
| PTInt
| PTBool

(** val pty_eqb : pty -> pty -> bool **)

let pty_eqb a b =
  match a with
  | PTInt -> (match b with
              | PTInt -> true
              | PTBool -> false)
  | PTBool -> (match b with
               | PTInt -> false
               | PTBool -> true)

type pexpr =
| PNum of Big_int_Z.big_int
| PBool of bool
| PIdent of char list
| PBin of nat * pexpr * pexpr
| PUn of nat * pexpr

type pfun = { pf_name : char list; pf_ret : pty;
              pf_lets : ((char list * pty) * pexpr) list; pf_body : pexpr }

(** val i64_min : Big_int_Z.big_int **)

let i64_min =
  Z.opp
    (Z.pow (Big_int_Z.mult_int_big_int 2 Big_int_Z.unit_big_int)
      ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
      ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
      ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
      ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
      ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
      Big_int_Z.unit_big_int))))))

(** val i64_max : Big_int_Z.big_int **)

let i64_max =
  Z.sub
    (Z.pow (Big_int_Z.mult_int_big_int 2 Big_int_Z.unit_big_int)
      ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
      ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
      ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
      ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
      ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
      Big_int_Z.unit_big_int)))))) Big_int_Z.unit_big_int

(** val in_i64 : Big_int_Z.big_int -> bool **)

let in_i64 z0 =
  (&&) (Z.leb i64_min z0) (Z.leb z0 i64_max)

type tscope = (char list * pty) list

(** val tlookup : char list -> tscope -> pty option **)

let rec tlookup x = function
| [] -> None
| p::r -> let y,t = p in if eqb0 x y then Some t else tlookup x r

(** val arith_tok : nat -> bool **)

let arith_tok op =
  (||) ((||) (Nat.eqb op tok_plus) (Nat.eqb op tok_minus))
    (Nat.eqb op tok_star)

(** val order_tok : nat -> bool **)

let order_tok op =
  (||)
    ((||) ((||) (Nat.eqb op tok_lt) (Nat.eqb op tok_le)) (Nat.eqb op tok_gt))
    (Nat.eqb op tok_ge)

(** val equal_tok : nat -> bool **)

let equal_tok op =
  (||) (Nat.eqb op tok_eq) (Nat.eqb op tok_ne)

(** val ptype : tscope -> pexpr -> pty option **)

let rec ptype s = function
| PNum z0 -> if in_i64 z0 then Some PTInt else None
| PBool _ -> Some PTBool
| PIdent x -> tlookup x s
| PBin (op, a, b) ->
  (match ptype s a with
   | Some p0 ->
     (match p0 with
      | PTInt ->
        (match ptype s b with
         | Some p1 ->
           (match p1 with
            | PTInt ->
              if arith_tok op
              then Some PTInt
              else if (||) (order_tok op) (equal_tok op)
                   then Some PTBool
                   else None
            | PTBool -> None)
         | None -> None)
      | PTBool ->
        (match ptype s b with
         | Some p1 ->
           (match p1 with
            | PTInt -> None
            | PTBool -> if equal_tok op then Some PTBool else None)
         | None -> None))
   | None -> None)
| PUn (op, a) ->
  (match ptype s a with
   | Some p0 ->
     (match p0 with
      | PTInt -> if Nat.eqb op tok_minus then Some PTInt else None
      | PTBool -> if Nat.eqb op tok_not then Some PTBool else None)
   | None -> None)

(** val ptype_lets :
    tscope -> ((char list * pty) * pexpr) list -> tscope option **)

let rec ptype_lets s = function
| [] -> Some s
| p::r ->
  let p0,e = p in
  let x,t = p0 in
  (match ptype s e with
   | Some t' -> if pty_eqb t t' then ptype_lets ((x,t)::s) r else None
   | None -> None)

(** val ptype_fun : pfun -> bool **)

let ptype_fun f =
  match ptype_lets [] f.pf_lets with
  | Some s ->
    (match ptype s f.pf_body with
     | Some t -> pty_eqb t f.pf_ret
     | None -> false)
  | None -> false

(** val tok_binop : nat -> binop option **)

let tok_binop op =
  if Nat.eqb op tok_plus
  then Some OpAdd
  else if Nat.eqb op tok_minus
       then Some OpSub
       else if Nat.eqb op tok_star
            then Some OpMul
            else if Nat.eqb op tok_eq
                 then Some OpEq
                 else if Nat.eqb op tok_ne
                      then Some OpNe
                      else if Nat.eqb op tok_lt
                           then Some OpLt
                           else if Nat.eqb op tok_le
                                then Some OpLe
                                else if Nat.eqb op tok_gt
                                     then Some OpGt
                                     else if Nat.eqb op tok_ge
                                          then Some OpGe
                                          else None

(** val tok_unop : nat -> unop option **)

let tok_unop op =
  if Nat.eqb op tok_minus
  then Some OpNeg
  else if Nat.eqb op tok_not then Some OpNot else None

(** val lower_expr : pexpr -> expr option **)

let rec lower_expr = function
| PNum z0 -> Some (EInt z0)
| PBool b -> Some (EBool b)
| PIdent x -> Some (EVar x)
| PBin (op, a, b) ->
  (match tok_binop op with
   | Some o ->
     (match lower_expr a with
      | Some ea ->
        (match lower_expr b with
         | Some eb -> Some (EBinOp (o, ea, eb))
         | None -> None)
      | None -> None)
   | None -> None)
| PUn (op, a) ->
  (match tok_unop op with
   | Some o ->
     (match lower_expr a with
      | Some ea -> Some (EUnOp (o, ea))
      | None -> None)
   | None -> None)

(** val lower_lets :
    ((char list * pty) * pexpr) list -> expr -> expr option **)

let rec lower_lets ls body =
  match ls with
  | [] -> Some body
  | p::r ->
    let p0,e = p in
    let x,_ = p0 in
    (match lower_expr e with
     | Some ee ->
       (match lower_lets r body with
        | Some rest -> Some (ELet (x, ee, rest))
        | None -> None)
     | None -> None)

(** val lower_body : pfun -> expr option **)

let lower_body f =
  match lower_expr f.pf_body with
  | Some b -> lower_lets f.pf_lets b
  | None -> None

(** val lower_fun : pfun -> expr option **)

let lower_fun f =
  match lower_body f with
  | Some b -> Some (ELam (('_'::[]), TUnit, b))
  | None -> None

type pval =
| PVInt of Big_int_Z.big_int
| PVBool of bool

type penv = (char list * pval) list

(** val plookup : char list -> penv -> pval option **)

let rec plookup x = function
| [] -> None
| p::t -> let y,v = p in if eqb0 x y then Some v else plookup x t

(** val apply_bin :
    (Big_int_Z.big_int -> Big_int_Z.big_int option) -> nat -> pval -> pval ->
    pval option **)

let apply_bin fix_int op a b =
  match a with
  | PVInt x ->
    (match b with
     | PVInt y ->
       if Nat.eqb op tok_plus
       then option_map (fun x0 -> PVInt x0) (fix_int (Z.add x y))
       else if Nat.eqb op tok_minus
            then option_map (fun x0 -> PVInt x0) (fix_int (Z.sub x y))
            else if Nat.eqb op tok_star
                 then option_map (fun x0 -> PVInt x0) (fix_int (Z.mul x y))
                 else if Nat.eqb op tok_eq
                      then Some (PVBool (Z.eqb x y))
                      else if Nat.eqb op tok_ne
                           then Some (PVBool (negb (Z.eqb x y)))
                           else if Nat.eqb op tok_lt
                                then Some (PVBool (Z.ltb x y))
                                else if Nat.eqb op tok_le
                                     then Some (PVBool (Z.leb x y))
                                     else if Nat.eqb op tok_gt
                                          then Some (PVBool (Z.ltb y x))
                                          else if Nat.eqb op tok_ge
                                               then Some (PVBool (Z.leb y x))
                                               else None
     | PVBool _ -> None)
  | PVBool x ->
    (match b with
     | PVInt _ -> None
     | PVBool y ->
       if Nat.eqb op tok_eq
       then Some (PVBool (eqb x y))
       else if Nat.eqb op tok_ne then Some (PVBool (negb (eqb x y))) else None)

(** val apply_un :
    (Big_int_Z.big_int -> Big_int_Z.big_int option) -> nat -> pval -> pval
    option **)

let apply_un fix_int op = function
| PVInt x ->
  if Nat.eqb op tok_minus
  then option_map (fun x0 -> PVInt x0) (fix_int (Z.opp x))
  else None
| PVBool x -> if Nat.eqb op tok_not then Some (PVBool (negb x)) else None

(** val den :
    (Big_int_Z.big_int -> Big_int_Z.big_int option) -> penv -> pexpr -> pval
    option **)

let rec den fix_int r = function
| PNum z0 -> option_map (fun x -> PVInt x) (fix_int z0)
| PBool b -> Some (PVBool b)
| PIdent x -> plookup x r
| PBin (op, a, b) ->
  (match den fix_int r a with
   | Some va ->
     (match den fix_int r b with
      | Some vb -> apply_bin fix_int op va vb
      | None -> None)
   | None -> None)
| PUn (op, a) ->
  (match den fix_int r a with
   | Some va -> apply_un fix_int op va
   | None -> None)

(** val den_lets :
    (Big_int_Z.big_int -> Big_int_Z.big_int option) -> penv ->
    ((char list * pty) * pexpr) list -> penv option **)

let rec den_lets fix_int r = function
| [] -> Some r
| p::t ->
  let p0,e = p in
  let x,_ = p0 in
  (match den fix_int r e with
   | Some v -> den_lets fix_int ((x,v)::r) t
   | None -> None)

(** val den_body :
    (Big_int_Z.big_int -> Big_int_Z.big_int option) -> pfun -> pval option **)

let den_body fix_int f =
  match den_lets fix_int [] f.pf_lets with
  | Some r -> den fix_int r f.pf_body
  | None -> None

(** val ranged : Big_int_Z.big_int -> Big_int_Z.big_int option **)

let ranged z0 =
  if in_i64 z0 then Some z0 else None

(** val wrap : Big_int_Z.big_int -> Big_int_Z.big_int **)

let wrap z0 =
  Z.add
    (Z.modulo (Z.sub z0 i64_min)
      (Z.pow (Big_int_Z.mult_int_big_int 2 Big_int_Z.unit_big_int)
        (Big_int_Z.mult_int_big_int 2 (Big_int_Z.mult_int_big_int 2
        (Big_int_Z.mult_int_big_int 2 (Big_int_Z.mult_int_big_int 2
        (Big_int_Z.mult_int_big_int 2 (Big_int_Z.mult_int_big_int 2
        Big_int_Z.unit_big_int)))))))) i64_min

(** val zden_body : pfun -> pval option **)

let zden_body =
  den_body ranged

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

(** val instr_eqb : instr -> instr -> bool **)

let instr_eqb a b =
  match a with
  | IPushI64 x -> (match b with
                   | IPushI64 y -> Z.eqb x y
                   | _ -> false)
  | IPushBool x -> (match b with
                    | IPushBool y -> eqb x y
                    | _ -> false)
  | ILoad x -> (match b with
                | ILoad y -> Nat.eqb x y
                | _ -> false)
  | IStore x -> (match b with
                 | IStore y -> Nat.eqb x y
                 | _ -> false)
  | IAdd -> (match b with
             | IAdd -> true
             | _ -> false)
  | ISub -> (match b with
             | ISub -> true
             | _ -> false)
  | IMul -> (match b with
             | IMul -> true
             | _ -> false)
  | INeg -> (match b with
             | INeg -> true
             | _ -> false)
  | IEqI -> (match b with
             | IEqI -> true
             | _ -> false)
  | INeI -> (match b with
             | INeI -> true
             | _ -> false)
  | ILtS -> (match b with
             | ILtS -> true
             | _ -> false)
  | ILeS -> (match b with
             | ILeS -> true
             | _ -> false)
  | IGtS -> (match b with
             | IGtS -> true
             | _ -> false)
  | IGeS -> (match b with
             | IGeS -> true
             | _ -> false)
  | IEq -> (match b with
            | IEq -> true
            | _ -> false)
  | INe -> (match b with
            | INe -> true
            | _ -> false)
  | INot -> (match b with
             | INot -> true
             | _ -> false)
  | IRet -> (match b with
             | IRet -> true
             | _ -> false)

(** val code_eqb : instr list -> instr list -> bool **)

let rec code_eqb a b =
  match a with
  | [] -> (match b with
           | [] -> true
           | _::_ -> false)
  | x::xs ->
    (match b with
     | [] -> false
     | y::ys -> (&&) (instr_eqb x y) (code_eqb xs ys))

(** val le_bytes : Big_int_Z.big_int list -> Big_int_Z.big_int **)

let rec le_bytes = function
| [] -> Big_int_Z.zero_big_int
| b::r ->
  Z.add b
    (Z.mul (Big_int_Z.mult_int_big_int 2 (Big_int_Z.mult_int_big_int 2
      (Big_int_Z.mult_int_big_int 2 (Big_int_Z.mult_int_big_int 2
      (Big_int_Z.mult_int_big_int 2 (Big_int_Z.mult_int_big_int 2
      (Big_int_Z.mult_int_big_int 2 (Big_int_Z.mult_int_big_int 2
      Big_int_Z.unit_big_int)))))))) (le_bytes r))

(** val is_byte : Big_int_Z.big_int -> bool **)

let is_byte b =
  (&&) (Z.leb Big_int_Z.zero_big_int b)
    (Z.leb b
      ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
      ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
      ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
      ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
      ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
      ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
      ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
      Big_int_Z.unit_big_int))))))))

(** val signed64 : Big_int_Z.big_int -> Big_int_Z.big_int **)

let signed64 u =
  if Z.leb u i64_max
  then u
  else Z.sub u
         (Z.pow (Big_int_Z.mult_int_big_int 2 Big_int_Z.unit_big_int)
           (Big_int_Z.mult_int_big_int 2 (Big_int_Z.mult_int_big_int 2
           (Big_int_Z.mult_int_big_int 2 (Big_int_Z.mult_int_big_int 2
           (Big_int_Z.mult_int_big_int 2 (Big_int_Z.mult_int_big_int 2
           Big_int_Z.unit_big_int)))))))

(** val take :
    nat -> Big_int_Z.big_int list -> (Big_int_Z.big_int
    list * Big_int_Z.big_int list) option **)

let rec take n0 bs =
  match n0 with
  | O -> Some ([],bs)
  | S k ->
    (match bs with
     | [] -> None
     | b::r ->
       (match take k r with
        | Some p -> let h,t = p in Some ((b::h),t)
        | None -> None))

(** val decode_one :
    Big_int_Z.big_int -> Big_int_Z.big_int list -> (instr * Big_int_Z.big_int
    list) option **)

let decode_one op rest =
  if Z.eqb op Big_int_Z.unit_big_int
  then (match take (S (S (S (S (S (S (S (S O)))))))) rest with
        | Some p -> let h,t = p in Some ((IPushI64 (signed64 (le_bytes h))),t)
        | None -> None)
  else if Z.eqb op
            ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
            Big_int_Z.unit_big_int)
       then (match rest with
             | [] -> None
             | z0::t ->
               ((fun fO fp fn z -> let s = Big_int_Z.sign_big_int z in
  if s = 0 then fO () else if s > 0 then fp z
  else fn (Big_int_Z.minus_big_int z))
                  (fun _ -> Some ((IPushBool false),t))
                  (fun p ->
                  (fun f2p1 f2p f1 p ->
  if Big_int_Z.le_big_int p Big_int_Z.unit_big_int then f1 () else
  let (q,r) = Big_int_Z.quomod_big_int p (Big_int_Z.big_int_of_int 2) in
  if Big_int_Z.eq_big_int r Big_int_Z.zero_big_int then f2p q else f2p1 q)
                    (fun _ -> None)
                    (fun _ -> None)
                    (fun _ -> Some ((IPushBool true),t))
                    p)
                  (fun _ -> None)
                  z0))
       else if Z.eqb op (Big_int_Z.mult_int_big_int 2
                 (Big_int_Z.mult_int_big_int 2 (Big_int_Z.mult_int_big_int 2
                 (Big_int_Z.mult_int_big_int 2 Big_int_Z.unit_big_int))))
            then (match take (S (S O)) rest with
                  | Some p ->
                    let h,t = p in Some ((ILoad (Z.to_nat (le_bytes h))),t)
                  | None -> None)
            else if Z.eqb op
                      ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                      (Big_int_Z.mult_int_big_int 2
                      (Big_int_Z.mult_int_big_int 2
                      (Big_int_Z.mult_int_big_int 2 Big_int_Z.unit_big_int))))
                 then (match take (S (S O)) rest with
                       | Some p ->
                         let h,t = p in
                         Some ((IStore (Z.to_nat (le_bytes h))),t)
                       | None -> None)
                 else if Z.eqb op (Big_int_Z.mult_int_big_int 2
                           (Big_int_Z.mult_int_big_int 2
                           (Big_int_Z.mult_int_big_int 2
                           (Big_int_Z.mult_int_big_int 2
                           (Big_int_Z.mult_int_big_int 2
                           (Big_int_Z.mult_int_big_int 2
                           ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                           Big_int_Z.unit_big_int)))))))
                      then Some (IAdd,rest)
                      else if Z.eqb op
                                ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                (Big_int_Z.mult_int_big_int 2
                                (Big_int_Z.mult_int_big_int 2
                                (Big_int_Z.mult_int_big_int 2
                                (Big_int_Z.mult_int_big_int 2
                                (Big_int_Z.mult_int_big_int 2
                                ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                Big_int_Z.unit_big_int)))))))
                           then Some (ISub,rest)
                           else if Z.eqb op (Big_int_Z.mult_int_big_int 2
                                     ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                     (Big_int_Z.mult_int_big_int 2
                                     (Big_int_Z.mult_int_big_int 2
                                     (Big_int_Z.mult_int_big_int 2
                                     (Big_int_Z.mult_int_big_int 2
                                     ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                     Big_int_Z.unit_big_int)))))))
                                then Some (IMul,rest)
                                else if Z.eqb op
                                          ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                          (Big_int_Z.mult_int_big_int 2
                                          ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                          (Big_int_Z.mult_int_big_int 2
                                          (Big_int_Z.mult_int_big_int 2
                                          (Big_int_Z.mult_int_big_int 2
                                          ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                          Big_int_Z.unit_big_int)))))))
                                     then Some (INeg,rest)
                                     else if Z.eqb op
                                               (Big_int_Z.mult_int_big_int 2
                                               (Big_int_Z.mult_int_big_int 2
                                               (Big_int_Z.mult_int_big_int 2
                                               (Big_int_Z.mult_int_big_int 2
                                               ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                               (Big_int_Z.mult_int_big_int 2
                                               ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                               Big_int_Z.unit_big_int)))))))
                                          then Some (IEqI,rest)
                                          else if Z.eqb op
                                                    ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                                    (Big_int_Z.mult_int_big_int 2
                                                    (Big_int_Z.mult_int_big_int 2
                                                    (Big_int_Z.mult_int_big_int 2
                                                    ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                                    (Big_int_Z.mult_int_big_int 2
                                                    ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                                    Big_int_Z.unit_big_int)))))))
                                               then Some (INeI,rest)
                                               else if Z.eqb op
                                                         (Big_int_Z.mult_int_big_int 2
                                                         ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                                         (Big_int_Z.mult_int_big_int 2
                                                         (Big_int_Z.mult_int_big_int 2
                                                         ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                                         (Big_int_Z.mult_int_big_int 2
                                                         ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                                         Big_int_Z.unit_big_int)))))))
                                                    then Some (ILtS,rest)
                                                    else if Z.eqb op
                                                              ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                                              ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                                              (Big_int_Z.mult_int_big_int 2
                                                              (Big_int_Z.mult_int_big_int 2
                                                              ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                                              (Big_int_Z.mult_int_big_int 2
                                                              ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                                              Big_int_Z.unit_big_int)))))))
                                                         then Some (ILeS,rest)
                                                         else if Z.eqb op
                                                                   (Big_int_Z.mult_int_big_int 2
                                                                   (Big_int_Z.mult_int_big_int 2
                                                                   ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                                                   (Big_int_Z.mult_int_big_int 2
                                                                   ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                                                   (Big_int_Z.mult_int_big_int 2
                                                                   ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                                                   Big_int_Z.unit_big_int)))))))
                                                              then Some
                                                                    (IGtS,rest)
                                                              else if 
                                                                    Z.eqb op
                                                                    ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                                                    (Big_int_Z.mult_int_big_int 2
                                                                    ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                                                    (Big_int_Z.mult_int_big_int 2
                                                                    ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                                                    (Big_int_Z.mult_int_big_int 2
                                                                    ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                                                    Big_int_Z.unit_big_int)))))))
                                                                   then 
                                                                    Some
                                                                    (IGeS,rest)
                                                                   else 
                                                                    if 
                                                                    Z.eqb op
                                                                    (Big_int_Z.mult_int_big_int 2
                                                                    (Big_int_Z.mult_int_big_int 2
                                                                    (Big_int_Z.mult_int_big_int 2
                                                                    ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                                                    (Big_int_Z.mult_int_big_int 2
                                                                    Big_int_Z.unit_big_int)))))
                                                                    then 
                                                                    Some
                                                                    (IEq,rest)
                                                                    else 
                                                                    if 
                                                                    Z.eqb op
                                                                    ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                                                    (Big_int_Z.mult_int_big_int 2
                                                                    (Big_int_Z.mult_int_big_int 2
                                                                    ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                                                    (Big_int_Z.mult_int_big_int 2
                                                                    Big_int_Z.unit_big_int)))))
                                                                    then 
                                                                    Some
                                                                    (INe,rest)
                                                                    else 
                                                                    if 
                                                                    Z.eqb op
                                                                    (Big_int_Z.mult_int_big_int 2
                                                                    ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                                                    (Big_int_Z.mult_int_big_int 2
                                                                    (Big_int_Z.mult_int_big_int 2
                                                                    (Big_int_Z.mult_int_big_int 2
                                                                    ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                                                    ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                                                    Big_int_Z.unit_big_int)))))))
                                                                    then 
                                                                    Some
                                                                    (INot,rest)
                                                                    else 
                                                                    if 
                                                                    Z.eqb op
                                                                    ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                                                    (Big_int_Z.mult_int_big_int 2
                                                                    ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                                                    ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                                                    ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
                                                                    Big_int_Z.unit_big_int)))))
                                                                    then 
                                                                    Some
                                                                    (IRet,rest)
                                                                    else None

(** val decode_fuel : nat -> Big_int_Z.big_int list -> instr list option **)

let rec decode_fuel fuel = function
| [] -> Some []
| op::rest ->
  (match fuel with
   | O -> None
   | S k ->
     (match decode_one op rest with
      | Some p ->
        let i,t = p in
        (match decode_fuel k t with
         | Some is -> Some (i::is)
         | None -> None)
      | None -> None))

(** val decode : Big_int_Z.big_int list -> instr list option **)

let decode bs =
  if forallb is_byte bs then decode_fuel (length bs) bs else None

type mval =
| MI of Big_int_Z.big_int
| MB of bool

(** val mval_of : pval -> mval **)

let mval_of = function
| PVInt z0 -> MI z0
| PVBool b -> MB b

type locals = (nat * mval) list

(** val slot_lookup : nat -> locals -> mval option **)

let rec slot_lookup k = function
| [] -> None
| p::t -> let j,v = p in if Nat.eqb k j then Some v else slot_lookup k t

(** val step : instr -> mval list -> locals -> (mval list * locals) option **)

let step i s l =
  match i with
  | IPushI64 z0 -> if in_i64 z0 then Some (((MI z0)::s),l) else None
  | IPushBool b -> Some (((MB b)::s),l)
  | ILoad k ->
    (match slot_lookup k l with
     | Some v -> Some ((v::s),l)
     | None -> None)
  | IStore k -> (match s with
                 | [] -> None
                 | v::t -> Some (t,((k,v)::l)))
  | IAdd ->
    (match s with
     | [] -> None
     | m::l0 ->
       (match m with
        | MI y ->
          (match l0 with
           | [] -> None
           | m0::t ->
             (match m0 with
              | MI x -> Some (((MI (wrap (Z.add x y)))::t),l)
              | MB _ -> None))
        | MB _ -> None))
  | ISub ->
    (match s with
     | [] -> None
     | m::l0 ->
       (match m with
        | MI y ->
          (match l0 with
           | [] -> None
           | m0::t ->
             (match m0 with
              | MI x -> Some (((MI (wrap (Z.sub x y)))::t),l)
              | MB _ -> None))
        | MB _ -> None))
  | IMul ->
    (match s with
     | [] -> None
     | m::l0 ->
       (match m with
        | MI y ->
          (match l0 with
           | [] -> None
           | m0::t ->
             (match m0 with
              | MI x -> Some (((MI (wrap (Z.mul x y)))::t),l)
              | MB _ -> None))
        | MB _ -> None))
  | INeg ->
    (match s with
     | [] -> None
     | m::t ->
       (match m with
        | MI x -> Some (((MI (wrap (Z.opp x)))::t),l)
        | MB _ -> None))
  | IEqI ->
    (match s with
     | [] -> None
     | m::l0 ->
       (match m with
        | MI y ->
          (match l0 with
           | [] -> None
           | m0::t ->
             (match m0 with
              | MI x -> Some (((MB (Z.eqb x y))::t),l)
              | MB _ -> None))
        | MB _ -> None))
  | INeI ->
    (match s with
     | [] -> None
     | m::l0 ->
       (match m with
        | MI y ->
          (match l0 with
           | [] -> None
           | m0::t ->
             (match m0 with
              | MI x -> Some (((MB (negb (Z.eqb x y)))::t),l)
              | MB _ -> None))
        | MB _ -> None))
  | ILtS ->
    (match s with
     | [] -> None
     | m::l0 ->
       (match m with
        | MI y ->
          (match l0 with
           | [] -> None
           | m0::t ->
             (match m0 with
              | MI x -> Some (((MB (Z.ltb x y))::t),l)
              | MB _ -> None))
        | MB _ -> None))
  | ILeS ->
    (match s with
     | [] -> None
     | m::l0 ->
       (match m with
        | MI y ->
          (match l0 with
           | [] -> None
           | m0::t ->
             (match m0 with
              | MI x -> Some (((MB (Z.leb x y))::t),l)
              | MB _ -> None))
        | MB _ -> None))
  | IGtS ->
    (match s with
     | [] -> None
     | m::l0 ->
       (match m with
        | MI y ->
          (match l0 with
           | [] -> None
           | m0::t ->
             (match m0 with
              | MI x -> Some (((MB (Z.ltb y x))::t),l)
              | MB _ -> None))
        | MB _ -> None))
  | IGeS ->
    (match s with
     | [] -> None
     | m::l0 ->
       (match m with
        | MI y ->
          (match l0 with
           | [] -> None
           | m0::t ->
             (match m0 with
              | MI x -> Some (((MB (Z.leb y x))::t),l)
              | MB _ -> None))
        | MB _ -> None))
  | IEq ->
    (match s with
     | [] -> None
     | m::l0 ->
       (match m with
        | MI y ->
          (match l0 with
           | [] -> None
           | m0::t ->
             (match m0 with
              | MI x -> Some (((MB (Z.eqb x y))::t),l)
              | MB _ -> None))
        | MB y ->
          (match l0 with
           | [] -> None
           | m0::t ->
             (match m0 with
              | MI _ -> None
              | MB x -> Some (((MB (eqb x y))::t),l)))))
  | INe ->
    (match s with
     | [] -> None
     | m::l0 ->
       (match m with
        | MI y ->
          (match l0 with
           | [] -> None
           | m0::t ->
             (match m0 with
              | MI x -> Some (((MB (negb (Z.eqb x y)))::t),l)
              | MB _ -> None))
        | MB y ->
          (match l0 with
           | [] -> None
           | m0::t ->
             (match m0 with
              | MI _ -> None
              | MB x -> Some (((MB (negb (eqb x y)))::t),l)))))
  | INot ->
    (match s with
     | [] -> None
     | m::t ->
       (match m with
        | MI _ -> None
        | MB x -> Some (((MB (negb x))::t),l)))
  | IRet -> None

(** val exec :
    instr list -> mval list -> locals -> (mval list * locals) option **)

let rec exec c s l =
  match c with
  | [] -> Some (s,l)
  | i::r ->
    (match step i s l with
     | Some p -> let s',l' = p in exec r s' l'
     | None -> None)

(** val run_fun : instr list -> mval option **)

let run_fun c =
  match rev c with
  | [] -> None
  | i::rbody ->
    (match i with
     | IRet ->
       (match exec (rev rbody) [] [] with
        | Some p ->
          let l,_ = p in
          (match l with
           | [] -> None
           | v::l1 -> (match l1 with
                       | [] -> Some v
                       | _::_ -> None))
        | None -> None)
     | _ -> None)

type sscope = (char list * (pty * nat)) list

(** val slookup : char list -> sscope -> (pty * nat) option **)

let rec slookup x = function
| [] -> None
| p::t -> let y,e = p in if eqb0 x y then Some e else slookup x t

(** val sscope_types : sscope -> tscope **)

let sscope_types s =
  map (fun pat -> let x,y = pat in let t,_ = y in x,t) s

(** val bin_instr : nat -> pty -> instr option **)

let bin_instr op = function
| PTInt ->
  if Nat.eqb op tok_plus
  then Some IAdd
  else if Nat.eqb op tok_minus
       then Some ISub
       else if Nat.eqb op tok_star
            then Some IMul
            else if Nat.eqb op tok_eq
                 then Some IEqI
                 else if Nat.eqb op tok_ne
                      then Some INeI
                      else if Nat.eqb op tok_lt
                           then Some ILtS
                           else if Nat.eqb op tok_le
                                then Some ILeS
                                else if Nat.eqb op tok_gt
                                     then Some IGtS
                                     else if Nat.eqb op tok_ge
                                          then Some IGeS
                                          else None
| PTBool ->
  if Nat.eqb op tok_eq
  then Some IEq
  else if Nat.eqb op tok_ne then Some INe else None

(** val compile_expr : sscope -> pexpr -> instr list option **)

let rec compile_expr s = function
| PNum z0 -> Some ((IPushI64 z0)::[])
| PBool b -> Some ((IPushBool b)::[])
| PIdent x ->
  (match slookup x s with
   | Some p0 -> let _,k = p0 in Some ((ILoad k)::[])
   | None -> None)
| PBin (op, a, b) ->
  (match ptype (sscope_types s) a with
   | Some t ->
     (match compile_expr s a with
      | Some ca ->
        (match compile_expr s b with
         | Some cb ->
           (match bin_instr op t with
            | Some i -> Some (app ca (app cb (i::[])))
            | None -> None)
         | None -> None)
      | None -> None)
   | None -> None)
| PUn (op, a) ->
  (match compile_expr s a with
   | Some ca ->
     if Nat.eqb op tok_minus
     then Some (app ca (INeg::[]))
     else if Nat.eqb op tok_not then Some (app ca (INot::[])) else None
   | None -> None)

(** val compile_lets :
    sscope -> nat -> ((char list * pty) * pexpr) list -> (instr
    list * sscope) option **)

let rec compile_lets s k = function
| [] -> Some ([],s)
| p::r ->
  let p0,e = p in
  let x,t = p0 in
  (match compile_expr s e with
   | Some ce ->
     (match compile_lets ((x,(t,k))::s) (S k) r with
      | Some p1 ->
        let cr,s' = p1 in Some ((app ce (app ((IStore k)::[]) cr)),s')
      | None -> None)
   | None -> None)

(** val compile_fun : pfun -> instr list option **)

let compile_fun f =
  match compile_lets [] O f.pf_lets with
  | Some p ->
    let cl,s = p in
    (match compile_expr s f.pf_body with
     | Some cb -> Some (app cl (app cb (IRet::[])))
     | None -> None)
  | None -> None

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

(** val is_space : char -> bool **)

let is_space c =
  match nat_of_ascii c with
  | O -> false
  | S n0 ->
    (match n0 with
     | O -> false
     | S n1 ->
       (match n1 with
        | O -> false
        | S n2 ->
          (match n2 with
           | O -> false
           | S n3 ->
             (match n3 with
              | O -> false
              | S n4 ->
                (match n4 with
                 | O -> false
                 | S n5 ->
                   (match n5 with
                    | O -> false
                    | S n6 ->
                      (match n6 with
                       | O -> false
                       | S n7 ->
                         (match n7 with
                          | O -> false
                          | S n8 ->
                            (match n8 with
                             | O -> true
                             | S n9 ->
                               (match n9 with
                                | O -> true
                                | S n10 ->
                                  (match n10 with
                                   | O -> false
                                   | S n11 ->
                                     (match n11 with
                                      | O -> false
                                      | S n12 ->
                                        (match n12 with
                                         | O -> true
                                         | S n13 ->
                                           (match n13 with
                                            | O -> false
                                            | S n14 ->
                                              (match n14 with
                                               | O -> false
                                               | S n15 ->
                                                 (match n15 with
                                                  | O -> false
                                                  | S n16 ->
                                                    (match n16 with
                                                     | O -> false
                                                     | S n17 ->
                                                       (match n17 with
                                                        | O -> false
                                                        | S n18 ->
                                                          (match n18 with
                                                           | O -> false
                                                           | S n19 ->
                                                             (match n19 with
                                                              | O -> false
                                                              | S n20 ->
                                                                (match n20 with
                                                                 | O -> false
                                                                 | S n21 ->
                                                                   (match n21 with
                                                                    | O ->
                                                                    false
                                                                    | S n22 ->
                                                                    (match n22 with
                                                                    | O ->
                                                                    false
                                                                    | S n23 ->
                                                                    (match n23 with
                                                                    | O ->
                                                                    false
                                                                    | S n24 ->
                                                                    (match n24 with
                                                                    | O ->
                                                                    false
                                                                    | S n25 ->
                                                                    (match n25 with
                                                                    | O ->
                                                                    false
                                                                    | S n26 ->
                                                                    (match n26 with
                                                                    | O ->
                                                                    false
                                                                    | S n27 ->
                                                                    (match n27 with
                                                                    | O ->
                                                                    false
                                                                    | S n28 ->
                                                                    (match n28 with
                                                                    | O ->
                                                                    false
                                                                    | S n29 ->
                                                                    (match n29 with
                                                                    | O ->
                                                                    false
                                                                    | S n30 ->
                                                                    (match n30 with
                                                                    | O ->
                                                                    false
                                                                    | S n31 ->
                                                                    (match n31 with
                                                                    | O ->
                                                                    true
                                                                    | S _ ->
                                                                    false))))))))))))))))))))))))))))))))

(** val is_digit : char -> bool **)

let is_digit c =
  (&&)
    (Nat.leb (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
      (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
      (S (S (S O))))))))))))))))))))))))))))))))))))))))))))))))
      (nat_of_ascii c))
    (Nat.leb (nat_of_ascii c) (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
      (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
      (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
      O))))))))))))))))))))))))))))))))))))))))))))))))))))))))))

(** val is_alpha : char -> bool **)

let is_alpha c =
  let n0 = nat_of_ascii c in
  (||)
    ((||)
      ((&&)
        (Nat.leb (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
          (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
          (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
          (S
          O)))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
          n0)
        (Nat.leb n0 (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
          (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
          (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
          (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
          (S (S (S (S (S
          O))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
      ((&&)
        (Nat.leb (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
          (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
          (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
          (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
          (S (S (S (S (S (S (S (S (S (S (S
          O)))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
          n0)
        (Nat.leb n0 (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
          (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
          (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
          (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
          (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
          (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
          O)))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
    (Nat.eqb n0 (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
      (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
      (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
      (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
      (S (S (S
      O))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))

(** val digit_val : char -> Big_int_Z.big_int **)

let digit_val c =
  Z.of_nat
    (sub (nat_of_ascii c) (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
      (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
      (S (S (S (S (S (S (S O)))))))))))))))))))))))))))))))))))))))))))))))))

(** val lex_word : char list -> char list -> char list * char list **)

let rec lex_word s acc =
  match s with
  | [] -> acc,s
  | c::r ->
    if (||) (is_alpha c) (is_digit c)
    then lex_word r (append acc (c::[]))
    else acc,s

(** val lex_num :
    char list -> Big_int_Z.big_int -> Big_int_Z.big_int * char list **)

let rec lex_num s acc =
  match s with
  | [] -> acc,s
  | c::r ->
    if is_digit c
    then lex_num r
           (Z.add
             (Z.mul acc (Big_int_Z.mult_int_big_int 2
               ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
               (Big_int_Z.mult_int_big_int 2 Big_int_Z.unit_big_int))))
             (digit_val c))
    else acc,s

(** val lex : nat -> char list -> stok list option **)

let rec lex fuel s =
  match fuel with
  | O -> None
  | S k ->
    (match s with
     | [] -> Some []
     | c::r ->
       let n0 = nat_of_ascii c in
       let cont = fun t r' ->
         match lex k r' with
         | Some ts -> Some (t::ts)
         | None -> None
       in
       if is_space c
       then lex k r
       else if Nat.eqb n0 (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
                 (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
                 (S (S (S O))))))))))))))))))))))))))))))))))))))))
            then cont SLP r
            else if Nat.eqb n0 (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
                      (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
                      (S (S (S (S (S (S (S (S
                      O)))))))))))))))))))))))))))))))))))))))))
                 then cont SRP r
                 else if Nat.eqb n0 (S (S (S (S (S (S (S (S (S (S (S (S (S (S
                           (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
                           (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
                           (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
                           (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
                           (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
                           (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
                           (S (S (S (S (S (S (S
                           O)))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
                      then cont SLB r
                      else if Nat.eqb n0 (S (S (S (S (S (S (S (S (S (S (S (S
                                (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
                                (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
                                (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
                                (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
                                (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
                                (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
                                (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
                                (S (S (S (S (S (S (S (S
                                O)))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
                           then cont SRB r
                           else if Nat.eqb n0 (S (S (S (S (S (S (S (S (S (S
                                     (S (S (S (S (S (S (S (S (S (S (S (S (S
                                     (S (S (S (S (S (S (S (S (S (S (S (S (S
                                     (S (S (S (S (S (S (S (S (S (S (S (S (S
                                     (S (S (S (S (S (S (S (S (S
                                     O))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
                                then cont SColon r
                                else if Nat.eqb n0 (S (S (S (S (S (S (S (S (S
                                          (S (S (S (S (S (S (S (S (S (S (S (S
                                          (S (S (S (S (S (S (S (S (S (S (S (S
                                          (S (S (S (S (S (S (S (S (S (S
                                          O)))))))))))))))))))))))))))))))))))))))))))
                                     then cont (SOp ('+'::[])) r
                                     else if Nat.eqb n0 (S (S (S (S (S (S (S
                                               (S (S (S (S (S (S (S (S (S (S
                                               (S (S (S (S (S (S (S (S (S (S
                                               (S (S (S (S (S (S (S (S (S (S
                                               (S (S (S (S (S
                                               O))))))))))))))))))))))))))))))))))))))))))
                                          then cont (SOp ('*'::[])) r
                                          else if Nat.eqb n0 (S (S (S (S (S
                                                    (S (S (S (S (S (S (S (S
                                                    (S (S (S (S (S (S (S (S
                                                    (S (S (S (S (S (S (S (S
                                                    (S (S (S (S (S (S (S (S
                                                    (S (S (S (S (S (S (S (S
                                                    O)))))))))))))))))))))))))))))))))))))))))))))
                                               then (match r with
                                                     | [] ->
                                                       cont (SOp ('-'::[])) r
                                                     | d::r2 ->
                                                       if Nat.eqb
                                                            (nat_of_ascii d)
                                                            (S (S (S (S (S (S
                                                            (S (S (S (S (S (S
                                                            (S (S (S (S (S (S
                                                            (S (S (S (S (S (S
                                                            (S (S (S (S (S (S
                                                            (S (S (S (S (S (S
                                                            (S (S (S (S (S (S
                                                            (S (S (S (S (S (S
                                                            (S (S (S (S (S (S
                                                            (S (S (S (S (S (S
                                                            (S (S
                                                            O))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
                                                       then cont SArrow r2
                                                       else cont (SOp
                                                              ('-'::[])) r)
                                               else if Nat.eqb n0 (S (S (S (S
                                                         (S (S (S (S (S (S (S
                                                         (S (S (S (S (S (S (S
                                                         (S (S (S (S (S (S (S
                                                         (S (S (S (S (S (S (S
                                                         (S (S (S (S (S (S (S
                                                         (S (S (S (S (S (S (S
                                                         (S (S (S (S (S (S (S
                                                         (S (S (S (S (S (S (S
                                                         (S
                                                         O)))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
                                                    then (match r with
                                                          | [] ->
                                                            cont SAssign r
                                                          | d::r2 ->
                                                            if Nat.eqb
                                                                 (nat_of_ascii
                                                                   d) (S (S
                                                                 (S (S (S (S
                                                                 (S (S (S (S
                                                                 (S (S (S (S
                                                                 (S (S (S (S
                                                                 (S (S (S (S
                                                                 (S (S (S (S
                                                                 (S (S (S (S
                                                                 (S (S (S (S
                                                                 (S (S (S (S
                                                                 (S (S (S (S
                                                                 (S (S (S (S
                                                                 (S (S (S (S
                                                                 (S (S (S (S
                                                                 (S (S (S (S
                                                                 (S (S (S
                                                                 O)))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
                                                            then cont (SOp
                                                                   ('='::('='::[])))
                                                                   r2
                                                            else cont SAssign
                                                                   r)
                                                    else if Nat.eqb n0 (S (S
                                                              (S (S (S (S (S
                                                              (S (S (S (S (S
                                                              (S (S (S (S (S
                                                              (S (S (S (S (S
                                                              (S (S (S (S (S
                                                              (S (S (S (S (S
                                                              (S
                                                              O)))))))))))))))))))))))))))))))))
                                                         then (match r with
                                                               | [] -> None
                                                               | d::r2 ->
                                                                 if Nat.eqb
                                                                    (nat_of_ascii
                                                                    d) (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S
                                                                    O)))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
                                                                 then 
                                                                   cont (SOp
                                                                    ('!'::('='::[])))
                                                                    r2
                                                                 else None)
                                                         else if Nat.eqb n0
                                                                   (S (S (S
                                                                   (S (S (S
                                                                   (S (S (S
                                                                   (S (S (S
                                                                   (S (S (S
                                                                   (S (S (S
                                                                   (S (S (S
                                                                   (S (S (S
                                                                   (S (S (S
                                                                   (S (S (S
                                                                   (S (S (S
                                                                   (S (S (S
                                                                   (S (S (S
                                                                   (S (S (S
                                                                   (S (S (S
                                                                   (S (S (S
                                                                   (S (S (S
                                                                   (S (S (S
                                                                   (S (S (S
                                                                   (S (S (S
                                                                   O))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
                                                              then (match r with
                                                                    | [] ->
                                                                    cont (SOp
                                                                    ('<'::[]))
                                                                    r
                                                                    | d::r2 ->
                                                                    if 
                                                                    Nat.eqb
                                                                    (nat_of_ascii
                                                                    d) (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S
                                                                    O)))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
                                                                    then 
                                                                    cont (SOp
                                                                    ('<'::('='::[])))
                                                                    r2
                                                                    else 
                                                                    cont (SOp
                                                                    ('<'::[]))
                                                                    r)
                                                              else if 
                                                                    Nat.eqb
                                                                    n0 (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    O))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
                                                                   then 
                                                                    (match r with
                                                                    | [] ->
                                                                    cont (SOp
                                                                    ('>'::[]))
                                                                    r
                                                                    | d::r2 ->
                                                                    if 
                                                                    Nat.eqb
                                                                    (nat_of_ascii
                                                                    d) (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S (S
                                                                    (S (S
                                                                    O)))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
                                                                    then 
                                                                    cont (SOp
                                                                    ('>'::('='::[])))
                                                                    r2
                                                                    else 
                                                                    cont (SOp
                                                                    ('>'::[]))
                                                                    r)
                                                                   else 
                                                                    if 
                                                                    is_digit c
                                                                    then 
                                                                    let z0,r' =
                                                                    lex_num r
                                                                    (digit_val
                                                                    c)
                                                                    in
                                                                    (
                                                                    match r' with
                                                                    | [] ->
                                                                    cont
                                                                    (SNum z0)
                                                                    r'
                                                                    | d::_ ->
                                                                    if 
                                                                    is_alpha d
                                                                    then None
                                                                    else 
                                                                    cont
                                                                    (SNum z0)
                                                                    r')
                                                                    else 
                                                                    if 
                                                                    is_alpha c
                                                                    then 
                                                                    let w,r' =
                                                                    lex_word
                                                                    r (c::[])
                                                                    in
                                                                    cont
                                                                    (SWord w)
                                                                    r'
                                                                    else None)

(** val keywords : char list list **)

let keywords =
  ('f'::('n'::[]))::(('l'::('e'::('t'::[])))::(('m'::('u'::('t'::[])))::(('r'::('e'::('t'::('u'::('r'::('n'::[]))))))::(('i'::('n'::('t'::[])))::(('b'::('o'::('o'::('l'::[]))))::(('t'::('r'::('u'::('e'::[]))))::(('f'::('a'::('l'::('s'::('e'::[])))))::(('n'::('o'::('t'::[])))::(('a'::('n'::('d'::[])))::(('o'::('r'::[]))::(('i'::('f'::[]))::(('e'::('l'::('s'::('e'::[]))))::(('w'::('h'::('i'::('l'::('e'::[])))))::(('f'::('o'::('r'::[])))::(('s'::('e'::('t'::[])))::(('s'::('h'::('a'::('d'::('o'::('w'::[]))))))::(('a'::('s'::('s'::('e'::('r'::('t'::[]))))))::(('p'::('r'::('i'::('n'::('t'::[])))))::(('p'::('r'::('i'::('n'::('t'::('l'::('n'::[])))))))::(('m'::('a'::('t'::('c'::('h'::[])))))::(('s'::('t'::('r'::('u'::('c'::('t'::[]))))))::(('e'::('n'::('u'::('m'::[]))))::(('u'::('n'::('i'::('o'::('n'::[])))))::(('e'::('x'::('t'::('e'::('r'::('n'::[]))))))::(('p'::('u'::('b'::[])))::(('i'::('m'::('p'::('o'::('r'::('t'::[]))))))::(('f'::('r'::('o'::('m'::[]))))::(('i'::('n'::[]))::(('c'::('o'::('n'::('d'::[]))))::(('u'::('n'::('s'::('a'::('f'::('e'::[]))))))::(('s'::('t'::('r'::('i'::('n'::('g'::[]))))))::(('f'::('l'::('o'::('a'::('t'::[])))))::(('v'::('o'::('i'::('d'::[]))))::[])))))))))))))))))))))))))))))))))

(** val is_name : char list -> bool **)

let is_name w =
  negb (existsb (eqb0 w) keywords)

(** val op_token : char list -> nat option **)

let op_token o =
  if eqb0 o ('+'::[])
  then Some tok_plus
  else if eqb0 o ('-'::[])
       then Some tok_minus
       else if eqb0 o ('*'::[])
            then Some tok_star
            else if eqb0 o ('='::('='::[]))
                 then Some tok_eq
                 else if eqb0 o ('!'::('='::[]))
                      then Some tok_ne
                      else if eqb0 o ('<'::[])
                           then Some tok_lt
                           else if eqb0 o ('<'::('='::[]))
                                then Some tok_le
                                else if eqb0 o ('>'::[])
                                     then Some tok_gt
                                     else if eqb0 o ('>'::('='::[]))
                                          then Some tok_ge
                                          else None

(** val parse_expr : nat -> stok list -> (pexpr * stok list) option **)

let rec parse_expr fuel ts =
  match fuel with
  | O -> None
  | S k ->
    (match ts with
     | [] -> None
     | s::r ->
       (match s with
        | SLP ->
          (match r with
           | [] -> None
           | s0::r0 ->
             (match s0 with
              | SWord w ->
                if eqb0 w ('n'::('o'::('t'::[])))
                then (match parse_expr k r0 with
                      | Some p ->
                        let a,l = p in
                        (match l with
                         | [] -> None
                         | s1::r2 ->
                           (match s1 with
                            | SRP -> Some ((PUn (tok_not, a)),r2)
                            | _ -> None))
                      | None -> None)
                else None
              | SOp o ->
                (match op_token o with
                 | Some op ->
                   (match parse_expr k r0 with
                    | Some p ->
                      let a,r2 = p in
                      (match r2 with
                       | [] ->
                         (match parse_expr k r2 with
                          | Some p0 ->
                            let b,l = p0 in
                            (match l with
                             | [] -> None
                             | s1::r3 ->
                               (match s1 with
                                | SRP -> Some ((PBin (op, a, b)),r3)
                                | _ -> None))
                          | None -> None)
                       | s1::r3 ->
                         (match s1 with
                          | SRP ->
                            if Nat.eqb op tok_minus
                            then Some ((PUn (tok_minus, a)),r3)
                            else None
                          | _ ->
                            (match parse_expr k r2 with
                             | Some p0 ->
                               let b,l = p0 in
                               (match l with
                                | [] -> None
                                | s2::r4 ->
                                  (match s2 with
                                   | SRP -> Some ((PBin (op, a, b)),r4)
                                   | _ -> None))
                             | None -> None)))
                    | None -> None)
                 | None -> None)
              | _ -> None))
        | SWord w ->
          if eqb0 w ('t'::('r'::('u'::('e'::[]))))
          then Some ((PBool true),r)
          else if eqb0 w ('f'::('a'::('l'::('s'::('e'::[])))))
               then Some ((PBool false),r)
               else if is_name w then Some ((PIdent w),r) else None
        | SNum z0 -> Some ((PNum z0),r)
        | _ -> None))

(** val parse_ty : stok -> pty option **)

let parse_ty = function
| SWord w ->
  if eqb0 w ('i'::('n'::('t'::[])))
  then Some PTInt
  else if eqb0 w ('b'::('o'::('o'::('l'::[])))) then Some PTBool else None
| _ -> None

(** val parse_stmts :
    nat -> stok list -> (((char list * pty) * pexpr) list * pexpr) option **)

let rec parse_stmts fuel ts =
  match fuel with
  | O -> None
  | S k ->
    (match ts with
     | [] -> None
     | s::r ->
       (match s with
        | SWord kw ->
          (match r with
           | [] ->
             if eqb0 kw ('r'::('e'::('t'::('u'::('r'::('n'::[]))))))
             then (match parse_expr (length r) r with
                   | Some p ->
                     let e,l = p in
                     (match l with
                      | [] -> None
                      | s0::l0 ->
                        (match s0 with
                         | SRB ->
                           (match l0 with
                            | [] -> Some ([],e)
                            | _::_ -> None)
                         | _ -> None))
                   | None -> None)
             else None
           | s0::l ->
             (match s0 with
              | SWord x ->
                (match l with
                 | [] ->
                   if eqb0 kw ('r'::('e'::('t'::('u'::('r'::('n'::[]))))))
                   then (match parse_expr (length r) r with
                         | Some p ->
                           let e,l0 = p in
                           (match l0 with
                            | [] -> None
                            | s1::l1 ->
                              (match s1 with
                               | SRB ->
                                 (match l1 with
                                  | [] -> Some ([],e)
                                  | _::_ -> None)
                               | _ -> None))
                         | None -> None)
                   else None
                 | s1::l0 ->
                   (match s1 with
                    | SColon ->
                      (match l0 with
                       | [] ->
                         if eqb0 kw
                              ('r'::('e'::('t'::('u'::('r'::('n'::[]))))))
                         then (match parse_expr (length r) r with
                               | Some p ->
                                 let e,l1 = p in
                                 (match l1 with
                                  | [] -> None
                                  | s2::l2 ->
                                    (match s2 with
                                     | SRB ->
                                       (match l2 with
                                        | [] -> Some ([],e)
                                        | _::_ -> None)
                                     | _ -> None))
                               | None -> None)
                         else None
                       | t::l1 ->
                         (match l1 with
                          | [] ->
                            if eqb0 kw
                                 ('r'::('e'::('t'::('u'::('r'::('n'::[]))))))
                            then (match parse_expr (length r) r with
                                  | Some p ->
                                    let e,l2 = p in
                                    (match l2 with
                                     | [] -> None
                                     | s2::l3 ->
                                       (match s2 with
                                        | SRB ->
                                          (match l3 with
                                           | [] -> Some ([],e)
                                           | _::_ -> None)
                                        | _ -> None))
                                  | None -> None)
                            else None
                          | s2::r0 ->
                            (match s2 with
                             | SAssign ->
                               if (&&) (eqb0 kw ('l'::('e'::('t'::[]))))
                                    (is_name x)
                               then (match parse_ty t with
                                     | Some ty0 ->
                                       (match parse_expr (length r0) r0 with
                                        | Some p ->
                                          let e,r2 = p in
                                          (match parse_stmts k r2 with
                                           | Some p0 ->
                                             let ls,body = p0 in
                                             Some ((((x,ty0),e)::ls),body)
                                           | None -> None)
                                        | None -> None)
                                     | None -> None)
                               else None
                             | _ ->
                               if eqb0 kw
                                    ('r'::('e'::('t'::('u'::('r'::('n'::[]))))))
                               then (match parse_expr (length r) r with
                                     | Some p ->
                                       let e,l2 = p in
                                       (match l2 with
                                        | [] -> None
                                        | s3::l3 ->
                                          (match s3 with
                                           | SRB ->
                                             (match l3 with
                                              | [] -> Some ([],e)
                                              | _::_ -> None)
                                           | _ -> None))
                                     | None -> None)
                               else None)))
                    | _ ->
                      if eqb0 kw ('r'::('e'::('t'::('u'::('r'::('n'::[]))))))
                      then (match parse_expr (length r) r with
                            | Some p ->
                              let e,l1 = p in
                              (match l1 with
                               | [] -> None
                               | s2::l2 ->
                                 (match s2 with
                                  | SRB ->
                                    (match l2 with
                                     | [] -> Some ([],e)
                                     | _::_ -> None)
                                  | _ -> None))
                            | None -> None)
                      else None))
              | _ ->
                if eqb0 kw ('r'::('e'::('t'::('u'::('r'::('n'::[]))))))
                then (match parse_expr (length r) r with
                      | Some p ->
                        let e,l0 = p in
                        (match l0 with
                         | [] -> None
                         | s1::l1 ->
                           (match s1 with
                            | SRB ->
                              (match l1 with
                               | [] -> Some ([],e)
                               | _::_ -> None)
                            | _ -> None))
                      | None -> None)
                else None))
        | _ -> None))

(** val parse_fun : char list -> pfun option **)

let parse_fun src =
  match lex (S (length0 src)) src with
  | Some l ->
    (match l with
     | [] -> None
     | s::l0 ->
       (match s with
        | SWord kw ->
          (match l0 with
           | [] -> None
           | s0::l1 ->
             (match s0 with
              | SWord name ->
                (match l1 with
                 | [] -> None
                 | s1::l2 ->
                   (match s1 with
                    | SLP ->
                      (match l2 with
                       | [] -> None
                       | s2::l3 ->
                         (match s2 with
                          | SRP ->
                            (match l3 with
                             | [] -> None
                             | s3::l4 ->
                               (match s3 with
                                | SArrow ->
                                  (match l4 with
                                   | [] -> None
                                   | t::l5 ->
                                     (match l5 with
                                      | [] -> None
                                      | s4::r ->
                                        (match s4 with
                                         | SLB ->
                                           if (&&) (eqb0 kw ('f'::('n'::[])))
                                                (is_name name)
                                           then (match parse_ty t with
                                                 | Some ty0 ->
                                                   (match parse_stmts
                                                            (length r) r with
                                                    | Some p ->
                                                      let ls,body = p in
                                                      Some { pf_name = name;
                                                      pf_ret = ty0; pf_lets =
                                                      ls; pf_body = body }
                                                    | None -> None)
                                                 | None -> None)
                                           else None
                                         | _ -> None)))
                                | _ -> None))
                          | _ -> None))
                    | _ -> None))
              | _ -> None))
        | _ -> None))
  | None -> None

(** val digits : nat -> Big_int_Z.big_int -> char list -> char list **)

let rec digits fuel n0 acc =
  match fuel with
  | O -> acc
  | S k ->
    let d =
      (ascii_of_nat
        (add (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
          (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
          (S (S (S (S (S O))))))))))))))))))))))))))))))))))))))))))))))))
          (Z.to_nat
            (Z.modulo n0 (Big_int_Z.mult_int_big_int 2
              ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
              (Big_int_Z.mult_int_big_int 2 Big_int_Z.unit_big_int)))))))::[]
    in
    if Z.ltb n0 (Big_int_Z.mult_int_big_int 2
         ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
         (Big_int_Z.mult_int_big_int 2 Big_int_Z.unit_big_int)))
    then append d acc
    else digits k
           (Z.div n0 (Big_int_Z.mult_int_big_int 2
             ((fun x -> Big_int_Z.succ_big_int (Big_int_Z.mult_int_big_int 2 x))
             (Big_int_Z.mult_int_big_int 2 Big_int_Z.unit_big_int))))
           (append d acc)

(** val z_text : Big_int_Z.big_int -> char list **)

let z_text z0 =
  if Z.ltb z0 Big_int_Z.zero_big_int
  then append ('-'::[])
         (digits (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
           (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
           O)))))))))))))))))))))))))))))))))))))))) (Z.opp z0) [])
  else digits (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
         (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
         O)))))))))))))))))))))))))))))))))))))))) z0 []

(** val binop_text : binop -> char list **)

let binop_text = function
| OpAdd -> 'O'::('p'::('A'::('d'::('d'::[]))))
| OpSub -> 'O'::('p'::('S'::('u'::('b'::[]))))
| OpMul -> 'O'::('p'::('M'::('u'::('l'::[]))))
| OpDiv -> 'O'::('p'::('D'::('i'::('v'::[]))))
| OpMod -> 'O'::('p'::('M'::('o'::('d'::[]))))
| OpEq -> 'O'::('p'::('E'::('q'::[])))
| OpNe -> 'O'::('p'::('N'::('e'::[])))
| OpLt -> 'O'::('p'::('L'::('t'::[])))
| OpLe -> 'O'::('p'::('L'::('e'::[])))
| OpGt -> 'O'::('p'::('G'::('t'::[])))
| OpGe -> 'O'::('p'::('G'::('e'::[])))
| OpAnd -> 'O'::('p'::('A'::('n'::('d'::[]))))
| OpOr -> 'O'::('p'::('O'::('r'::[])))
| OpStrCat -> 'O'::('p'::('S'::('t'::('r'::('C'::('a'::('t'::[])))))))

(** val unop_text : unop -> char list **)

let unop_text = function
| OpNeg -> 'O'::('p'::('N'::('e'::('g'::[]))))
| OpNot -> 'O'::('p'::('N'::('o'::('t'::[]))))
| OpStrLen -> 'O'::('p'::('S'::('t'::('r'::('L'::('e'::('n'::[])))))))
| OpArrayLen ->
  'O'::('p'::('A'::('r'::('r'::('a'::('y'::('L'::('e'::('n'::[])))))))))

(** val quote : char list -> char list **)

let quote s =
  append
    ((ascii_of_nat (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
       (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
       O)))))))))))))))))))))))))))))))))))::[])
    (append s
      ((ascii_of_nat (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
         (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
         O)))))))))))))))))))))))))))))))))))::[]))

(** val core_text : expr -> char list **)

let rec core_text = function
| EInt z0 ->
  append ('('::('E'::('I'::('n'::('t'::(' '::[]))))))
    (append (z_text z0) (')'::[]))
| EBool b ->
  if b
  then '('::('E'::('B'::('o'::('o'::('l'::(' '::('t'::('r'::('u'::('e'::(')'::[])))))))))))
  else '('::('E'::('B'::('o'::('o'::('l'::(' '::('f'::('a'::('l'::('s'::('e'::(')'::[]))))))))))))
| EVar x ->
  append ('('::('E'::('V'::('a'::('r'::(' '::[]))))))
    (append (quote x) (')'::[]))
| EBinOp (o, a, b) ->
  append ('('::('E'::('B'::('i'::('n'::('O'::('p'::(' '::[]))))))))
    (append (binop_text o)
      (append (' '::[])
        (append (core_text a)
          (append (' '::[]) (append (core_text b) (')'::[]))))))
| EUnOp (o, a) ->
  append ('('::('E'::('U'::('n'::('O'::('p'::(' '::[])))))))
    (append (unop_text o) (append (' '::[]) (append (core_text a) (')'::[]))))
| ELet (x, a, b) ->
  append ('('::('E'::('L'::('e'::('t'::(' '::[]))))))
    (append (quote x)
      (append (' '::[])
        (append (core_text a)
          (append (' '::[]) (append (core_text b) (')'::[]))))))
| ELam (x, t, b) ->
  (match t with
   | TUnit ->
     append ('('::('E'::('L'::('a'::('m'::(' '::[]))))))
       (append (quote x)
         (append (' '::('T'::('U'::('n'::('i'::('t'::(' '::[])))))))
           (append (core_text b) (')'::[]))))
   | _ ->
     '<'::('o'::('u'::('t'::('s'::('i'::('d'::('e'::(' '::('F'::('1'::('>'::[]))))))))))))
| _ ->
  '<'::('o'::('u'::('t'::('s'::('i'::('d'::('e'::(' '::('F'::('1'::('>'::[])))))))))))

(** val mval_text : mval -> char list **)

let mval_text = function
| MI z0 -> z_text z0
| MB b ->
  if b
  then 't'::('r'::('u'::('e'::[])))
  else 'f'::('a'::('l'::('s'::('e'::[]))))

(** val hex_val : char -> Big_int_Z.big_int option **)

let hex_val c =
  let n0 = nat_of_ascii c in
  if (&&)
       (Nat.leb (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
         (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
         (S (S (S (S (S O)))))))))))))))))))))))))))))))))))))))))))))))) n0)
       (Nat.leb n0 (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
         (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
         (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
         O))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
  then Some
         (Z.of_nat
           (sub n0 (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
             (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
             (S (S (S (S (S (S (S (S
             O))))))))))))))))))))))))))))))))))))))))))))))))))
  else if (&&)
            (Nat.leb (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
              (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
              (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
              (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
              (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
              O)))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
              n0)
            (Nat.leb n0 (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
              (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
              (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
              (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
              (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
              O)))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
       then Some
              (Z.of_nat
                (sub n0 (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
                  (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
                  (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
                  (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S (S
                  (S (S (S (S (S (S (S (S (S
                  O)))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
       else None

(** val parse_hex : char list -> Big_int_Z.big_int list option **)

let rec parse_hex = function
| [] -> Some []
| a::s0 ->
  (match s0 with
   | [] -> None
   | b::r ->
     (match hex_val a with
      | Some x ->
        (match hex_val b with
         | Some y ->
           (match parse_hex r with
            | Some t ->
              Some
                ((Z.add
                   (Z.mul x (Big_int_Z.mult_int_big_int 2
                     (Big_int_Z.mult_int_big_int 2
                     (Big_int_Z.mult_int_big_int 2
                     (Big_int_Z.mult_int_big_int 2 Big_int_Z.unit_big_int)))))
                   y)::t)
            | None -> None)
         | None -> None)
      | None -> None))

type verdict =
| Accept
| Reject of char list

(** val check_verdict :
    char list -> char list -> char list -> char list list -> verdict **)

let check_verdict src exported hex observed =
  match parse_fun src with
  | Some f ->
    if negb (ptype_fun f)
    then Reject
           ('s'::('o'::('u'::('r'::('c'::('e'::(' '::('d'::('o'::('e'::('s'::(' '::('n'::('o'::('t'::(' '::('t'::('y'::('p'::('e'::('-'::('c'::('h'::('e'::('c'::('k'::(' '::('i'::('n'::(' '::('F'::('1'::[]))))))))))))))))))))))))))))))))
    else (match lower_fun f with
          | Some e ->
            if negb (eqb0 exported (core_text e))
            then Reject
                   ('C'::(' '::('e'::('x'::('p'::('o'::('r'::('t'::('e'::('r'::(' '::('t'::('e'::('x'::('t'::(' '::('d'::('i'::('f'::('f'::('e'::('r'::('s'::(' '::('f'::('r'::('o'::('m'::(' '::('m'::('y'::(' '::('N'::('a'::('n'::('o'::('C'::('o'::('r'::('e'::(' '::('l'::('o'::('w'::('e'::('r'::('i'::('n'::('g'::[])))))))))))))))))))))))))))))))))))))))))))))))))
            else (match parse_hex hex with
                  | Some bytes ->
                    (match decode bytes with
                     | Some c ->
                       (match compile_fun f with
                        | Some c' ->
                          if negb (code_eqb c c')
                          then Reject
                                 ('e'::('m'::('i'::('t'::('t'::('e'::('d'::(' '::('N'::('a'::('n'::('o'::('I'::('S'::('A'::(' '::('d'::('i'::('f'::('f'::('e'::('r'::('s'::(' '::('f'::('r'::('o'::('m'::(' '::('m'::('y'::(' '::('r'::('e'::('f'::('e'::('r'::('e'::('n'::('c'::('e'::(' '::('l'::('o'::('w'::('e'::('r'::('i'::('n'::('g'::[]))))))))))))))))))))))))))))))))))))))))))))))))))
                          else (match zden_body f with
                                | Some v ->
                                  (match run_fun c with
                                   | Some m ->
                                     if negb
                                          (match m with
                                           | MI x ->
                                             (match mval_of v with
                                              | MI y -> Z.eqb x y
                                              | MB _ -> false)
                                           | MB x ->
                                             (match mval_of v with
                                              | MI _ -> false
                                              | MB y -> eqb x y))
                                     then Reject
                                            ('m'::('a'::('c'::('h'::('i'::('n'::('e'::(' '::('m'::('o'::('d'::('e'::('l'::(' '::('d'::('i'::('s'::('a'::('g'::('r'::('e'::('e'::('s'::(' '::('w'::('i'::('t'::('h'::(' '::('N'::('a'::('n'::('o'::('C'::('o'::('r'::('e'::[])))))))))))))))))))))))))))))))))))))
                                     else if negb
                                               (forallb (eqb0 (mval_text m))
                                                 observed)
                                          then Reject
                                                 ('o'::('b'::('s'::('e'::('r'::('v'::('e'::('d'::(' '::('V'::('M'::('/'::('n'::('a'::('t'::('i'::('v'::('e'::(' '::('o'::('u'::('t'::('p'::('u'::('t'::(' '::('d'::('i'::('f'::('f'::('e'::('r'::('s'::(' '::('f'::('r'::('o'::('m'::(' '::('t'::('h'::('e'::(' '::('p'::('r'::('o'::('v'::('e'::('d'::(' '::('v'::('a'::('l'::('u'::('e'::[])))))))))))))))))))))))))))))))))))))))))))))))))))))))
                                          else Accept
                                   | None ->
                                     Reject
                                       ('m'::('a'::('c'::('h'::('i'::('n'::('e'::(' '::('m'::('o'::('d'::('e'::('l'::(' '::('t'::('r'::('a'::('p'::('p'::('e'::('d'::[]))))))))))))))))))))))
                                | None ->
                                  Reject
                                    ('e'::('v'::('a'::('l'::('u'::('a'::('t'::('i'::('o'::('n'::(' '::('l'::('e'::('a'::('v'::('e'::('s'::(' '::('s'::('i'::('g'::('n'::('e'::('d'::(' '::('6'::('4'::('-'::('b'::('i'::('t'::(' '::('r'::('a'::('n'::('g'::('e'::[]))))))))))))))))))))))))))))))))))))))
                        | None ->
                          Reject
                            ('s'::('o'::('u'::('r'::('c'::('e'::(' '::('h'::('a'::('s'::(' '::('n'::('o'::(' '::('r'::('e'::('f'::('e'::('r'::('e'::('n'::('c'::('e'::(' '::('N'::('a'::('n'::('o'::('I'::('S'::('A'::(' '::('l'::('o'::('w'::('e'::('r'::('i'::('n'::('g'::[])))))))))))))))))))))))))))))))))))))))))
                     | None ->
                       Reject
                         ('c'::('o'::('d'::('e'::(' '::('b'::('y'::('t'::('e'::('s'::(' '::('d'::('o'::(' '::('n'::('o'::('t'::(' '::('d'::('e'::('c'::('o'::('d'::('e'::(' '::('i'::('n'::('s'::('i'::('d'::('e'::(' '::('m'::('y'::(' '::('N'::('a'::('n'::('o'::('I'::('S'::('A'::(' '::('f'::('r'::('a'::('g'::('m'::('e'::('n'::('t'::[]))))))))))))))))))))))))))))))))))))))))))))))))))))
                  | None ->
                    Reject
                      ('c'::('o'::('d'::('e'::(' '::('i'::('s'::(' '::('n'::('o'::('t'::(' '::('l'::('o'::('w'::('e'::('r'::('c'::('a'::('s'::('e'::(' '::('b'::('y'::('t'::('e'::(' '::('h'::('e'::('x'::[])))))))))))))))))))))))))))))))
          | None ->
            Reject
              ('s'::('o'::('u'::('r'::('c'::('e'::(' '::('h'::('a'::('s'::(' '::('n'::('o'::(' '::('N'::('a'::('n'::('o'::('C'::('o'::('r'::('e'::(' '::('l'::('o'::('w'::('e'::('r'::('i'::('n'::('g'::[]))))))))))))))))))))))))))))))))
  | None ->
    Reject
      ('s'::('o'::('u'::('r'::('c'::('e'::(' '::('i'::('s'::(' '::('o'::('u'::('t'::('s'::('i'::('d'::('e'::(' '::('m'::('y'::(' '::('F'::('1'::(' '::('s'::('u'::('r'::('f'::('a'::('c'::('e'::(' '::('g'::('r'::('a'::('m'::('m'::('a'::('r'::[])))))))))))))))))))))))))))))))))))))))
