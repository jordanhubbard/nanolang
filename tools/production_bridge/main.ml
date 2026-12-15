(* I run my Coq-extracted #1287 certificate checker (Production_bridge).
   I only read files and convert OCaml strings to the extracted char lists;
   every acceptance decision is made by check_verdict.

   production-bridge-check --token-table
   production-bridge-check SOURCE EXPORT CODE [OBSERVED ...]
     SOURCE    file holding exactly one F1 function declaration
     EXPORT    file holding the C exporter's S-expression (one line)
     CODE      file holding the function's code bytes as lowercase hex
     OBSERVED  files each holding one observed VM/native output line *)

let explode s = List.init (String.length s) (String.get s)
let implode cs = String.of_seq (List.to_seq cs)

let rec nat_to_int = function
  | Production_bridge.O -> 0
  | Production_bridge.S n -> 1 + nat_to_int n

let read path =
  let ic = open_in_bin path in
  let n = in_channel_length ic in
  let s = really_input_string ic n in
  close_in ic;
  s

(* I drop exactly one trailing newline: the producers print one line. *)
let line path =
  let s = read path in
  let n = String.length s in
  if n > 0 && s.[n - 1] = '\n' then String.sub s 0 (n - 1) else s

let () =
  match Array.to_list Sys.argv with
  | [_; "--token-table"] ->
      List.iter
        (fun (name, value) -> Printf.printf "%s %d\n" (implode name) (nat_to_int value))
        Production_bridge.token_table
  | _ :: source :: export :: code :: observed ->
      let verdict =
        Production_bridge.check_verdict
          (explode (read source)) (explode (line export)) (explode (line code))
          (List.map (fun p -> explode (line p)) observed)
      in
      (match verdict with
       | Production_bridge.Accept -> print_endline "ACCEPT"; exit 0
       | Production_bridge.Reject why ->
           print_endline ("REJECT: " ^ implode why); exit 1)
  | _ ->
      prerr_endline "usage: production-bridge-check --token-table | SOURCE EXPORT CODE [OBSERVED ...]";
      exit 2
