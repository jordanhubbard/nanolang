(** I extract my #1287 certificate checker.  Extraction, the OCaml runtime and
    zarith stay in my trusted base; the checker's acceptance meaning is
    [check_certificate_sound] in ProductionBridge.v. *)
From NanoCore Require Import ProductionBridge.
From Stdlib Require Extraction.
From Stdlib Require ExtrOcamlBasic.
From Stdlib Require ExtrOcamlString.
From Stdlib Require ExtrOcamlZBigInt.

Extraction Language OCaml.
Extract Inductive bool => "bool" [ "true" "false" ].
Extract Inductive list => "list" [ "[]" "(::)" ].
Extract Inductive prod => "( * )" [ "(,)" ].
Extract Inductive option => "option" [ "Some" "None" ].

Extraction "production_bridge.ml" check_verdict token_table.
