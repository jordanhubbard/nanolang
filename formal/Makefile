COQC = coqc
COQCHK = coqchk
COQFLAGS = -Q . NanoCore

SOURCES = Syntax.v Semantics.v Typing.v Soundness.v Progress.v Determinism.v Equivalence.v EvalFn.v EvalFnTests.v Exhaustiveness.v Contracts.v ProductionBridge.v MachineInt.v
OBJECTS = $(SOURCES:.v=.vo)

all: $(OBJECTS)

Syntax.vo: Syntax.v
	$(COQC) $(COQFLAGS) $<

Semantics.vo: Semantics.v Syntax.vo
	$(COQC) $(COQFLAGS) $<

Typing.vo: Typing.v Syntax.vo
	$(COQC) $(COQFLAGS) $<

Soundness.vo: Soundness.v Syntax.vo Semantics.vo Typing.vo
	$(COQC) $(COQFLAGS) $<

Progress.vo: Progress.v Syntax.vo Semantics.vo Typing.vo
	$(COQC) $(COQFLAGS) $<

Determinism.vo: Determinism.v Syntax.vo Semantics.vo
	$(COQC) $(COQFLAGS) $<

Equivalence.vo: Equivalence.v Syntax.vo Semantics.vo Typing.vo Progress.vo
	$(COQC) $(COQFLAGS) $<

EvalFn.vo: EvalFn.v Syntax.vo Semantics.vo
	$(COQC) $(COQFLAGS) $<

EvalFnTests.vo: EvalFnTests.v EvalFn.vo
	$(COQC) $(COQFLAGS) $<

Exhaustiveness.vo: Exhaustiveness.v Syntax.vo
	$(COQC) $(COQFLAGS) $<

ProductionBridge.vo: ProductionBridge.v Syntax.vo Semantics.vo Typing.vo
	$(COQC) $(COQFLAGS) $<

# I check only my #1287 bridge: it needs Syntax, Semantics and Typing, not
# EvalFn, and fails closed on any axiom or missing named theorem report.
PRODUCTION_BRIDGE_THEOREMS = lower_fun_typed zden_body_eval ranged_words_agree \
	compile_fun_correct fragment_refines check_certificate_sound \
	refuses_unscoped_let_export accepts_let_chain

production-bridge-check: ProductionBridge.vo ProductionBridgeAssumptions.v check_assumptions.sh
	@$(COQC) $(COQFLAGS) ProductionBridgeAssumptions.v > ProductionBridgeAssumptions.log 2>&1 || { cat ProductionBridgeAssumptions.log; exit 1; }
	@cat ProductionBridgeAssumptions.log
	bash check_assumptions.sh ProductionBridgeAssumptions.v ProductionBridgeAssumptions.log $(PRODUCTION_BRIDGE_THEOREMS)
	$(COQCHK) $(COQFLAGS) NanoCore.Syntax NanoCore.Semantics NanoCore.Typing NanoCore.ProductionBridge

MachineInt.vo: MachineInt.v Syntax.vo Semantics.vo ProductionBridge.vo
	$(COQC) $(COQFLAGS) $<

# I check my #1286 machine-integer correspondence: it relates my unchanged Z
# model to admitted 64-bit word and defined-C arithmetic and fails closed on
# any axiom or missing named theorem report.
MACHINE_INT_THEOREMS = quot_repr rem_repr floor_trunc_relation floor_trunc_differ_iff \
	zero_divisor_boundary no_eval_zero_divisor min_neg1_quot min_neg1_rem \
	bounded_arith_correspondence bounded_eval_correspondence \
	bounded_division_mismatch m_div_wraps_quot m_add_exact_iff m_neg_exact_iff

machine-int-check: MachineInt.vo MachineIntAssumptions.v check_assumptions.sh
	@$(COQC) $(COQFLAGS) MachineIntAssumptions.v > MachineIntAssumptions.log 2>&1 || { cat MachineIntAssumptions.log; exit 1; }
	@cat MachineIntAssumptions.log
	bash check_assumptions.sh MachineIntAssumptions.v MachineIntAssumptions.log $(MACHINE_INT_THEOREMS)
	$(COQCHK) $(COQFLAGS) NanoCore.Syntax NanoCore.Semantics NanoCore.Typing NanoCore.ProductionBridge NanoCore.MachineInt

# I regenerate the committed checker extraction in tools/production_bridge.
production-bridge-extract: ProductionBridge.vo ProductionBridgeExtract.v
	cd ../tools/production_bridge && $(COQC) -Q ../../formal NanoCore ../../formal/ProductionBridgeExtract.v

Contracts.vo: Contracts.v Soundness.vo Progress.vo Determinism.vo Equivalence.vo EvalFn.vo
	$(COQC) $(COQFLAGS) $<

# I rebuild the report on every check, reject assumptions, then independently
# recheck libraries. This does not prove production compiler refinement.
check: all check-assumptions
	$(COQCHK) $(COQFLAGS) $(addprefix NanoCore.,$(SOURCES:.v=)) NanoCore.Assumptions

check-assumptions: Assumptions.v $(OBJECTS) check_assumptions.sh
	@$(COQC) $(COQFLAGS) Assumptions.v > Assumptions.log 2>&1 || { cat Assumptions.log; exit 1; }
	@cat Assumptions.log
	bash check_assumptions.sh Assumptions.v Assumptions.log

# ── OCaml Extraction ──────────────────────────────────────────────────
# Extract the computable evaluator to OCaml source code.
# Generated files go to extracted/ and are used by tools/nanocore_ref/.

Extract.vo: Extract.v EvalFn.vo Syntax.vo Semantics.vo
	$(COQC) $(COQFLAGS) -output-directory extracted $<

extract: Extract.vo

# Build the reference interpreter from extracted OCaml code
nanocore-ref: extract
	$(MAKE) -C ../tools/nanocore_ref all

# Install the reference interpreter to bin/
install-ref: nanocore-ref
	$(MAKE) -C ../tools/nanocore_ref install

clean:
	rm -f *.vo *.vok *.vos *.glob .*.aux Assumptions.log ProductionBridgeAssumptions.log MachineIntAssumptions.log
	rm -rf extracted/*.ml extracted/*.mli extracted/*.cmx extracted/*.cmi extracted/*.o

.PHONY: all check check-assumptions clean extract nanocore-ref install-ref production-bridge-check production-bridge-extract machine-int-check
