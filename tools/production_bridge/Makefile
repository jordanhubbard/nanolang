# I build my #1287 certificate checker from the committed Coq extraction.
# Regenerate production_bridge.ml{,i} with `make -C formal production-bridge-extract`.
OCAMLFIND ?= ocamlfind
OUT ?= ../../obj/production_bridge
TARGET = $(OUT)/production-bridge-check

all: $(TARGET)

$(TARGET): production_bridge.mli production_bridge.ml main.ml
	mkdir -p $(OUT)/ml
	cp production_bridge.mli production_bridge.ml main.ml $(OUT)/ml/
	cd $(OUT)/ml && $(OCAMLFIND) ocamlopt -package zarith -linkpkg \
		production_bridge.mli production_bridge.ml main.ml -o ../production-bridge-check

clean:
	rm -rf $(OUT)/ml $(TARGET)

.PHONY: all clean
