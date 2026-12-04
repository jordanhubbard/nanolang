# I add diagnostic targets; the tracked product Makefile stays unchanged.
# My hosted controller supplies absolute paths without whitespace and admits
# the final expanded plain link before invoking nq-build-observers.
define nq_link_values
CC=$(CC)
CFLAGS=$(CFLAGS)
LDFLAGS=$(LDFLAGS)
OBJECTS=$(COMPILER_OBJECTS)
OBJ_DIR=$(OBJ_DIR)
endef

.PHONY: nq-capture-link nq-build-observers
nq-capture-link:
	$(file >$(NQ_LINK_CAPTURE),$(nq_link_values))
	@:

nq-build-observers: $(NQ_OUT)/syntax-observer $(NQ_OUT)/observed-compiler

$(NQ_OUT)/observer_main.o: $(NQ_OBSERVER_DIR)/observer_main.c
	$(CC) $(CFLAGS) -c $< -o $@

$(NQ_OUT)/observer_log.o: $(NQ_OBSERVER_DIR)/observer_log.c $(NQ_OBSERVER_DIR)/observer_log.h
	$(CC) $(CFLAGS) -I$(NQ_OBSERVER_DIR) -c $< -o $@

$(NQ_OUT)/observed_main.o: $(NQ_OUT)/observed_main.c $(NQ_OBSERVER_DIR)/observer_log.h
	$(CC) $(CFLAGS) -include $(NQ_OBSERVER_DIR)/observer_log.h -c $< -o $@

$(NQ_OUT)/observed_typechecker.o: $(NQ_OUT)/observed_typechecker.c $(NQ_OBSERVER_DIR)/observer_log.h
	$(CC) $(CFLAGS) -include $(NQ_OBSERVER_DIR)/observer_log.h -c $< -o $@

$(NQ_OUT)/syntax-observer: $(COMPILER_OBJECTS) $(NQ_OUT)/observer_main.o
	$(CC) $(CFLAGS) -o $@ $(filter-out $(OBJ_DIR)/main.o,$(COMPILER_OBJECTS)) $(NQ_OUT)/observer_main.o $(LDFLAGS)

$(NQ_OUT)/observed-compiler: $(COMPILER_OBJECTS) $(NQ_OUT)/observed_main.o $(NQ_OUT)/observed_typechecker.o $(NQ_OUT)/observer_log.o
	$(CC) $(CFLAGS) -o $@ $(foreach nq_object,$(COMPILER_OBJECTS),$(if $(filter $(OBJ_DIR)/main.o,$(nq_object)),$(NQ_OUT)/observed_main.o,$(if $(filter $(OBJ_DIR)/typechecker.o,$(nq_object)),$(NQ_OUT)/observed_typechecker.o,$(nq_object)))) $(NQ_OUT)/observer_log.o $(LDFLAGS)
