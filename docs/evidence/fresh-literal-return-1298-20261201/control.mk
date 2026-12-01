FRESH_Q := /home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/fresh-literal-return-1298-20261201
FRESH_COMMON = $(filter-out $(OBJ_DIR)/eval.o $(OBJ_DIR)/env.o $(OBJ_DIR)/eval/eval_io.o $(OBJ_DIR)/eval/carrier_values.o,$(COMMON_OBJECTS)) $(OBJ_DIR)/env_frame_metadata_test.o $(OBJ_DIR)/eval_io_faults.o $(FRESH_Q)/carrier-values-metadata.o $(RUNTIME_OBJECTS)
.PHONY: __fresh_controls
__fresh_controls: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/test_interpreter_ffi_native.so $(OBJ_DIR)/eval_io_faults.o $(OBJ_DIR)/eval_frame_metadata_test.o $(OBJ_DIR)/env_frame_metadata_test.o
	$(CC) $(CFLAGS) -include tests/support/eval_frame_metadata.h -c src/eval/carrier_values.c -o $(FRESH_Q)/carrier-values-metadata.o
	$(CC) $(CFLAGS) -Isrc -Dclock_gettime=nano_test_clock_gettime -include tests/support/eval_frame_metadata.h -c $(FRESH_Q)/original-eval.c -o $(FRESH_Q)/baseline-eval.o
	$(CC) $(CFLAGS) -o $(FRESH_Q)/control-baseline $(FRESH_Q)/control.c $(FRESH_COMMON) $(FRESH_Q)/baseline-eval.o $(LDFLAGS)
	$(CC) $(CFLAGS) -o $(FRESH_Q)/control-candidate $(FRESH_Q)/control.c $(FRESH_COMMON) $(OBJ_DIR)/eval_frame_metadata_test.o $(LDFLAGS)
