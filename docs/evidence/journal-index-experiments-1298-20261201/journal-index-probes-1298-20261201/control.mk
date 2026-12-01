observer-probe-control: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) /home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/journal-index-probes-1298-20261201/control.c -o /home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/journal-index-probes-1298-20261201/control $(filter-out $(OBJ_DIR)/env.o,$(COMMON_OBJECTS)) $(RUNTIME_OBJECTS) $(LDFLAGS)
