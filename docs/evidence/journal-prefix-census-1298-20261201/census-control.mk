census-observer-control: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) /home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/journal-prefix-census-1298-20261201/census-control.c -o /home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/journal-prefix-census-1298-20261201/census-control $(filter-out $(OBJ_DIR)/env.o,$(COMMON_OBJECTS)) $(RUNTIME_OBJECTS) $(LDFLAGS)
