.PHONY: __observer_counter_control
__observer_counter_control: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)
	$(CC) $(CFLAGS) -o /home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/final-resource-counts-1298-20261201/counter-control /home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/final-resource-counts-1298-20261201/control.c $(filter-out $(OBJ_DIR)/env.o,$(COMMON_OBJECTS)) $(RUNTIME_OBJECTS) $(LDFLAGS)
