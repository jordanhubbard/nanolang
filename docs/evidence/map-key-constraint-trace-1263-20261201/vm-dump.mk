.PHONY: __prefix_vm_dump
__prefix_vm_dump:
	@/usr/bin/python3 /home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/map-key-constraint-trace-1263-20261201/vm-dump.py "$(CC)" "$(CFLAGS)" "$(NANOVM_OBJECTS) $(NANOISA_OBJECTS) $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(OBJ_DIR)/nanovm/vmd_protocol.o $(OBJ_DIR)/nanovm/vmd_client.o $(OBJ_DIR)/nanovm/main.o $(FILE_CLI_OBJECT) $(FILE_PUBLIC_LIBRARY) lib/libnano_socket_runtime.a lib/libnano_services_runtime.a lib/libnano_websocket_runtime.a" "$(LDFLAGS) $(EXPORT_DYNAMIC_LDFLAGS)"
