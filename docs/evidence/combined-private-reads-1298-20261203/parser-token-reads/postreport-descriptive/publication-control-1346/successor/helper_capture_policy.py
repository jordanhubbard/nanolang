"""I state provisional preparatory capture refusal bounds, not native coverage."""
MAX_STREAM=8*1024**2
MAX_MANIFEST=32*1024**2
MAX_COMMAND_RECEIPT=16*1024**2
MAX_RESOURCE_RECEIPT=65536
MAX_HELPER_IMAGE=64*1024**2
MAX_TICKS=131072
GROUPS=(('helpers',('query_identity','owned_fixture')),('held-helper',('owned_held_writer',)))
COMMAND_KEYS=tuple(group+':'+name for group,helpers in GROUPS for name in ('compiler-version','compiler-resources',*[item for helper in helpers for item in (helper+'-dependencies',helper+'-build')]))
