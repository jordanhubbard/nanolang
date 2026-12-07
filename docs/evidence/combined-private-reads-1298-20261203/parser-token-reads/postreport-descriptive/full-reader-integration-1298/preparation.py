"""I wire the qualified seven preparation gates to one actual byte transaction."""
from dataclasses import dataclass, fields

from .contracts import canonical, need, reference, sha

MIB = 1024 ** 2
DOCS = ('roles', 'bootstrap', 'provider_custody', 'selected_toolchain', 'source_custody', 'resource-admission')
DOC_LIMITS = (16 * MIB, 16 * MIB, MIB, MIB, 32 * MIB, MIB)
LABELS = ('live', 'wrong-parent', 'nonfatal', 'alarm', 'forced', 'held-writer', 'product')
HELPERS = ('query_identity', 'owned_fixture', 'owned_held_writer')
GROUPS = (('helpers', ('query_identity', 'owned_fixture')), ('held-helper', ('owned_held_writer',)))
COMMAND_KEYS = tuple(group + ':' + name for group, helpers in GROUPS for name in
                     ('compiler-version', 'compiler-resources',
                      *(item for helper in helpers for item in (helper + '-dependencies', helper + '-build'))))
SOURCE_DATA = (('commit', 'reader-original-product.commit.txt'),
               ('catalog', 'reader-source-catalog.json'),
               ('bootstrap-policy', 'reader-source-provider-sources.json'),
               ('restoration-policy', 'reader-admission-restore-policy.json'))


@dataclass(frozen=True, slots=True)
class PreparationRelations:
    references: tuple
    component_order: tuple
    source_records: int
    tree_rows: int
    tree_oid: str
    provider_run: int
    provider_job: int
    provider_artifact: int
    provider_conclusion: str
    restored_files: int
    restored_bytes: int
    resource_documents: int
    resource_refreshes: int
    helper_commands: int
    helper_streams: int
    helper_images: int
    untransported_source_paths: tuple
    child_obligations: tuple
    reported_preparation_composed: bool = True
    source_content_transport_checked: bool = False
    source_host_authenticated: bool = False
    independent_full_reader_checked: bool = False
    native_execution: bool = False


def verify_preparation(prep, trusted_data, session, prepared_raw, *, persistent_bytes):
    fixed = {name: trusted_data.verified_bytes(filename) for name, filename in SOURCE_DATA}
    specs = []
    def add(role, relative, limit):
        ref = session.ref('prep-read:' + role, relative, limit)
        specs.append(ref)
        return ref.role
    docs = [(name, add('doc:' + name, 'fixed-preparation/inputs/' + name + '.json', limit))
            for name, limit in zip(DOCS, DOC_LIMITS)]
    tree = add('tree', 'fixed-preparation/inputs/provider-source-tree.txt', 256 * MIB)
    generated = add('index', 'fixed-preparation/inputs/generated-index.json', 63328)
    provider = [(name, add('provider:' + name, 'entry-inputs/' + filename, limit)) for name, filename, limit in
                (('zip', 'provider.zip', 73993603), ('metadata', 'provider-metadata.json', MIB),
                 ('job', 'provider-job.json', MIB))]
    admission = [('restore-intent', add('intent', 'fixed-preparation/restore-intent.json', MIB)),
                 ('original-resources', add('original-resources', 'fixed-preparation/admission.json', MIB)),
                 *((name, add('resource:' + name, 'resources/' + name + '/admission.json', MIB))
                   for name in LABELS)]
    resolutions = []
    images = []
    for helper in HELPERS:
        folder = 'held-helper' if helper == 'owned_held_writer' else 'helpers'
        base = 'fixed-preparation/' + folder + '/' + helper
        images.append((helper, add('image:' + helper, base, 64 * MIB)))
        for name, suffix in (('preprocess', 'before'), ('compile', 'after')):
            key = helper + ':' + name
            resolutions.append((key, add('dep:' + key, base + '.' + suffix + '.d', 8 * MIB),
                                add('resolution:' + key, base + '.' + suffix + '.resolution.json', 32 * MIB)))
    commands = []
    for key in COMMAND_KEYS:
        group, name = key.split(':')
        base = 'fixed-preparation/' + group + '/' + name
        label = name.replace('_', '-')
        commands.append((key, add('command:' + key, base + '/command.json', 16 * MIB),
                         add('owner:' + key, base + '/manifest.json', 32 * MIB),
                         add('stdout:' + key, base + '/capture/' + label + '.stdout', 8 * MIB),
                         add('stderr:' + key, base + '/capture/' + label + '.stderr', 8 * MIB)))
    resources = [(name, add('compiler-resource:' + name,
                           'fixed-preparation/' + name + '/compiler-resource-resolution.json', 65536))
                 for name, _ in GROUPS]
    with session.stage(tuple(specs), persistent_bytes=persistent_bytes + sum(map(len, fixed.values()))) as stage:
        source = (('tree', stage.read(tree)), ('commit', fixed['commit']), ('catalog', fixed['catalog']),
                  ('bootstrap-policy', fixed['bootstrap-policy']), ('generated-index', stage.read(generated)),
                  ('restoration-policy', fixed['restoration-policy']))
        result = prep.callable('reader_preparation', 'verify')(
            prepared_raw, tuple((name, stage.read(role)) for name, role in docs), session.rows, source,
            tuple((name, stage.read(role)) for name, role in provider),
            tuple((name, stage.read(role)) for name, role in admission),
            tuple((name, stage.read(raw), stage.read(receipt)) for name, raw, receipt in resolutions),
            tuple((name, stage.read(receipt), stage.read(owner), stage.read(out), stage.read(err))
                  for name, receipt, owner, out, err in commands),
            tuple((name, stage.read(role)) for name, role in resources),
            tuple((name, stage.read(role)) for name, role in images))
        need(type(result) is prep.callable('reader_preparation', 'Result'))
        for field in fields(result):
            if field.type is bool:
                need(type(getattr(result, field.name)) is bool and
                     getattr(result, field.name) is (field.name == 'partial_composition'))
        need(result.inventory_sha256 == sha(canonical(session.rows)))
        need(tuple(name for name, child in result.components) ==
             ('inputs', 'helper_resolutions', 'helper_commands', 'restoration', 'resources', 'provider', 'source'))
        refs = []
        for child in result.references:
            need(type(child) is prep.callable('reader_roots', 'Reference'))
            refs.append(reference('prep:' + child.role, child.path, child.bytes, child.sha256))
        summary = PreparationRelations(tuple(refs), tuple(name for name, _ in result.components),
            result.original_source_records, result.original_tree_rows, result.original_tree_oid,
            result.original_provider_run, result.original_provider_job, result.original_provider_artifact,
            result.original_provider_conclusion, result.original_restored_files, result.original_restored_bytes,
            result.resource_documents, result.resource_refreshes, result.helper_command_documents,
            result.helper_stream_documents, result.helper_image_documents,
            result.untransported_source_paths, result.semantic_obligations)
    # I bind explicitly schema-derived copies (tools/SDK/source images/bundle
    # data) through the same index/final verify, never by executing their bytes.
    for ref in refs:
        session.bind_opaque(ref)
    return summary
