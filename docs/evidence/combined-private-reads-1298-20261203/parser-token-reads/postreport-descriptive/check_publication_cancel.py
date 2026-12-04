"""I model a primary publication cancellation plus a temporary-unlink failure."""
import importlib.util
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('publication_cancel_owner',BASE/'controller_owner.py')
o=importlib.util.module_from_spec(spec);spec.loader.exec_module(o)


def main():
    owner=object.__new__(o.OwnedPump);owner._manifest=dict(kind='modeled_payload')
    primary=KeyboardInterrupt('modeled publication interrupt');caught=None
    with tempfile.TemporaryDirectory(prefix='publication-cancel-') as root:
        with patch.object(o.os,'link',side_effect=primary),patch.object(o.Path,'unlink',side_effect=OSError('modeled unlink failure')):
            try:owner._publish(Path(root)/'manifest.json')
            except BaseException as error:caught=error
        if caught is not primary:raise RuntimeError(('I lost primary publication cancellation.',type(caught).__name__))
        if 'modeled unlink failure' not in owner._manifest_storage.get('temporary_cleanup_error',''):
            raise RuntimeError('I lost the secondary publication cleanup evidence.')
    print(json.dumps(dict(kind='publication_primary_cancellation_data_control',count=1,
        controls=[dict(name='primary publication cancellation survives temporary-unlink failure',passed=True)],
        native_execution=False,release_accepted=False),indent=2))


if __name__=='__main__':main()
