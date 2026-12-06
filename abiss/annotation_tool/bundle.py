"""Package one annotator's copy of a campaign as a ZIP, with only their own progress.

The package holds the tool, the guides, the campaign with its items, the SQLite databases that the
items read (under the package's own data/ folder), and the annotator's session. The annotator
installs the requirements into their own Python (see README.md).
"""
import json
from pathlib import Path
import re
import tempfile
import zipfile

from . import database, tasks
from .storage import Store

TOOL = Path(__file__).resolve().parent
REPOSITORY_LICENSE = TOOL.parent / 'LICENSE'
# The modules and data that the annotation interface needs.
APPLICATION = ('__init__.py', 'app.py', 'database.py', 'rubrics.py', 'storage.py', 'tasks.py', 'taxonomy.py',
               'taxonomy.json')


def database_member(dataset, db_id):
    """Where a database lies inside a package: <folder of its dataset>/<db_id>/<db_id>.sqlite."""
    folder = database.PACKAGE_FOLDERS.get(dataset, f'data/databases/{dataset}')
    return f'{folder}/{db_id}/{db_id}.sqlite'


def build_bundle(store, campaign, annotator, destination):
    """Write the package of one annotator; the destination file must not exist yet."""
    destination = Path(destination)
    manifest = store.manifest(campaign)
    rows, _ = store.load_session(campaign, annotator)
    members = {'annotation_tool/' + name: TOOL / name for name in APPLICATION}
    members.update({f'annotation_tool/guides/{path.name}': path for path in sorted((TOOL / 'guides').glob('*.md'))})
    members['README.txt'] = TOOL / 'ANNOTATOR_README.txt'
    if REPOSITORY_LICENSE.is_file():
        members['LICENSE'] = REPOSITORY_LICENSE
    databases = {}
    for dataset, db_id in sorted({(e['dataset'], e['item']['db_id']) for e in manifest['assignment']}):
        path = database.database_file(dataset, db_id)
        if not path.is_file():
            raise ValueError(f'Missing database: {db_id}')
        member = database_member(dataset, db_id)
        members[member] = path
        databases[member] = {'dataset': dataset, 'db_id': db_id}
    # The annotator's own Python: python3 -m pip install -r requirements.txt; python3 -m streamlit run app.py
    members['app.py'] = TOOL / 'streamlit_entry.py'
    members['requirements.txt'] = TOOL / 'requirements-system-python.txt'
    members['.streamlit/config.toml'] = TOOL / 'client-config.toml'
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='abiss-annotator-') as temporary:
        session_path = Path(temporary) / 'campaigns.sqlite3'
        private = Store(session_path)
        private.create(campaign, manifest['task'], manifest['assignment'], [annotator], manifest['metadata'])
        with private.connect() as db:
            db.execute('UPDATE campaigns SET manifest=? WHERE name=?', (json.dumps(manifest), campaign))
        private.save_session(campaign, annotator, rows, 1)
        members['annotation_tool/workspace/campaigns.sqlite3'] = session_path
        saved_name = re.sub(r'[^a-zA-Z0-9_-]', '_', annotator) or 'annotator'
        saved_path = Path(temporary) / 'saved.json'
        saved_path.write_text(json.dumps(private.export(campaign, annotator), indent=2, ensure_ascii=False))
        members[f'saved_annotations/{saved_name}.json'] = saved_path
        records_path = Path(temporary) / 'records.json'
        records_path.write_text(json.dumps(tasks.judgments(manifest['task'], rows, annotator), indent=2,
                                           ensure_ascii=False))
        members[f'saved_annotations/{saved_name}_records.json'] = records_path
        client_path = Path(temporary) / 'client.json'
        client_path.write_text(json.dumps({'campaign': campaign, 'annotator': annotator}))
        members['annotation_tool/client.json'] = client_path
        complete, assigned, _ = store.progress(campaign, annotator)
        receipt = {'format': 'abiss-annotator-bundle-v1', 'campaign': campaign, 'annotator': annotator,
                   'task': manifest['task'], 'assigned': assigned, 'complete': complete,
                   'databases': databases}
        # Exclusive creation prevents overwriting an earlier delivered package.
        with zipfile.ZipFile(destination, 'x', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for member, path in sorted(members.items()):
                archive.write(path, member)
            archive.writestr('bundle_manifest.json', json.dumps(receipt, indent=2))
    return destination
