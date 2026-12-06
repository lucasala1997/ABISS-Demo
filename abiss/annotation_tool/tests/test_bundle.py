"""An annotator's package: the tool, the guides, the needed databases and only that annotator's progress."""
import json
import zipfile

from annotation_tool import bundle, database
from annotation_tool.storage import Store
from annotation_tool.tests.conftest import fixture, make_campaign
from annotation_tool.tests.guide_text import output_keys


def test_bundle_packages_a_campaign_with_its_databases(shop, tmp_path):
    items = fixture('quality_items.json')
    store, _ = make_campaign(tmp_path / 'coordinator.sqlite3', 'quality', items, annotators=['alice', 'bob'])
    rows, revision = store.load_session('test-quality', 'bob')
    rows[0]['judgment']['type_from_text'] = 'answerable'
    store.save_session('test-quality', 'bob', rows, revision)  # another annotator's work stays out
    path = bundle.build_bundle(store, 'test-quality', 'alice', tmp_path / 'alice.zip')
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        assert {name for name in names if name.endswith('.sqlite')} == {bundle.database_member('bird_dev', 'shop')}
        assert {'annotation_tool/tasks.py', 'annotation_tool/rubrics.py', 'annotation_tool/taxonomy.json',
                'annotation_tool/guides/guide_quality.md', 'README.txt', 'app.py', 'requirements.txt'} <= names
        assert not any(name.startswith('annotation_tool/tests/') for name in names)
        assert json.loads(archive.read('annotation_tool/client.json')) == {'campaign': 'test-quality', 'annotator': 'alice'}
        receipt = json.loads(archive.read('bundle_manifest.json'))
        assert receipt['task'] == 'quality' and receipt['assigned'] == len(items)
        snapshot = json.loads(archive.read('saved_annotations/alice_records.json'))
        assert [list(j) for j in snapshot] == [output_keys('quality') + ['annotator', 'first_saved_at', 'last_saved_at']] * len(items)
        archive.extractall(tmp_path / 'package')
    copy = Store(tmp_path / 'package/annotation_tool/workspace/campaigns.sqlite3')
    assert copy.annotators('test-quality') == ['alice'] and copy.progress('test-quality', 'alice')[:2] == (0, len(items))
    with copy.connect() as db:
        assert db.execute('SELECT DISTINCT annotator FROM history').fetchall() == [('alice',)]
    # In the package, without a machine file, the tool finds the database in the package's own data/ folder.
    packaged = tmp_path / 'package' / database.PACKAGE_FOLDERS['bird_dev'] / 'shop' / 'shop.sqlite'
    assert packaged.is_file() and packaged.read_bytes() == database.database_file('bird_dev', 'shop').read_bytes()
