"""Shared fixtures: the tiny shop database, the fixture files and the Streamlit app in package mode."""
import json
from pathlib import Path
import sqlite3

import pytest

import annotation_tool
from annotation_tool import app, database, tasks
from annotation_tool.storage import Store

TOOL = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).with_name('fixtures')
# The tests must exercise this folder's package, not another copy of annotation_tool on the path.
assert Path(annotation_tool.__file__).resolve().parent == TOOL, annotation_tool.__file__


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def fixture(name):
    return load(FIXTURES / name)


def make_database(root):
    """Write the shop database of shop.sql as <root>/bird_dev/shop/shop.sqlite."""
    path = root / 'bird_dev' / 'shop' / 'shop.sqlite'
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as db:
        db.executescript((FIXTURES / 'shop.sql').read_text(encoding='utf-8'))
    db.close()
    return path


@pytest.fixture
def shop(tmp_path, monkeypatch):
    """The database roots of the tests, with the shop database in bird_dev."""
    make_database(tmp_path / 'databases')
    monkeypatch.setattr(database, 'ROOTS', {'bird_dev': tmp_path / 'databases' / 'bird_dev',
                                            'spider_test': tmp_path / 'databases' / 'spider_test'})
    app.schema_data.clear()
    return tmp_path / 'databases'


def question_files():
    return {'bird_dev': FIXTURES / 'questions_bird_dev.json'}


def make_campaign(path, task, items, annotators=('ann',), metadata=None, datasets=None):
    """A campaign of the fixture items in a store at path."""
    entries = tasks.entries(task, items, datasets)
    store = Store(path)
    store.create(f'test-{task}', task, entries, list(annotators), metadata or {})
    return store, entries


def run_app():
    from annotation_tool.app import main
    main()


def button(at, label):
    return next(b for b in at.button if b.label == label)
