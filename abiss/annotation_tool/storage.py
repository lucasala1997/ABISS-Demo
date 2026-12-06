"""Campaigns and transactional autosaves in one SQLite file, with every saved revision kept.

A campaign holds one task's items and one session per annotator. The manifest of a campaign is
{format, task, revision, created_at, assignment, metadata, rounds}; the assignment holds the
items (tasks.entries) and a session holds the annotator's compact records. Every save of a
session also goes to the history table, so that no earlier revision is lost.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

from . import tasks


def now():
    return datetime.now(timezone.utc).isoformat()


class Store:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS campaigns (name TEXT PRIMARY KEY, manifest TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS sessions (campaign TEXT, annotator TEXT, revision INTEGER NOT NULL,
                    records TEXT NOT NULL, PRIMARY KEY(campaign, annotator));
                CREATE TABLE IF NOT EXISTS history (id INTEGER PRIMARY KEY, at TEXT NOT NULL,
                    campaign TEXT NOT NULL, annotator TEXT, revision INTEGER, payload TEXT NOT NULL);
            ''')

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        try:
            with db:
                yield db
        finally:
            db.close()

    def names(self):
        """The campaigns of the tasks in this store, by name."""
        with self.connect() as db:
            return [name for name, manifest in db.execute('SELECT name, manifest FROM campaigns ORDER BY name')
                    if json.loads(manifest).get('format') == tasks.CAMPAIGN_FORMAT]

    def annotators(self, name):
        with self.connect() as db:
            return [r[0] for r in db.execute('SELECT annotator FROM sessions WHERE campaign=? ORDER BY annotator', (name,))]

    def manifest(self, name):
        with self.connect() as db:
            return self._manifest(db, name)

    def _manifest(self, db, name):
        row = db.execute('SELECT manifest FROM campaigns WHERE name=?', (name,)).fetchone()
        if row is None:
            raise ValueError('Unknown campaign')
        manifest = tasks.parse_json(row[0])
        if manifest.get('format') != tasks.CAMPAIGN_FORMAT:
            raise ValueError(f'{name} is not a campaign of this tool')
        tasks.index_records(manifest['assignment'])
        return manifest

    def create(self, name, task, assignment, annotators, metadata):
        """Create a campaign of one task, with a blank session for each annotator."""
        if not isinstance(name, str) or not name.strip() or not assignment or not annotators:
            raise ValueError('A campaign needs a name, items, and at least one annotator')
        if task not in tasks.TASKS:
            raise ValueError(f'Unknown task {task!r}')
        if any(not isinstance(a, str) or not a.strip() for a in annotators) or len(set(annotators)) != len(annotators):
            raise ValueError('Each annotator needs its own, non-empty name')
        clean = [tasks.blank_record(entry) for entry in assignment]
        if any(entry['task'] != task for entry in clean):
            raise ValueError('Every item of a campaign belongs to its task')
        blank = tasks.merge_annotations(clean, [])
        manifest = dict(format=tasks.CAMPAIGN_FORMAT, task=task, revision=1, created_at=now(), assignment=clean,
                        metadata=metadata, rounds=[])
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            try:
                db.execute('INSERT INTO campaigns VALUES (?,?)', (name, json.dumps(manifest)))
            except sqlite3.IntegrityError as exc:
                raise ValueError('A campaign with this name already exists') from exc
            for annotator in annotators:
                db.execute('INSERT INTO sessions VALUES (?,?,?,?)', (name, annotator, 1, json.dumps(blank)))
                db.execute('INSERT INTO history(at,campaign,annotator,revision,payload) VALUES (?,?,?,?,?)',
                           (now(), name, annotator, 1, json.dumps(blank)))

    def add_annotator(self, name, annotator):
        if not isinstance(annotator, str) or not annotator.strip():
            raise ValueError('Annotator name cannot be empty')
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            manifest = self._manifest(db, name)
            blank = tasks.merge_annotations(manifest['assignment'], [])
            try:
                db.execute('INSERT INTO sessions VALUES (?,?,?,?)', (name, annotator, 1, json.dumps(blank)))
            except sqlite3.IntegrityError as exc:
                raise ValueError('This annotator already exists') from exc

    def load_session(self, name, annotator):
        with self.connect() as db:
            db.execute('BEGIN')
            manifest = self._manifest(db, name)
            saved = db.execute('SELECT revision,records FROM sessions WHERE campaign=? AND annotator=?',
                               (name, annotator)).fetchone()
            if saved is None:
                raise ValueError('Unknown annotator')
            merged = tasks.merge_annotations(manifest['assignment'], tasks.parse_json(saved[1]))
            return merged, saved[0]

    def save_session(self, name, annotator, rows, expected_revision):
        """Save the annotator's records, unless another browser session saved first."""
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            manifest = self._manifest(db, name)
            tasks.index_records(rows)
            rows = tasks.normalize_records(rows, manifest['assignment'])
            saved = db.execute('SELECT revision,records FROM sessions WHERE campaign=? AND annotator=?',
                               (name, annotator)).fetchone()
            if saved is None or saved[0] != expected_revision:
                raise ValueError('Progress changed in another browser session; download your work, then reload')
            if rows == tasks.parse_json(saved[1]):
                return expected_revision
            revision = expected_revision + 1
            payload = json.dumps(rows, ensure_ascii=False, allow_nan=False)
            db.execute('UPDATE sessions SET revision=?, records=? WHERE campaign=? AND annotator=?',
                       (revision, payload, name, annotator))
            db.execute('INSERT INTO history(at,campaign,annotator,revision,payload) VALUES (?,?,?,?,?)',
                       (now(), name, annotator, revision, payload))
            return revision

    def export(self, name, annotator, rows=None):
        if rows is None:
            rows, _ = self.load_session(name, annotator)
        return tasks.export(name, annotator, self.manifest(name), rows, now())

    def progress(self, name, annotator):
        """Return the annotator's complete items, assigned items and saved revision."""
        rows, revision = self.load_session(name, annotator)
        manifest = self.manifest(name)
        done = sum(tasks.is_complete(r, e) for r, e in zip(rows, manifest['assignment']))
        return done, len(rows), revision
