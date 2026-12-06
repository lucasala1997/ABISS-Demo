"""Items, records and exports of the three tasks, on the fixtures in tests/fixtures/."""
from copy import deepcopy
from hashlib import sha256
import sqlite3

import pytest

from annotation_tool import database, tasks
from annotation_tool.tests.conftest import FIXTURES, fixture, make_campaign, question_files
from annotation_tool.tests.guide_text import guide, numbered, output_keys, section

EXTRA = ['annotator', 'first_saved_at', 'last_saved_at']


# --- Question quality: the fields that apply to each kind of question

def test_quality_fields_that_do_not_apply_are_null_and_not_asked(shop):
    scopes = {key: scope for key, (scope, _) in numbered(section(guide('quality'), 'The judgments')).items()}
    kinds = {None: set(tasks.KINDS), 'answerable and ambiguous': {'answerable', 'ambiguous'},
             'ambiguous only': {'ambiguous'}, 'unanswerable only': {'unanswerable'}}
    items = fixture('quality_items.json')
    assert {item['question_type'] for item in items} == set(tasks.KINDS)
    assert 'Improper Question' in {item['category'] for item in items}
    for item in items:
        entry = tasks.entries('quality', [item])[0]
        record = tasks.session_record(entry)
        asked, auto = tasks.plan('quality', item, record['judgment'])
        # type_from_text is asked for every item, first.
        expected = [key for key, scope in scopes.items() if item['question_type'] in kinds[scope]]
        if item['category'] == 'Improper Question':  # "Use null for Improper Question"
            expected.remove('realistic')
        assert asked == expected and asked[0] == 'type_from_text'
        assert all(record['judgment'][key] is None for key in auto)
        assert set(auto) == set(scopes) - set(asked) | {'better_category'}
        # A value for a field that does not apply is not kept, and a per-meaning field has one value per meaning.
        polluted = deepcopy(record)
        polluted['judgment'].update({key: [True] * len(item['meanings'])
                                     if tasks.judgment_of('quality', key).form == 'per_meaning' else True
                                     for key in auto if key != 'better_category'})
        assert tasks.normalize_record(polluted, entry)['judgment'] == record['judgment']
        for key in ('sql_ok', 'disambiguation_ok'):
            if key in asked:
                assert record['judgment'][key] == [None] * len(item['meanings'])
    # better_category is asked only when the category is judged false, among the other categories.
    item = items[0]
    record = tasks.session_record(tasks.entries('quality', [item])[0])
    record['judgment']['category_ok'] = False
    assert 'better_category' in tasks.plan('quality', item, record['judgment'])[0]
    assert item['category'] not in tasks.options('quality', 'better_category', item)


# --- Export keys: exactly the keys of each guide's Output section, then the annotator and the save times

def test_export_keys_equal_each_guides_output_keys(shop, tmp_path):
    reference = tasks.reference_items(fixture('same_failure.json'), fixture('ref_items.json'), fixture('key_ref.json'))
    datasets = tasks.dataset_of_databases(question_files())
    for task, items in (('quality', fixture('quality_items.json')), ('turns', fixture('turns.json')),
                        ('reference', reference)):
        store, entries = make_campaign(tmp_path / f'{task}.sqlite3', task, items,
                                       datasets=datasets if task == 'turns' else None)
        export = store.export(f'test-{task}', 'ann')
        assert [list(j) for j in export['judgments']] == [output_keys(task) + EXTRA] * len(items), task
        assert [j[tasks.TASKS[task].id_key] for j in export['judgments']] == [e['item_id'] for e in entries]
        assert export['format'] == tasks.EXPORT_FORMAT and export['task'] == task
        assert export['progress']['complete'] == 0 and export['progress']['assigned'] == len(items)


# --- Simulated-user turns: the fixed refusal asks only the label

def test_fixed_refusal_asks_only_the_label_and_records_na(shop):
    fixed, free = fixture('turns.json')
    assert fixed['reply'] in tasks.FIXED_REFUSALS and free['reply'] not in tasks.FIXED_REFUSALS
    dimensions = ['answer_grounded', 'no_leakage', 'style_natural', 'style_consistent', 'answer_complete']
    datasets = tasks.dataset_of_databases(question_files())
    entry = tasks.entries('turns', [fixed], datasets)[0]
    record = tasks.session_record(entry)
    asked, _ = tasks.plan('turns', fixed, record['judgment'])
    assert asked == ['label_correct', 'comment']
    assert {key: record['judgment'][key] for key in dimensions} == dict.fromkeys(dimensions, 'n/a')
    # A "no" on the label asks the right label, among those allowed for the question type.
    record['judgment']['label_correct'] = 'no'
    assert tasks.plan('turns', fixed, record['judgment'])[0] == ['label_correct', 'correct_label', 'comment']
    assert tasks.options('turns', 'correct_label', fixed) == ['Relevant', 'Technical']  # ambiguous, given Irrelevant
    assert tasks.options('turns', 'correct_label', free) == ['Irrelevant']  # answerable, given Technical
    # A value given for a dimension of the fixed sentence is not kept.
    record['judgment']['answer_grounded'] = 'no'
    assert tasks.normalize_record(record, entry)['judgment']['answer_grounded'] == 'n/a'
    # A reply that is not the fixed sentence asks every dimension.
    free_record = tasks.session_record(tasks.entries('turns', [free], datasets)[0])
    assert tasks.plan('turns', free, free_record['judgment'])[0] == ['label_correct'] + dimensions + ['comment']


# --- The item builder: Haiku's item format from a question file and the database

def test_item_builder_keeps_row_counts_first_rows_and_item_ids(shop):
    units = ['q_a1_0', 'q_b2_1', 'q_c3_0', 'q_d4_0', 'q_e5_0']  # a question id of the pair names the pair
    items, keys = tasks.quality_items_from_ids(units, 'bird_dev', question_files()['bird_dev'])
    assert items == fixture('quality_items.json')
    expected_units = ['q_a1_0', 'amb_b2', 'q_c3_0', 'q_d4_0', 'q_e5_0']
    assert [item['item_id'] for item in items] == ['r' + sha256(f'r5:{u}'.encode()).hexdigest()[:8] for u in expected_units]
    assert keys[items[1]['item_id']]['question_ids'] == ['q_b2_0', 'q_b2_1']
    questions = {q['question_id']: q for q in fixture('questions_bird_dev.json')}
    with sqlite3.connect(database.database_file('bird_dev', 'shop')) as db:
        for item, unit in zip(items, expected_units):
            members = sorted((q for q in questions.values() if (q.get('ambiguity_group_id') or q['question_id']) == unit),
                             key=lambda q: q['question_id'])
            assert len(item['meanings']) == len(members)
            for meaning, question in zip(item['meanings'], members):
                assert meaning['reference_sql'] == question['sql']
                assert meaning['hidden_knowledge'] == question.get('hidden_knowledge')
                if question['sql'] is None:
                    assert meaning['result_row_count'] is None and meaning['result_rows_first_10'] is None
                    continue
                try:
                    rows = db.execute(question['sql']).fetchall()
                except sqlite3.Error:  # a failing reference keeps null for both
                    assert meaning['result_row_count'] is None and meaning['result_rows_first_10'] is None
                    continue
                assert meaning['result_row_count'] == len(rows)
                assert meaning['result_rows_first_10'] == [list(row) for row in rows[:10]]
    assert items[0]['meanings'][0]['result_row_count'] == 30 and len(items[0]['meanings'][0]['result_rows_first_10']) == 10


# --- The machine file gives the database roots

def test_database_roots_come_from_the_machine_file(tmp_path, monkeypatch):
    machine = tmp_path / 'machine.toml'
    machine.write_text('models_dir = "models"\n\n[databases]\nbird_dev = "databases/bird_dev"\n'
                       'spider_test = "/somewhere/spider"\n\n[benchmark]\nverbose = true\n')
    roots = database.read_machine_file(machine)
    assert roots == {'bird_dev': (tmp_path / 'databases/bird_dev').resolve(), 'spider_test': database.Path('/somewhere/spider')}
    monkeypatch.setattr(database, 'ROOTS', None)
    monkeypatch.setenv(database.MACHINE_ENV, str(machine))
    assert database.database_file('bird_dev', 'shop') == (tmp_path / 'databases/bird_dev/shop/shop.sqlite').resolve()
    with pytest.raises(ValueError, match='No database root'):
        database.database_file('other', 'shop')
    # Without a machine file, the tool reads an annotator package's own data/ folder.
    monkeypatch.delenv(database.MACHINE_ENV)
    assert database.database_file('bird_dev', 'shop') == \
        (database.ROOT / 'data/databases/bird_dev/dev_databases/shop/shop.sqlite').resolve()
    machine.write_text('[databases]\nbird_dev = "__SET_ME__"\n')
    with pytest.raises(ValueError, match='set the database root'):
        database.read_machine_file(machine)
    assert (FIXTURES / 'shop.sql').is_file()
