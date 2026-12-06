"""The Streamlit screen of each task, in an annotator's package mode, on the fixtures."""
import json

from streamlit.testing.v1 import AppTest

from annotation_tool import app, tasks
from annotation_tool.storage import Store
from annotation_tool.taxonomy import STYLES
from annotation_tool.tests.conftest import FIXTURES, button, fixture, make_campaign, question_files, run_app


def open_client(tmp_path, monkeypatch, store, campaign):
    client = tmp_path / 'client.json'
    client.write_text(json.dumps({'campaign': campaign, 'annotator': 'ann'}))
    monkeypatch.setattr(app, 'STORE_PATH', store.path)
    monkeypatch.setattr(app, 'CLIENT_PATH', client)
    app.schema_data.clear()
    at = AppTest.from_function(run_app, default_timeout=60).run()
    assert not at.exception
    return at


def shown(at):
    return [m.value for m in at.markdown] + [t.value for t in at.text] + [x.value for x in at.caption]


def main_text(at):
    """Every text and label of the main area (not the sidebar, which holds the task's rules)."""
    parts = []

    def walk(node):
        kind = type(node).__name__
        if kind in ('Markdown', 'Caption', 'Code', 'Text', 'Info', 'Warning', 'Error', 'Title', 'Header', 'Subheader'):
            parts.append(str(node.value))
        elif kind == 'Dataframe':
            parts.append(node.value.to_string())
        for attribute in ('label', 'help'):
            if isinstance(getattr(node, attribute, None), str):
                parts.append(getattr(node, attribute))
        for child in getattr(node, 'children', {}).values():
            walk(child)
    walk(at.main)
    return '\n'.join(parts)


def radio_keys(at, index=0):
    return [r.key for r in at.radio if (r.key or '').startswith(f'cr_{index}_')]


def expected_radios(task, item, judgment, index):
    """The radio keys of the fields that the item asks, one per meaning for a per-meaning field."""
    keys = []
    for key in tasks.plan(task, item, judgment)[0]:
        form = tasks.judgment_of(task, key).form
        if form == 'per_meaning':
            keys += [f'cr_{index}_{key}_{m}' for m in range(len(item['meanings']))]
        elif form == 'choice':
            keys.append(f'cr_{index}_{key}')
    return keys


def test_quality_screen_asks_the_kind_first(shop, tmp_path, monkeypatch):
    """One screen per item: the kind first, judged apart from the label, then everything else."""
    items = fixture('quality_items.json')[1:3]  # the ambiguous pair, then an unanswerable question
    store, _ = make_campaign(tmp_path / 'quality.sqlite3', 'quality', items)
    at = open_client(tmp_path, monkeypatch, store, 'test-quality')
    # The item opens on its screen, which first asks only the kind, with its description.
    assert '**Item 1 of 2**' in shown(at) and not at.checkbox
    assert radio_keys(at) == ['cr_0_type_from_text']
    assert at.radio(key='cr_0_type_from_text').options == ['answerable', 'ambiguous', 'unanswerable']
    assert tasks.judgment_of('quality', 'type_from_text').description in shown(at)
    assert items[0]['question'] in shown(at)
    # The category, the style, the meanings and the SQL stay hidden until the kind has an answer.
    main = main_text(at)
    assert items[0]['category'] not in main and items[0]['question_style'] not in main
    assert STYLES[items[0]['question_style']] not in main
    for meaning in items[0]['meanings']:
        assert meaning['hidden_knowledge'] not in main and meaning['reference_sql'] not in main
    at.radio(key='cr_0_type_from_text').set_value('unanswerable').run()
    assert not at.exception
    # Then everything appears on the same screen: the labels, the meanings and the other judgments.
    assert radio_keys(at) == expected_radios('quality', items[0], {}, 0)
    for key in tasks.plan('quality', items[0], {})[0]:  # each judgment with its full description, visible
        assert tasks.judgment_of('quality', key).description in shown(at)
    codes = [code.value for code in at.code]
    assert all(meaning['reference_sql'] in codes for meaning in items[0]['meanings'])
    assert f"**Assigned category:** {items[0]['category']}" in ' '.join(shown(at))
    at.radio(key='cr_0_realistic').set_value(True).run()
    at.radio(key='cr_0_sql_ok_1').set_value(False).run()
    assert any(tasks.QUALITY.text_expected in w.value for w in at.warning)  # a false without a note warns
    judgment = store.load_session('test-quality', 'ann')[0][0]['judgment']
    assert judgment['type_from_text'] == 'unanswerable'  # the annotator's own answer, apart from the label
    assert judgment['realistic'] is True and judgment['sql_ok'] == [None, False]
    # The kind can change later; nothing is locked.
    at.radio(key='cr_0_type_from_text').set_value('ambiguous').run()
    assert store.export('test-quality', 'ann')['judgments'][0]['type_from_text'] == 'ambiguous'
    button(at, 'Next').click().run()
    assert radio_keys(at, 1) == ['cr_1_type_from_text']
    at.radio(key='cr_1_type_from_text').set_value('unanswerable').run()
    assert radio_keys(at, 1) == expected_radios('quality', items[1], {}, 1)
    at.radio(key='cr_1_category_ok').set_value(False).run()
    assert 'cr_1_better_category' in radio_keys(at, 1)
    assert items[1]['category'] not in at.radio(key='cr_1_better_category').options


def test_quality_screen_shows_the_stored_schema_text(shop, tmp_path, monkeypatch):
    """With Haiku's schema files, the campaign keeps their text and the screen shows it, before and after the kind."""
    item = fixture('quality_items.json')[0]
    path = tmp_path / 'items.json'
    path.write_text(json.dumps([item]))
    assignment, metadata = tasks.prepare('quality', items=[path], haiku_schemas=FIXTURES / 'schemas')
    text = (FIXTURES / 'schemas' / 'shop.md').read_text(encoding='utf-8')
    assert metadata['haiku_schemas'] == {'shop': text}
    store = Store(tmp_path / 'quality.sqlite3')
    store.create('test-quality', 'quality', assignment, ['ann'], metadata)
    at = open_client(tmp_path, monkeypatch, store, 'test-quality')
    for answer in (None, item['question_type']):
        if answer:
            at.radio(key='cr_0_type_from_text').set_value(answer).run()
            assert not at.exception
        assert text.rstrip('\n') in [code.value for code in at.code]  # Streamlit drops only the final newline
        labels = [e.label for e in at.expander]
        assert 'Database schema and three example rows: shop' in labels
        assert not any(label.startswith('Database schema and sample rows') for label in labels)


def test_turn_screen_asks_only_the_label_of_a_fixed_refusal_and_shows_no_schema(shop, tmp_path, monkeypatch):
    turns = fixture('turns.json')
    store, _ = make_campaign(tmp_path / 'turns.sqlite3', 'turns', turns,
                             datasets=tasks.dataset_of_databases(question_files()))
    at = open_client(tmp_path, monkeypatch, store, 'test-turns')
    fixed = turns[0]
    assert radio_keys(at) == ['cr_0_label_correct']
    assert at.radio(key='cr_0_label_correct').options == ['yes', 'no', 'n/a']
    assert fixed['clarification_question'] in shown(at) and fixed['reply'] in shown(at)
    assert all(turn['user_reply'] in shown(at) for turn in fixed['conversation_so_far'])
    assert not [e.label for e in at.expander if 'schema' in e.label.lower()]  # Haiku's turns held no schema
    at.radio(key='cr_0_label_correct').set_value('no').run()
    assert radio_keys(at) == ['cr_0_label_correct', 'cr_0_correct_label']
    at.radio(key='cr_0_correct_label').set_value('Relevant').run()
    judgment = store.load_session('test-turns', 'ann')[0][0]['judgment']
    assert judgment['label_correct'] == 'no' and judgment['correct_label'] == 'Relevant'
    assert judgment['answer_grounded'] == judgment['answer_complete'] == 'n/a'
    exported = store.export('test-turns', 'ann')['judgments'][0]
    assert exported['turn_id'] == fixed['id'] and exported['last_saved_at'] and exported['annotator'] == 'ann'
    # The second turn, a Technical reply, asks every dimension and shows its reference line.
    button(at, 'Next').click().run()
    assert len(radio_keys(at, 1)) == 6 and turns[1]['reference_lines'][0] in ' '.join(shown(at))
    assert not [e.label for e in at.expander if 'schema' in e.label.lower()]


def test_reference_screen_saves_a_verdict_and_counts_queries(shop, tmp_path, monkeypatch):
    items = tasks.reference_items(fixture('same_failure.json'), fixture('ref_items.json'), fixture('key_ref.json'))
    store, _ = make_campaign(tmp_path / 'reference.sqlite3', 'reference', items)
    at = open_client(tmp_path, monkeypatch, store, 'test-reference')
    item = items[0]
    assert radio_keys(at) == ['cr_0_verdict', 'cr_0_form_only']
    verdict = tasks.judgment_of('reference', 'verdict')
    assert at.radio(key='cr_0_verdict').options == list(verdict.names)
    # The reference and each of the systems' results, as Haiku's item gives them.
    codes = [code.value for code in at.code]
    assert item['reference_sql'] in codes and all(a['example_sql'] in codes for a in item['systems_answers'])
    tables = [frame.value.values.tolist() for frame in at.dataframe]
    assert [[app.cell(v) for v in row] for row in item['reference_first_rows']] in tables
    assert any('no such column: total' in x.value for x in at.caption)  # a failed system query shows its error
    at.radio(key='cr_0_verdict').set_value('arguable').run()
    at.text_area(key='query_0').set_value('SELECT COUNT(*) FROM orders').run()
    button(at, 'Run query').click().run()
    assert not at.exception
    assert [['30']] in [frame.value.values.tolist() for frame in at.dataframe]
    judgment = store.load_session('test-reference', 'ann')[0][0]['judgment']
    assert judgment['verdict'] == 'arguable' and judgment['queries_run'] == 1
