"""The three annotation tasks: question quality, reference check and simulated-user turns.

Each task asks a human annotator the rubric that the LLM annotator (Haiku) answered with a
written guide (guides/), so that human and Haiku judgments can be joined item by item:

- quality: the generated questions of the benchmark's datasets, guides/guide_quality.md;
- reference: the questions where most systems return the same rows and the execution match
  scores them wrong, guides/guide_reference.md;
- turns: the simulated user's turns, guides/guide_turns.md.

The rubrics, with the guides' keys, values and descriptions, are in rubrics.py.

A campaign of a task keeps its items in the manifest, each in an assignment entry
{task, item_id, item_sha256, dataset, item}. An annotator's records are compact:
{task, item_id, item_sha256, judgment, first_saved_at, last_saved_at}. The judgment holds
exactly the guide's output keys apart from the item id. The quality task asks type_from_text
first; the screen shows the item's labels and the other judgments once it has an answer.
"""
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

from . import database
from .rubrics import FIXED_REFUSALS, GUIDES, KINDS, LABELS, QUALITY, REFERENCE, TASKS, TURNS, judgment_of  # noqa: F401
from .taxonomy import LABELS as CATEGORY_LABELS, STYLES, category_label, kind_of_label, slash_label  # noqa: F401

CAMPAIGN_FORMAT = 'abiss-camera-ready-campaign-v1'
EXPORT_FORMAT = 'abiss-camera-ready-annotations-v1'
ROWS_SHOWN = 10  # result rows that an item shows, as in Haiku's quality items
# The prefix of the hashed quality-item ids; it gives the items the ids of the paper's annotation
ITEM_ID_SALT = 'r5:'


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate JSON key: {key}')
        result[key] = value
    return result


def parse_json(raw):
    """Parse JSON strictly: a repeated key or a NaN or Infinity is an error."""
    def reject(value):
        raise ValueError(f'Invalid JSON number: {value}')
    return json.loads(raw, object_pairs_hook=_unique_object, parse_constant=reject)


def digest(value):
    """The SHA-256 of a JSON value, with sorted keys: the identity of an item."""
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def is_fixed_refusal(item):
    return item['reply'] in FIXED_REFUSALS


# --- Items: their format, as Haiku's items have it, and the builders

QUALITY_ITEM_KEYS = ('item_id', 'dataset', 'db_id', 'question_type', 'category', 'question_style', 'question',
                     'evidence', 'meanings')
MEANING_KEYS = ('hidden_knowledge', 'reference_sql', 'result_rows_first_10', 'result_row_count')
TURN_ITEM_KEYS = ('id', 'question_type', 'category', 'question_style', 'db_id', 'question', 'evidence',
                  'hidden_knowledge', 'reference_sql', 'conversation_so_far', 'clarification_question', 'label',
                  'reply', 'reference_lines')
SAME_FAILURE_KEYS = ('dataset', 'question_id', 'db_id', 'question', 'evidence', 'hidden_knowledge', 'category',
                     'reference_sql', 'agreeing_systems', 'agreeing_sql', 'rows_shown', 'systems_with_sql')
# Haiku's reference items, which the tool shows as they are.
REFERENCE_ITEM_KEYS = ('dataset', 'db_id', 'category', 'question', 'evidence', 'hidden_knowledge', 'reference_sql',
                       'reference_columns', 'reference_row_count', 'reference_first_rows', 'reference_error',
                       'systems_answers', 'other_meaning_of_the_pair', 'schema', 'id')
SYSTEM_ANSWER_KEYS = ('systems_with_this_result', 'example_sql', 'error', 'columns', 'row_count', 'first_rows')


def _text(value, name, optional=False):
    if (value is None and optional) or (isinstance(value, str) and value.strip()):
        return
    raise ValueError(f'The item field {name} must be text')


def check_item(task, item):
    """Refuse an item that does not have its task's format, with the reason."""
    if not isinstance(item, dict):
        raise ValueError('An item must be a JSON object')
    if task == 'quality':
        if tuple(item) != QUALITY_ITEM_KEYS:
            raise ValueError(f"A quality item needs exactly the keys {QUALITY_ITEM_KEYS} in this order, as Haiku's items")
        _text(item['dataset'], 'dataset')
        if item['category'] not in CATEGORY_LABELS or kind_of_label(item['category']) != item['question_type']:
            raise ValueError(f"Item {item['item_id']}: its category and question type disagree with taxonomy.json")
        expected = 2 if item['question_type'] == 'ambiguous' else 1
        if not isinstance(item['meanings'], list) or len(item['meanings']) != expected:
            raise ValueError(f"Item {item['item_id']}: a {item['question_type']} item has {expected} meaning(s)")
        for meaning in item['meanings']:
            if not isinstance(meaning, dict) or tuple(meaning) != MEANING_KEYS:
                raise ValueError(f"Item {item['item_id']}: a meaning needs exactly the keys {MEANING_KEYS}")
        if item['question_style'] not in STYLES:
            raise ValueError(f"Item {item['item_id']}: unknown style {item['question_style']!r}")
        for name in ('item_id', 'db_id', 'question'):
            _text(item[name], name)
        _text(item['evidence'], 'evidence', optional=True)
    elif task == 'turns':
        if tuple(item) != TURN_ITEM_KEYS:
            raise ValueError(f"A turn needs exactly the keys {TURN_ITEM_KEYS} in this order, as Haiku's turns")
        if item['question_type'] not in ('answerable', 'ambiguous') or item['label'] not in LABELS:
            raise ValueError(f"Turn {item['id']}: unknown question type or label")
        if item['question_style'] not in STYLES:
            raise ValueError(f"Turn {item['id']}: unknown style {item['question_style']!r}")
        for name in ('id', 'db_id', 'question', 'clarification_question', 'reply'):
            _text(item[name], name)
        if not all(isinstance(t, dict) and set(t) == {'clarification_question', 'user_reply'}
                   for t in item['conversation_so_far']):
            raise ValueError(f"Turn {item['id']}: the conversation so far must list earlier questions and replies")
        if not all(isinstance(line, str) for line in item['reference_lines']):
            raise ValueError(f"Turn {item['id']}: reference lines must be text")
    elif task == 'reference':
        if tuple(item) != REFERENCE_ITEM_KEYS:
            raise ValueError(f"A reference item needs exactly the keys {REFERENCE_ITEM_KEYS}, as Haiku's items")
        _text(item['dataset'], 'dataset')
        for name in ('id', 'db_id', 'category', 'question', 'reference_sql'):
            _text(item[name], name)
        if not isinstance(item['systems_answers'], list) or not all(
                isinstance(a, dict) and tuple(a) == SYSTEM_ANSWER_KEYS for a in item['systems_answers']):
            raise ValueError(f"Item {item['id']}: each system answer needs exactly the keys {SYSTEM_ANSWER_KEYS}")
        if not isinstance(item['schema'], dict) or set(item['schema']) != {'tables_in_the_queries', 'all_tables_of_the_database'}:
            raise ValueError(f"Item {item['id']}: the schema needs the tables in the queries and all table names")
    else:
        raise ValueError(f'Unknown task {task!r}; the tasks are {", ".join(TASKS)}')


def read_json(path):
    return parse_json(Path(path).read_bytes())


def read_questions(path):
    data = read_json(path)
    return data['questions'] if isinstance(data, dict) else data


def unit_key(question):
    """A question's unit: the pair of an ambiguous question, or the question itself."""
    return question.get('ambiguity_group_id') or question['question_id']


def json_value(value):
    """A result value as JSON can hold it: a BLOB becomes its Python text."""
    return str(value) if isinstance(value, bytes) else value


def quality_items_from_ids(ids, dataset, questions_path):
    """Build quality items in Haiku's format from question ids or unit ids.

    Each id names a unit: an answerable or unanswerable question, or an ambiguous pair (its
    ambiguity_group_id or the id of either question). The meanings are the unit's questions in
    the order of their ids. Each reference SQL runs read-only, as the benchmark's
    DBDataset.execute_query runs it (three seconds), and the item keeps its row count and its
    first 10 rows, or null for both when the query fails. The item id is Haiku's:
    "r" and the first 8 hex digits of sha256(ITEM_ID_SALT + unit), as in the paper's annotation. Returns the
    items, in the order of the ids, and a key that names each item's unit and questions.
    """
    questions = read_questions(questions_path)
    units, unit_of = defaultdict(list), {}
    for question in questions:
        units[unit_key(question)].append(question)
        unit_of[question['question_id']] = unit_key(question)
    keys = []
    for given in ids:
        key = given if given in units else unit_of.get(given)
        if key is None:
            raise ValueError(f'{given} is neither a question id nor a unit of {dataset}')
        if key not in keys:
            keys.append(key)
    items, key_map = [], {}
    for key in keys:
        members = sorted(units[key], key=lambda m: m['question_id'])
        first = members[0]
        path = database.database_file(dataset, first['db_id'])
        meanings = []
        for member in members:
            rows, count = None, None
            if member.get('sql'):
                result = database.execute(path, member['sql'], timeout=3.0)
                if result['rows'] is not None:
                    rows = [[json_value(v) for v in r] for r in result['rows'][:ROWS_SHOWN]]
                    count = len(result['rows'])
            meanings.append({'hidden_knowledge': member.get('hidden_knowledge'), 'reference_sql': member.get('sql'),
                             'result_rows_first_10': rows, 'result_row_count': count})
        item_id = 'r' + sha256(f'{ITEM_ID_SALT}{key}'.encode()).hexdigest()[:8]
        cat = first['category']
        kind = 'answerable' if cat['answerable'] else ('ambiguous' if cat['solvable'] else 'unanswerable')
        items.append({'item_id': item_id, 'dataset': dataset, 'db_id': first['db_id'],
                      'question_type': kind, 'category': category_label(cat),
                      'question_style': first['question_style'], 'question': first['question'],
                      'evidence': first.get('evidence'), 'meanings': meanings})
        key_map[item_id] = {'unit': key, 'question_ids': [m['question_id'] for m in members],
                            'generator': first.get('generator_model')}
    return items, key_map


def select(items, ids, id_key):
    """The items with the given ids, in the order of the ids, or all items when ids is None."""
    if ids is None:
        return items
    by_id = {item[id_key]: item for item in items}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise ValueError(f'Ids not found in the item files: {missing[:5]}')
    return [by_id[i] for i in dict.fromkeys(ids)]


def dataset_of_databases(question_files):
    """Map each database of the question files ({dataset: path}) to its dataset.

    A turn names only its database. BIRD and Spider share database names in general (formula_1),
    but not in the benchmark's datasets, which this checks.
    """
    result = {}
    for dataset, path in question_files.items():
        for db_id in {q['db_id'] for q in read_questions(path)}:
            if result.setdefault(db_id, dataset) != dataset:
                raise ValueError(f'Database {db_id} is in two datasets; give the dataset of each turn')
    return result


def reference_items(rows, haiku_items, haiku_key, ids=None):
    """Haiku's own reference items for the questions of the same-failure list (same_failure.json).

    The list sets the questions and their order; key_ref.json (haiku_key) gives each question's
    item among Haiku's reference batches (haiku_items), which the tool then shows unchanged, with
    Haiku's id: the question, its evidence and meaning, the pair's other meaning, the reference
    with its first rows, the systems' three most common results with their raw first rows, and the
    schema of the tables that the queries read. A list question without Haiku's item, or whose
    item disagrees with the list on the question, is refused. ids narrows the list by question id
    or by "dataset|question_id", in the order of the ids.
    """
    for row in rows:
        if not isinstance(row, dict) or tuple(row) != SAME_FAILURE_KEYS:
            raise ValueError(f'Each question of the list needs exactly the keys {SAME_FAILURE_KEYS}')
    key_of = {f"{row['dataset']}|{row['question_id']}": row for row in rows}
    if ids is not None:
        chosen = []
        for given in dict.fromkeys(ids):
            matches = [k for k in key_of if given in (k, k.split('|', 1)[1])]
            if len(matches) != 1:
                raise ValueError(f'{given} names {len(matches)} questions of the list')
            chosen.append(matches[0])
    else:
        chosen = list(key_of)
    haiku_ids = {value['key']: item_id for item_id, value in haiku_key.items()}
    by_id = {item.get('id'): item for item in haiku_items}
    items = []
    for key in chosen:
        item = by_id.get(haiku_ids.get(key))
        if item is None:
            raise ValueError(f"{key} has no reference item of Haiku's in the given files")
        row = key_of[key]
        same = [item.get(name) == row[name] for name in ('dataset', 'db_id', 'question', 'evidence', 'hidden_knowledge',
                                                          'reference_sql')]
        cat = row['category']
        same.append(item.get('category') == cat['name'] + (f" / {cat['subname']}" if cat.get('subname') else ''))
        if not all(same):
            raise ValueError(f"Haiku's item {item.get('id')} differs from the list's question {key}")
        items.append(deepcopy(item))
    return items


def entries(task, items, datasets=None):
    """The assignment entries of a campaign: each item with its id, its hash and its dataset.

    datasets maps a database to its dataset, for the turns, whose items do not name it.
    """
    result = []
    for item in items:
        check_item(task, item)
        dataset = item.get('dataset') or (datasets or {}).get(item['db_id'])
        if not dataset:
            raise ValueError(f"No dataset for the database {item['db_id']}; give the question files of its dataset")
        if not database.database_file(dataset, item['db_id']).is_file():
            raise ValueError(f"The database {item['db_id']} of {dataset} is not under its root in the machine file")
        result.append({'task': task, 'item_id': item[TASKS[task].item_id_key], 'item_sha256': digest(item),
                       'dataset': dataset, 'item': deepcopy(item)})
    index_records(result)
    if len({e['item_id'] for e in result}) != len(result):
        raise ValueError('Two items have the same id')
    return result


def column_descriptions(assignment):
    """The column descriptions that the systems' schema prompt shows, for every database of the items.

    They come from the benchmark's own loader (db_datasets/column_descriptions.py), which reads
    BIRD's database_description folders; a Spider database has none. The campaign keeps them,
    so that an annotator's package needs neither the benchmark's code nor those folders. The
    import is local, because an annotator's package holds this module without db_datasets/.
    """
    from db_datasets.column_descriptions import load_column_descriptions as loader
    result = {}
    for dataset, db_id in sorted({(e['dataset'], e['item']['db_id']) for e in assignment}):
        texts = loader(database.database_file(dataset, db_id).parent)
        if texts:
            result.setdefault(dataset, {})[db_id] = texts
    return result


def metadata(task, assignment, extra=None):
    """The campaign's guide, by its name and hash, and the column descriptions of its databases."""
    guide = GUIDES / TASKS[task].guide
    return dict(extra or {}, task=task, guide={'name': guide.name, 'sha256': sha256(guide.read_bytes()).hexdigest()},
                column_descriptions=column_descriptions(assignment))


# --- Records: what storage.Store keeps for each annotator

RECORD_KEYS = {'task', 'item_id', 'item_sha256', 'judgment', 'first_saved_at', 'last_saved_at'}


def identity(row):
    if not isinstance(row, dict) or row.get('task') not in TASKS:
        raise ValueError('A record needs its task')
    if not isinstance(row.get('item_id'), str) or not isinstance(row.get('item_sha256'), str):
        raise ValueError('A record needs its item id and the hash of its item')
    return digest([row['task'], row['item_id'], row['item_sha256']])


def index_records(rows):
    if not isinstance(rows, list):
        raise ValueError('Expected a JSON list of records')
    result = {}
    for row in rows:
        key = identity(row)
        if key in result:
            raise ValueError('Duplicate item')
        result[key] = row
    return result


def blank_record(entry):
    """A validated assignment entry, as the manifest keeps it (the interface's name for it)."""
    if set(entry) != {'task', 'item_id', 'item_sha256', 'dataset', 'item'}:
        raise ValueError('An assignment entry needs its task, item id, hash, dataset and item')
    check_item(entry['task'], entry['item'])
    if digest(entry['item']) != entry['item_sha256'] or entry['item'][TASKS[entry['task']].item_id_key] != entry['item_id']:
        raise ValueError(f"The item {entry['item_id']} differs from its recorded hash")
    return deepcopy(entry)


def session_record(entry):
    """The blank record of an assignment entry."""
    entry = blank_record(entry)
    return normalize_record({'task': entry['task'], 'item_id': entry['item_id'], 'item_sha256': entry['item_sha256'],
                             'judgment': {}, 'first_saved_at': None, 'last_saved_at': None}, entry)


def options(task, key, item):
    """The values that the annotator can choose for a choice field of this item."""
    judgment = judgment_of(task, key)
    if key == 'better_category':
        return [label for label in judgment.values if label != item['category']]
    if key == 'correct_label':
        allowed = LABELS if item['question_type'] == 'ambiguous' else ('Technical', 'Irrelevant')
        return [label for label in allowed if label != item['label']]
    return list(judgment.values)


def plan(task, item, judgment):
    """The fields that the annotator answers for this item, in rubric order, and the values that
    the tool records for the others, which do not apply to the item."""
    asked, auto = [], {}

    def ask(key, applies, value=None):
        if applies:
            asked.append(key)
        else:
            auto[key] = value

    if task == 'quality':
        kind = item['question_type']
        ask('type_from_text', True)
        ask('realistic', item['category'] != 'Improper Question')
        ask('style_ok', True)
        ask('category_ok', True)
        ask('better_category', judgment.get('category_ok') is False)
        ask('sql_ok', kind in ('answerable', 'ambiguous'))
        for key in ('disambiguation_ok', 'both_readings_natural', 'ambiguity_matches_category'):
            ask(key, kind == 'ambiguous')
        for key in ('feedback_ok', 'truly_unanswerable'):
            ask(key, kind == 'unanswerable')
        ask('notes', True)
    elif task == 'turns':
        fixed = is_fixed_refusal(item)
        ask('label_correct', True)
        ask('correct_label', judgment.get('label_correct') == 'no')
        for key in ('answer_grounded', 'no_leakage', 'style_natural', 'style_consistent', 'answer_complete'):
            ask(key, not fixed, 'n/a')
        ask('comment', True)
    else:
        for key in ('verdict', 'form_only', 'reason'):
            ask(key, True)
    order = [j.key for j in TASKS[task].judgments]
    return sorted(asked, key=order.index), auto


def _blank(value):
    return value is None or value == '' or (isinstance(value, list) and all(v is None for v in value))


def normalize_record(row, entry):
    """Validate a record against its item and fill the values that the tool records itself.

    A field that does not apply gets its recorded value (null, or "n/a" for a turn with the
    fixed reply), also when an import brought another one.
    """
    if not isinstance(row, dict) or set(row) - RECORD_KEYS or not RECORD_KEYS - {'judgment'} <= set(row):
        raise ValueError('Invalid record')
    if identity(row) != identity(entry):
        raise ValueError('A record does not belong to its item')
    task, item = entry['task'], entry['item']
    values = row.get('judgment') or {}
    keys = [j.key for j in TASKS[task].judgments]
    if not isinstance(values, dict) or set(values) - set(keys):
        raise ValueError('Unknown or invalid judgment fields')
    result = {}
    for judgment in TASKS[task].judgments:
        value = deepcopy(values.get(judgment.key))
        if judgment.form == 'text':
            value = '' if value is None else value
            if not isinstance(value, str):
                raise ValueError(f'{judgment.key} must be text')
        elif judgment.form == 'count':
            value = 0 if value is None else value
            if type(value) is not int or value < 0:
                raise ValueError(f'{judgment.key} must be a count')
        elif judgment.form == 'per_meaning':
            if value is not None:
                if not isinstance(value, list) or len(value) != len(item['meanings']) or \
                        any(v is not None and v not in judgment.values or type(v) not in (bool, type(None)) for v in value):
                    raise ValueError(f'{judgment.key} needs one true, false or null per meaning')
        elif value is not None and (value not in judgment.values or type(value) is not type(judgment.values[0])):
            raise ValueError(f'{judgment.key} cannot be {value!r}')
        result[judgment.key] = value
    asked, auto = plan(task, item, result)
    result.update(auto)
    for key in asked:
        judgment = judgment_of(task, key)
        if judgment.form == 'choice' and result[key] is not None and result[key] not in options(task, key, item):
            raise ValueError(f'{key} cannot be {result[key]!r} for this item')
        if judgment.form == 'per_meaning' and result[key] is None:
            result[key] = [None] * len(item['meanings'])
    for key in ('first_saved_at', 'last_saved_at'):
        if not (row[key] is None or isinstance(row[key], str)):
            raise ValueError('Invalid save time')
    row['judgment'] = result
    return row


def normalize_records(rows, assignment):
    """Validate the records of a save against the assignment, in its order."""
    if [identity(r) for r in rows] != [identity(e) for e in assignment]:
        raise ValueError('The assignment changed; reload to include its new items')
    return [normalize_record(deepcopy(row), entry) for row, entry in zip(rows, assignment)]


def is_complete(row, entry):
    """Whether every field that the item asks has a value (the free text never blocks)."""
    asked, _ = plan(entry['task'], entry['item'], row['judgment'])
    return not any(_blank(row['judgment'][key]) or (isinstance(row['judgment'][key], list) and None in row['judgment'][key])
                   for key in asked if judgment_of(entry['task'], key).form != 'text')


def missing_text(row, entry):
    """The guide's request for the free-text field, when the judgments call for it and it is empty."""
    task = TASKS[entry['task']]
    j = row['judgment']
    if j[task.text_key].strip():
        return None
    values = [v for key, v in j.items() if key != task.text_key]
    flat = [x for v in values for x in (v if isinstance(v, list) else [v])]
    if task.name == 'quality':
        expected = False in flat
    elif task.name == 'turns':
        expected = 'no' in flat
    else:
        expected = j['verdict'] is not None
    return task.text_expected if expected else None


def merge_annotations(assignment, saved):
    """The records of one annotator: a blank record for each assignment entry, filled with the saved values.

    A blank saved value leaves the field as it is. A per-meaning list fills value by value. The
    query count keeps the larger number.
    """
    merged = [session_record(entry) for entry in assignment]
    saved = index_records(saved)
    for row in merged:
        extra = saved.get(identity(row))
        if extra is None:
            continue
        values = row['judgment']
        for key, value in (extra.get('judgment') or {}).items():
            if key not in values:
                raise ValueError(f'Unknown judgment field {key}')
            if key == 'queries_run':
                values[key] = max(values[key] or 0, value or 0)
            elif isinstance(value, list) and isinstance(values[key], list) and len(value) == len(values[key]):
                for i, v in enumerate(value):
                    if v is not None:
                        values[key][i] = v
            elif not _blank(value):
                values[key] = deepcopy(value)
        times = [t for t in (row.get('first_saved_at'), extra.get('first_saved_at')) if t]
        row['first_saved_at'] = min(times) if times else None
        times = [t for t in (row.get('last_saved_at'), extra.get('last_saved_at')) if t]
        row['last_saved_at'] = max(times) if times else None
    return merged


def export_records(rows):
    index_records(rows)
    return deepcopy(rows)


def judgments(task, rows, annotator):
    """The judgments with exactly Haiku's output keys, then the annotator and the save times."""
    spec = TASKS[task]
    result = []
    for row in rows:
        out = {spec.id_key: row['item_id']}
        out.update({j.key: deepcopy(row['judgment'][j.key]) for j in spec.judgments})
        out.update(annotator=annotator, first_saved_at=row.get('first_saved_at'), last_saved_at=row.get('last_saved_at'))
        result.append(out)
    return result


def export(name, annotator, manifest, rows, exported_at):
    """The download of one annotator: the joinable judgments, the records and the campaign."""
    assignment = manifest['assignment']
    rows = normalize_records(rows, assignment)
    complete = [is_complete(r, e) for r, e in zip(rows, assignment)]
    return dict(format=EXPORT_FORMAT, task=manifest['task'], campaign=name, annotator=annotator,
                exported_at=exported_at, guide=manifest['metadata'].get('guide'),
                progress={'complete': sum(complete), 'assigned': len(rows),
                          'incomplete_item_ids': [r['item_id'] for r, done in zip(rows, complete) if not done]},
                judgments=judgments(manifest['task'], rows, annotator),
                records=export_records(rows), manifest=deepcopy(manifest))


# --- Campaign creation, for the coordinator command (python -m annotation_tool create)


def read_ids(path):
    """Ids from a JSON list, or from a text file with one id per line."""
    text = Path(path).read_text()
    try:
        ids = parse_json(text)
    except ValueError:
        ids = [line.strip() for line in text.splitlines() if line.strip()]
    if not isinstance(ids, list) or not ids or not all(isinstance(i, str) for i in ids):
        raise ValueError('The id list must be a non-empty JSON list of strings, or one id per line')
    return ids


def prepare(task, items=None, ids=None, dataset=None, question_files=None, haiku_key=None, haiku_items=None,
            haiku_schemas=None):
    """Return the assignment entries and the metadata of a new campaign of one task.

    quality: from item files in Haiku's format (items, optionally narrowed to ids), or built
    from a question file for a list of question or unit ids of one dataset (ids, dataset,
    question_files[dataset]).
    turns: from turn files in Haiku's format, optionally narrowed to ids; question_files
    ({dataset: path}) give the dataset of each turn's database.
    reference: Haiku's reference items (haiku_items, matched through haiku_key, key_ref.json) for
    the questions of the same-failure list (one file), optionally narrowed to ids.
    haiku_schemas (quality): the folder of Haiku's schema files, <db_id>.md. The campaign keeps the
    text of each database's file, and the judgment screen shows it in place of the tool's own
    schema view, so that the annotators read the schema that Haiku read.
    """
    if task not in TASKS:
        raise ValueError(f'Unknown task {task!r}; the tasks are {", ".join(TASKS)}')
    question_files = dict(question_files or {})
    extra = {}
    if task == 'quality' and not items:
        if not ids or dataset not in question_files:
            raise ValueError('Give item files, or a list of ids with their dataset and its question file')
        chosen, extra['item_keys'] = quality_items_from_ids(ids, dataset, question_files[dataset])
    elif not items:
        raise ValueError(f'The {task} task needs its item file')
    elif task == 'reference':
        if len(items) != 1 or not haiku_key or not haiku_items:
            raise ValueError("The reference task reads one same-failure list, Haiku's key and Haiku's reference items")
        loaded = [item for path in haiku_items for item in read_json(path)]
        chosen = reference_items(read_json(items[0]), loaded, read_json(haiku_key), ids)
    else:
        loaded = []
        for path in items:
            data = read_json(path)
            if not isinstance(data, list):
                raise ValueError(f'{path} must hold a JSON list of items')
            loaded.extend(data)
        chosen = select(loaded, ids, TASKS[task].item_id_key)
    if task == 'turns' and not question_files:
        raise ValueError('The turns task needs the question files of its datasets, to find the dataset of each turn')
    datasets = dataset_of_databases(question_files) if task == 'turns' else None
    assignment = entries(task, chosen, datasets)
    if haiku_schemas is not None:
        if task != 'quality':
            raise ValueError("Only the quality task reads Haiku's schema files")
        folder = Path(haiku_schemas)
        files = {db_id: folder / f'{db_id}.md' for db_id in sorted({e['item']['db_id'] for e in assignment})}
        missing = [path.name for path in files.values() if not path.is_file()]
        if missing:
            raise ValueError(f"Haiku's schema file is missing for: {', '.join(missing)}")
        extra['haiku_schemas'] = {db_id: path.read_text(encoding='utf-8') for db_id, path in files.items()}
    return assignment, metadata(task, assignment, extra)
