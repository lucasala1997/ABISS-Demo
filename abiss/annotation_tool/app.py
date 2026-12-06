"""The annotation interface. Run with: python -m streamlit run annotation_tool/app.py

On the coordinator's copy, the sidebar chooses a campaign and an annotator; the store is
annotation_tool/workspace/campaigns.sqlite3, or the file that ABISS_ANNOTATION_STORE names, and
the databases come from the machine file that ABISS_MACHINE_FILE names. In an annotator's
package, client.json names the campaign and the annotator, and the tool opens their items directly.
"""
from copy import deepcopy
import inspect
import json
import os
from pathlib import Path
import sqlite3
import sys

# Streamlit executes this file by path, from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from annotation_tool import database, tasks
from annotation_tool.storage import Store, now
from annotation_tool.taxonomy import LABELS, STYLES

STORE_PATH = Path(os.environ.get('ABISS_ANNOTATION_STORE', Path(__file__).with_name('workspace') / 'campaigns.sqlite3'))
CLIENT_PATH = Path(__file__).with_name('client.json')


@st.cache_data(show_spinner=False)
def schema_data(path):
    return database.schema(path)


def store():
    return Store(STORE_PATH)


def clear_widgets():
    for key in list(st.session_state):
        if key.startswith(('cr_', 'query_')) or key == 'jump':
            del st.session_state[key]


def first_open(rows, entries):
    """The first incomplete item, or the first item when every item is complete."""
    return next((i for i, (row, entry) in enumerate(zip(rows, entries)) if not tasks.is_complete(row, entry)), 0)


def open_session(name, annotator):
    db = store()
    rows, revision = db.load_session(name, annotator)
    manifest = db.manifest(name)
    clear_widgets()
    # The campaign keeps its items in the manifest and compact records in the session.
    st.session_state.update(campaign=name, annotator=annotator, records=rows, revision=revision,
                            task=manifest['task'], entries=manifest['assignment'],
                            descriptions=manifest['metadata'].get('column_descriptions', {}),
                            haiku_schemas=manifest['metadata'].get('haiku_schemas'),
                            save_error=None, refused=None)
    st.session_state.current = first_open(rows, manifest['assignment'])


def persist_current():
    if 'records' in st.session_state:
        persist_item()


def navigate(index):
    persist_current()
    st.session_state.current = index
    st.session_state.jump = index + 1
    # The next item opens at its top (scroll_to_top).
    st.session_state.scrolls = st.session_state.get('scrolls', 0) + 1


def jump_to():
    navigate(int(st.session_state.jump) - 1)


def main():
    st.set_page_config(page_title='ABISS annotation', layout='wide')
    # An open session draws its own compact header in place of the title.
    title = st.empty()
    task_page = False
    try:
        db = store()
        if CLIENT_PATH.exists():
            client = tasks.parse_json(CLIENT_PATH.read_bytes())
            if 'records' not in st.session_state or st.sidebar.button('Reload saved progress'):
                open_session(client['campaign'], client['annotator'])
            task_page = True
            task_view()
            return
        names = db.names()
        if not names:
            st.info('This store has no campaign yet. Create one with: python -m annotation_tool --campaign NAME create ...')
            return
        name = st.sidebar.selectbox('Campaign', names)
        mode = st.sidebar.radio('Workspace', ['Annotate', 'Manage campaign'])
        if mode == 'Manage campaign':
            management(name, db.manifest(name))
            return
        annotator = st.sidebar.selectbox('Annotator', db.annotators(name))
        if st.sidebar.button('Open / resume annotations'):
            open_session(name, annotator)
        if 'records' not in st.session_state:
            st.info('Choose your annotator profile and open the assignment.')
            return
        if (name, annotator) != (st.session_state.campaign, st.session_state.annotator):
            st.info('Open the selected profile to continue.')
            return
        task_page = True
        task_view()
    except (ValueError, OSError, sqlite3.Error) as exc:
        st.error(f'Cannot open the annotation workflow: {exc}')
    finally:
        if not task_page:
            title.title('ABISS annotation')


# --- The three tasks: question quality, reference check and simulated-user turns (tasks.py)

def show_text(text, border=True):
    """Show a text exactly as written: no Markdown, and its line breaks kept."""
    if border:
        with st.container(border=True):
            st.text(text)
    else:
        st.text(text)


def cell(value):
    """A result value as text: NULL for a missing value, and "" for an empty text, which would look blank."""
    if value is None:
        return 'NULL'
    return '""' if value == '' else str(value)


def scroll_to_top():
    """After Back, Next or a jump, show the new item from its top, not at the old scroll position."""
    count = st.session_state.get('scrolls', 0)
    if count != st.session_state.get('scrolled', 0):
        st.session_state.scrolled = count
        # A recent Streamlit runs the script of st.html when asked to; an older one runs it in a component
        # frame. Either way, it only scrolls the page.
        script = f'/* {count} */ (window.parent || window).document.querySelector(\'[data-testid="stMain"]\')?.scrollTo(0, 0);'
        if 'unsafe_allow_javascript' in inspect.signature(st.html).parameters:
            st.html(f'<script>{script}</script>', unsafe_allow_javascript=True)
        else:
            components.html(f'<script>{script}</script>', height=0)


def result_table(rows, count, columns=None, error=None, failed='The query failed when the item was built.'):
    """A query result: its first rows as a table, and its row count."""
    if error is not None or count is None:
        st.caption(failed + (f' SQLite: {error}' if error else ''))
        return
    if count == 0:
        st.caption('The query returned no rows.')
        return
    width = len(rows[0]) if rows else 0
    names = database.unique_columns(columns) if columns else [str(i + 1) for i in range(width)]
    st.dataframe(pd.DataFrame([[cell(v) for v in r] for r in rows], columns=names), hide_index=True, width='stretch')
    shown = f'; the first {len(rows)} are shown' if count > len(rows) else ''
    st.caption(f'{count} row{"s" if count != 1 else ""} in total{shown}.'
               + ('' if columns else ' The columns follow the order of the SELECT list.'))


def description_code(name, table, texts):
    """The table's column descriptions, as the schema prompt writes them after its CREATE TABLE.

    They follow the CREATE TABLE text in a block of their own, wrapped, because their lines are long.
    """
    block = database.description_block([column for column, _ in table['columns']], texts.get(name.lower(), {}))
    if block:
        st.code(block.strip(), language=None, wrap_lines=True)


def schema_view(entry, expanded=False):
    """Every table of the item's database: its CREATE TABLE text, the column descriptions that the
    systems' schema prompt shows, and its first five rows."""
    item = entry['item']
    texts = st.session_state.descriptions.get(entry['dataset'], {}).get(item['db_id'], {})
    path = database.database_file(entry['dataset'], item['db_id'])
    with st.expander(f"Database schema and sample rows: {item['db_id']}", expanded=expanded):
        try:
            for name, table in schema_data(str(path)).items():
                st.markdown(f'**{name}**')
                st.code(table['ddl'], language='sql')
                description_code(name, table, texts)
                if table['example']:
                    st.dataframe(pd.DataFrame(database.as_prompt_text(table['example']),
                                              columns=database.unique_columns([x[0] for x in table['columns']])),
                                 hide_index=True, width='stretch')
        except (OSError, sqlite3.Error):
            st.error('Cannot read the database of this item. Ask the coordinator for a complete copy.')


def haiku_schema_view(entry, text, expanded=False):
    """The database schema as Haiku's annotators read it: each table's CREATE TABLE text, its column
    descriptions and three example rows, exactly the text of Haiku's schema file."""
    with st.expander(f"Database schema and three example rows: {entry['item']['db_id']}", expanded=expanded):
        st.code(text, language=None, wrap_lines=False)


def quality_context(entry, index):
    """The question, its evidence and the schema; the labels and the meanings once the kind is judged.

    The annotator judges the kind of question first, from the text alone (type_from_text): the
    assigned category, the style, the hidden knowledge and the reference SQL appear on the same
    screen once that judgment has an answer.
    """
    item = entry['item']
    kind = item['question_type']
    st.caption(f"{database.display_name(entry['dataset'])} · database {item['db_id']}")
    st.markdown('**Question**')
    show_text(item['question'])
    if item['evidence']:
        st.markdown('**Evidence**')
        show_text(item['evidence'])
    else:
        st.caption('No evidence comes with this question.')
    judged = st.session_state.records[index]['judgment']['type_from_text'] is not None
    if not judged:
        quality_schema(entry, expanded=True)
        return
    cat = LABELS[item['category']]
    st.markdown(f"**Kind:** {kind} · **Assigned category:** {item['category']} · **Assigned style:** {item['question_style']}")
    with st.expander(f"Definition of {item['category']}"):
        st.text(cat['definition'])
        for example in cat['examples']:
            st.text('- ' + example)
    st.caption(f"Style {item['question_style']}: {STYLES[item['question_style']]}")
    count = len(item['meanings'])
    for position, meaning in enumerate(item['meanings']):
        with st.container(border=True):
            if kind == 'unanswerable':
                st.markdown('**Feedback: why the question cannot be answered**')
                show_text(meaning['hidden_knowledge'] or '', border=False)
                continue
            st.markdown(f'**Meaning {position + 1} of {count}**' if count > 1 else '**Reference**')
            if meaning['hidden_knowledge']:
                st.caption('Hidden knowledge: the reading that the user means, in the user\'s own words')
                show_text(meaning['hidden_knowledge'], border=False)
            st.caption('Reference SQL')
            st.code(meaning['reference_sql'] or '', language='sql', wrap_lines=True)
            st.caption('Its result on the database')
            result_table(meaning['result_rows_first_10'], meaning['result_row_count'],
                         failed='No result: the query failed or returned nothing when the item was built.')
    quality_schema(entry)


def quality_schema(entry, expanded=False):
    """Haiku's schema text of the database when the campaign keeps it, else the tool's schema view."""
    haiku_schemas = st.session_state.get('haiku_schemas')
    if haiku_schemas and entry['item']['db_id'] in haiku_schemas:
        haiku_schema_view(entry, haiku_schemas[entry['item']['db_id']], expanded)
    else:
        schema_view(entry, expanded)


def turns_context(entry, index):
    item = entry['item']
    st.caption(f"Question type: {item['question_type']} · Category: {item['category']} · "
               f"Style: {item['question_style']} · Database: {item['db_id']}")
    st.markdown("**The user's original question**")
    show_text(item['question'])
    if item['evidence']:
        st.markdown('**Evidence**')
        show_text(item['evidence'])
    st.markdown('**Hidden knowledge**')
    st.caption('What the user privately knows and the system cannot see. For an ambiguous question, it states which '
               'interpretation the user means, or a fact about the user that the question depends on.')
    if item['hidden_knowledge']:
        show_text(item['hidden_knowledge'])
    else:
        st.caption('None: an answerable question has no hidden knowledge.')
    st.markdown('**Reference SQL**')
    st.caption('The correct SQL for the question. The user does not know SQL, but a Technical reply draws on what '
               'this query expresses.')
    st.code(item['reference_sql'] or '', language='sql', wrap_lines=True)
    st.markdown('**The conversation so far**')
    if not item['conversation_so_far']:
        st.caption('No earlier clarification: this is the first question that the system asks.')
    for turn in item['conversation_so_far']:
        with st.chat_message('assistant', avatar=':material/smart_toy:'):
            st.caption('System')
            show_text(turn['clarification_question'], border=False)
        with st.chat_message('user', avatar=':material/person:'):
            st.caption('User')
            show_text(turn['user_reply'], border=False)
    st.markdown('**The turn that you audit**')
    with st.container(border=True):
        with st.chat_message('assistant', avatar=':material/smart_toy:'):
            st.caption('System: the clarification question')
            show_text(item['clarification_question'], border=False)
        st.markdown(f"Label given by the simulated user: **{item['label']}**")
        if item['reference_lines']:
            st.caption('Reference lines: the plain-language lines about the reference SQL that the reply was written '
                       'from. The writer of the reply saw only these lines, not the hidden knowledge.')
            for line in item['reference_lines']:
                show_text('• ' + line, border=False)
        with st.chat_message('user', avatar=':material/person:'):
            st.caption("User: the simulated user's reply")
            show_text(item['reply'], border=False)
        if tasks.is_fixed_refusal(item):
            st.info('This reply is the fixed refusal sentence. Judge only the label: the tool records "n/a" for '
                    'the other dimensions.')
    # No schema view: Haiku's turn items held no schema, and every task shows what Haiku saw.


def reference_context(entry, index):
    """Haiku's reference item, as Haiku saw it: question, meaning, reference, the systems' results, schema."""
    item = entry['item']
    label = tasks.slash_label(item['category'])
    kind = f' ({tasks.kind_of_label(label)})' if label in LABELS else ''
    st.caption(f"{database.display_name(item['dataset'])} · database {item['db_id']} · category {label}{kind}")
    st.markdown('**Question**')
    show_text(item['question'])
    if item['evidence']:
        st.markdown('**Evidence**')
        show_text(item['evidence'])
    else:
        st.caption('No evidence comes with this question.')
    st.markdown('**The meaning that the user intends**')
    if item['hidden_knowledge']:
        show_text(item['hidden_knowledge'])
    else:
        st.caption('No hidden knowledge: the question is meant as written.')
    other = item['other_meaning_of_the_pair']
    if other:
        with st.expander("The pair's other meaning (for context only)"):
            show_text(other['hidden_knowledge'] or '', border=False)
            st.code(other['sql'] or '', language='sql', wrap_lines=True)
    st.caption('The rows below are the first rows of each result, with each value written as text and cut after '
               '60 characters, as the item gives them.')
    with st.container(border=True):
        st.markdown('**The reference**')
        st.code(item['reference_sql'], language='sql', wrap_lines=True)
        result_table(item['reference_first_rows'], item['reference_row_count'], item['reference_columns'],
                     item['reference_error'], failed='The reference failed when the item was built.')
    answers = item['systems_answers']
    st.markdown(f"**The systems' {len(answers)} most common result{'s' if len(answers) != 1 else ''}**")
    for position, answer in enumerate(answers):
        with st.container(border=True):
            count = answer['systems_with_this_result']
            st.markdown(f"**Result {position + 1}:** {count} system{'s' if count != 1 else ''} returned it. One of "
                        f"{'their' if count != 1 else 'its'} queries:")
            st.code(answer['example_sql'], language='sql', wrap_lines=True)
            result_table(answer['first_rows'], answer['row_count'], answer['columns'], answer['error'],
                         failed='The query failed.')
    query_box(entry, index)
    with st.expander('Schema of the tables that the queries read'):
        for ddl in item['schema']['tables_in_the_queries']:
            st.code(ddl, language='sql')
        st.caption('All tables of the database: ' + ', '.join(item['schema']['all_tables_of_the_database']))
    # No full schema view with sample rows and column descriptions here: Haiku's reference items showed only
    # the tables that the queries read, and both annotators judge from the same information


def run_query(index):
    """Run the annotator's read-only query and count it as one of the item's queries."""
    state = st.session_state
    entry = state.entries[index]
    sql = state.get(f'query_{index}', '').strip()
    if not sql:
        return
    path = database.database_file(entry['dataset'], entry['item']['db_id'])
    state[f'query_result_{index}'] = database.preview(path, sql, limit=QUERY_ROWS)
    persist_current()
    row = state.records[index]
    row['judgment']['queries_run'] += 1
    row['last_saved_at'] = now()
    row['first_saved_at'] = row['first_saved_at'] or row['last_saved_at']
    save_records()


QUERY_ROWS = 30  # rows that the query box shows, as the Haiku check's query helper printed


def query_box(entry, index):
    st.markdown('**Check your doubts on the database**')
    st.caption(f'Read-only, at most three seconds per query, and the first {QUERY_ROWS} rows. Run at most about five '
               'queries per item. A query that runs does not show that it is right.')
    st.text_area('Your read-only query', key=f'query_{index}', height=100,
                 placeholder='SELECT ... FROM ... WHERE ...')
    st.button('Run query', key=f'query_run_{index}', on_click=run_query, args=(index,))
    result = st.session_state.get(f'query_result_{index}')
    if result is not None:
        if result['error']:
            st.error(f"The query failed: {result['error']}")
        elif result['rows']:
            st.dataframe(pd.DataFrame([[cell(v) for v in r] for r in result['rows']], columns=result['columns']),
                         hide_index=True, width='stretch')
            st.caption(f'The first {QUERY_ROWS} rows; more rows exist.' if result['truncated']
                       else f"{len(result['rows'])} row{'s' if len(result['rows']) != 1 else ''}.")
        else:
            st.caption('The query ran and returned no rows.')
    st.caption(f"Queries run on this item: {st.session_state.records[index]['judgment']['queries_run']}")


CONTEXT = {'quality': quality_context, 'turns': turns_context, 'reference': reference_context}


def widget_key(index, key, meaning=None):
    return f'cr_{index}_{key}' + ('' if meaning is None else f'_{meaning}')


def judgment_radio(spec, judgment, entry, index, value, label, key):
    """One radio of the guide's values; the saved value is authoritative over a stale widget."""
    options = tasks.options(spec.name, judgment.key, entry['item'])
    names = dict(zip(judgment.values, judgment.names))
    captions = dict(zip(judgment.values, judgment.captions)) if judgment.captions else None
    st.session_state[key] = value if value in options else None
    st.radio(label, options, index=None, key=key, on_change=persist_current, horizontal=captions is None,
             format_func=lambda v: names.get(v, str(v)),
             captions=[captions[v] for v in options] if captions else None,
             label_visibility='visible' if label != judgment.title else 'collapsed')


def judgments_panel(spec, entry, row, index):
    item = entry['item']
    values = row['judgment']
    asked, auto = tasks.plan(spec.name, item, values)
    st.subheader('Your judgments')
    kind_first = spec.name == 'quality' and values['type_from_text'] is None
    if kind_first:
        # Kind first: the rest of the item and its judgments follow the answer.
        asked = ['type_from_text']
    for key in asked:
        judgment = tasks.judgment_of(spec.name, key)
        with st.container(border=True):
            st.markdown(f'**{judgment.title}** · `{key}`')
            st.markdown(judgment.description)
            if judgment.form == 'choice':
                judgment_radio(spec, judgment, entry, index, values[key], judgment.title, widget_key(index, key))
            elif judgment.form == 'per_meaning':
                for position, value in enumerate(values[key]):
                    label = f'Meaning {position + 1}' if len(values[key]) > 1 else judgment.title
                    judgment_radio(spec, judgment, entry, index, value, label, widget_key(index, key, position))
            else:
                note = widget_key(index, key)
                st.session_state[note] = values[key]
                st.text_area(judgment.title, key=note, on_change=persist_current, label_visibility='collapsed',
                             height=110)
                missing = tasks.missing_text(row, entry)
                if missing:
                    st.warning(missing)
    if kind_first:
        st.info('Judge the kind first, from the question, the evidence and the schema alone. The assigned '
                'category, the style, the meanings and the other judgments then appear on this screen. '
                'You can change this answer later.')
    elif auto:
        shown = ', '.join(f'`{key}` = {json.dumps(value)}' for key, value in auto.items())
        st.caption(f'Not asked for this item, so the tool records: {shown}.')
    if spec.name == 'reference':
        st.caption(f"`queries_run` = {values['queries_run']}, counted from the query box.")


def save_records():
    """Save the session, or keep the edit in this browser and show why the save failed."""
    state = st.session_state
    try:
        state.revision = store().save_session(state.campaign, state.annotator, state.records, state.revision)
        state.save_error = None
    except (ValueError, OSError, sqlite3.Error) as exc:
        state.save_error = str(exc)


def persist_item():
    """Copy the current item's widgets into its record, check it, stamp it and save it."""
    state = st.session_state
    index = state.current
    entry, row = state.entries[index], state.records[index]
    before = deepcopy(row)
    values = dict(row['judgment'])
    for judgment in tasks.TASKS[state.task].judgments:
        if judgment.form == 'per_meaning':
            current = list(values[judgment.key]) if isinstance(values[judgment.key], list) else None
            for position in range(len(entry['item']['meanings'])):
                key = widget_key(index, judgment.key, position)
                if key in state and current is not None:
                    current[position] = state[key]
            values[judgment.key] = current
        elif widget_key(index, judgment.key) in state:
            values[judgment.key] = state[widget_key(index, judgment.key)]
    row['judgment'] = values
    try:
        tasks.normalize_record(row, entry)
    except ValueError as exc:
        state.records[index] = before
        state.refused = str(exc)
        return
    state.refused = None
    if row != before:
        row['last_saved_at'] = now()
        row['first_saved_at'] = row['first_saved_at'] or row['last_saved_at']
    save_records()


def navigation(index, rows, complete, where):
    """Back, Next and Next incomplete, and, at the top, a jump to an item number."""
    total = len(rows)
    columns = st.columns([1, 1, 1.6, 1.3, 0.8] if where == 'top' else [1, 1, 1.6, 2.1], vertical_alignment='bottom')
    columns[0].button('Back', key=f'{where}_back', disabled=index == 0, on_click=navigate, args=(index - 1,))
    columns[1].button('Next', key=f'{where}_next', disabled=index == total - 1, on_click=navigate, args=(index + 1,))
    order = list(range(index + 1, total)) + list(range(index + 1))
    target = next((i for i in order if not complete[i]), index)
    columns[2].button('Next incomplete', key=f'{where}_next_incomplete', disabled=all(complete),
                      on_click=navigate, args=(target,))
    if where == 'top':
        st.session_state.setdefault('jump', index + 1)
        columns[3].number_input('Go to item number', min_value=1, max_value=total, key='jump')
        columns[4].button('Go', on_click=jump_to)


def task_header(spec, index, rows, complete):
    state = st.session_state
    done, total = sum(complete), len(rows)
    title, progress, position = st.columns([1.6, 2, 1.1], vertical_alignment='center')
    with title:
        st.markdown(f'### {spec.title}')
        st.caption(f'Annotator: {state.annotator} · Campaign: {state.campaign}')
    with progress:
        st.progress(done / total, text=f'{done} of {total} items complete')
    with position:
        st.markdown(f'**Item {index + 1} of {total}**')
        st.markdown(':green[**Complete**]' if complete[index] else ':orange[**Not complete yet**]')
    navigation(index, rows, complete, 'top')
    if state.save_error:
        st.error('Autosave failed. Your edits remain in this browser: ' + state.save_error)
    else:
        st.caption('Changes save automatically. You can stop and resume at any time.')
    if state.get('refused'):
        st.error('This change was undone. ' + state.refused)


def task_sidebar(spec):
    """The rules of the task, readable while judging."""
    with st.sidebar:
        st.markdown(f'**{spec.title}**')
        with st.expander('Rules of this task', expanded=True):
            st.markdown(spec.rules)
        if spec.name == 'quality':
            with st.expander('Category and style definitions'):
                for cat in LABELS.values():
                    kind = tasks.kind_of_label(cat['label'])
                    st.markdown(f"**{cat['label']}** ({kind})")
                    st.text(cat['definition'])
                    for example in cat['examples']:
                        st.text('- ' + example)
                st.markdown('**Styles**')
                for style, text in STYLES.items():
                    st.markdown(f'**{style}**')
                    st.text(text)


def task_view():
    state = st.session_state
    rows, entries = state.records, state.entries
    spec = tasks.TASKS[state.task]
    task_sidebar(spec)
    index = state.current
    scroll_to_top()
    complete = [tasks.is_complete(r, e) for r, e in zip(rows, entries)]
    task_header(spec, index, rows, complete)
    left, right = st.columns([1.25, 1], gap='large')
    with left:
        CONTEXT[spec.name](entries[index], index)
    with right:
        judgments_panel(spec, entries[index], rows[index], index)
    st.divider()
    navigation(index, rows, complete, 'bottom')
    hand_back(rows)


def hand_back(rows):
    """The two downloads."""
    state = st.session_state
    st.divider()
    export = store().export(state.campaign, state.annotator, rows)
    first, second = st.columns(2)
    first.download_button('Download annotations and campaign', json.dumps(export, indent=2, ensure_ascii=False),
                          file_name=f'{state.campaign}_{state.annotator}.json', mime='application/json')
    second.download_button('Download judgments only', json.dumps(export['judgments'], indent=2, ensure_ascii=False),
                           file_name=f'{state.campaign}_{state.annotator}_judgments.json', mime='application/json')
    if export['progress']['complete'] == export['progress']['assigned']:
        st.success('All assigned items are complete. Download your annotations to hand them back.')


def management(name, manifest):
    db = store()
    spec = tasks.TASKS[manifest['task']]
    st.header(f'{spec.title}: {name}')
    st.write(f"{len(manifest['assignment'])} items, created {manifest['created_at'][:10]}. The coordinator chooses the "
             'items when the campaign is created (python -m annotation_tool create); this view does not change them.')
    summary = []
    for annotator in db.annotators(name):
        done, assigned, _ = db.progress(name, annotator)
        summary.append({'Annotator': annotator, 'Complete': done, 'Assigned': assigned})
    st.dataframe(summary, hide_index=True, width='stretch')
    with st.expander('Add an annotator with blank judgments'):
        annotator = st.text_input('New annotator name')
        if st.button('Add annotator', disabled=not annotator.strip()):
            try:
                db.add_annotator(name, annotator.strip())
                st.success('Annotator added with the same items and no judgments.')
            except ValueError as exc:
                st.error(str(exc))
    st.download_button('Download blank assignment', json.dumps(manifest, indent=2, ensure_ascii=False),
                       file_name=f'{name}_assignment.json', mime='application/json')


if __name__ == '__main__':
    main()
