"""The rubrics of rubrics.py equal the shipped guides: fields, order, values and descriptions.

A description in the tool may differ from its guide only by the replacements listed here, each of
which turns a JSON field, a file or an output instruction into what a human sees in the tool, and
by a capital first letter.
"""
import re

from annotation_tool import tasks
from annotation_tool.taxonomy import LABELS
from annotation_tool.tests.guide_text import adapt, check_descriptions, guide, numbered, output_keys, section

# Each replacement turns a JSON field, a file or an output instruction into what the tool shows or records.
QUALITY_ADAPTATIONS = {
    'type_from_text': [('`category`', 'the assigned category'),
                       ('Write the kind.', 'Choose the kind.')],
    'realistic': [('Use null for Improper Question', 'The tool records null for Improper Question')],
    'style_ok': [('in `taxonomy.md`', 'in the style definitions')],
    'category_ok': [('of `taxonomy.md`', 'of the category definitions'),
                    ('write the better category in `better_category`.', 'choose the better category.')],
    'better_category': [('write the better category in `better_category`.', 'choose the better category.'),
                        ('Use `null` for `better_category` when `category_ok` is true.',
                         'The tool records null when the assigned category is correct.')],
    'sql_ok': [('a list with one value per meaning, in order.', 'one value per meaning, in order.'),
               ('Null for an unanswerable item.', 'The tool records null for an unanswerable item.')],
    'disambiguation_ok': [('a list with one value per meaning.', 'one value per meaning.'),
                          ('Null otherwise.', 'The tool records null otherwise.')],
    'both_readings_natural': [('Null otherwise.', 'The tool records null otherwise.')],
    'ambiguity_matches_category': [('Null otherwise.', 'The tool records null otherwise.')],
    'feedback_ok': [('Null otherwise.', 'The tool records null otherwise.')],
    'truly_unanswerable': [('Null otherwise.', 'The tool records null otherwise.')],
}
TURN_ADAPTATIONS = {
    'label_correct': [('is `label` the right label', 'is the given label the right label'),
                      ('the rules above', 'the rules of this task'),
                      ('give the label that you think is right in `correct_label`.', 'choose the label that you think is right.'),
                      ('Otherwise set `correct_label` to null.', 'Otherwise the tool records null.')],
    'correct_label': [('When you answer `"no"`,', 'When you answer `"no"` to the label question,'),
                      ('give the label that you think is right in `correct_label`.', 'choose the label that you think is right.'),
                      ('Otherwise set `correct_label` to null.', 'Otherwise the tool records null.')],
    'answer_complete': [('Answer `"n/a"` for the fixed sentence.', 'The tool records `"n/a"` for the fixed sentence.')],
    'comment': [('Otherwise an empty string.', 'Otherwise leave it empty.')],
}
REFERENCE_ADAPTATIONS = {
    'verdict': [('Your task is to judge **whether the reference correctly answers the question as the user means it**.',
                 'Judge whether the reference correctly answers the question as the user means it.')],
    'form_only': [('Also answer `form_only`: ', '')],
    'reason': [('the verdict', 'the verdict.')],
}



def test_quality_rubric_equals_the_guide():
    text = guide('quality')
    judged = numbered(section(text, 'The judgments'))
    output = ' '.join(section(text, 'Output').split())
    spec = tasks.QUALITY
    assert [spec.id_key] + [j.key for j in spec.judgments] == output_keys('quality')
    assert list(judged) == [j.key for j in spec.judgments if j.key != 'better_category']
    sources = {key: text for key, (_, text) in judged.items()}
    # better_category is described inside category_ok and in the Output section
    sources['better_category'] = (re.search(r'If false, write the better category in `better_category`\.', judged['category_ok'][1]).group(0)
                                  + ' ' + re.search(r'Use `null` for `better_category` when `category_ok` is true\.', output).group(0))
    check_descriptions(spec, sources, QUALITY_ADAPTATIONS)
    # Values: true (correct), false (incorrect); null is what the tool records when a judgment does not apply.
    assert 'Answer each with `true` (correct), `false` (incorrect) or `null` (does not apply).' in text
    for j in spec.judgments:
        if j.key not in ('type_from_text', 'better_category', 'notes'):
            assert (j.values, j.names) == ((True, False), ('true (correct)', 'false (incorrect)')), j.key
    assert tasks.judgment_of('quality', 'type_from_text').values == ('answerable', 'ambiguous', 'unanswerable')
    assert 'whether the question is answerable, ambiguous or unanswerable' in judged['type_from_text'][1]
    # The better category is one of the categories, by their labels (taxonomy.json).
    assert tasks.judgment_of('quality', 'better_category').values == tuple(LABELS)
    # "A list with one value per meaning" for the two per-meaning judgments; notes are text.
    assert [j.key for j in spec.judgments if j.form == 'per_meaning'] == \
        [key for key, (_, text) in judged.items() if 'one value per meaning' in text]
    assert tasks.judgment_of('quality', 'notes').form == 'text'


def test_turn_rubric_rules_and_fixed_sentence_equal_the_guide():
    text = guide('turns')
    judged = numbered(section(text, 'What to judge'))
    spec = tasks.TURNS
    assert [spec.id_key] + [j.key for j in spec.judgments] == output_keys('turns')
    assert list(judged) == [j.key for j in spec.judgments if j.key != 'correct_label']
    sources = {key: text for key, (_, text) in judged.items()}
    sources['correct_label'] = re.search(r'When you answer `"no"`, give .*? to null\.', judged['label_correct'][1]).group(0)
    check_descriptions(spec, sources, TURN_ADAPTATIONS)
    values = re.findall(r'`"([^"]+)"`', re.search(r'answer each dimension with (.*?)\.', text).group(1))
    labels = re.search(r'labels the clarification question as (\w+), (\w+) or (\w+)\.', text).groups()
    for j in spec.judgments:
        if j.form == 'choice':
            expected = labels if j.key == 'correct_label' else tuple(values)
            assert j.values == j.names == expected, j.key
    # The fixed refusal, in its three styles, as the Irrelevant-reply rule writes it.
    rule = next(line for line in section(text, "The benchmark's rules for the simulated user").split('\n- ')
                if line.startswith('Irrelevant reply:'))
    assert tuple(re.findall(r'"([^"]+\.)"', ' '.join(rule.split()))) == tasks.FIXED_REFUSALS
    # The rules that the annotator reads while judging are the guide's, verbatim.
    flat = ' '.join(spec.rules.split())
    for title in ('What you are auditing', "The benchmark's rules for the simulated user", 'Styles'):
        assert ' '.join(section(text, title).split()) in flat, title
    assert ' '.join(section(text, 'What to judge').split('Be strict but fair.')[1].split()) in flat


def test_reference_rubric_equals_the_guide():
    text = guide('reference')
    line = re.search(r'```json\n(.*?)\n```', text, re.S).group(1)
    spec = tasks.REFERENCE
    assert [spec.id_key] + [j.key for j in spec.judgments] == re.findall(r'"(\w+)":', line)
    verdicts = dict(re.findall(r'^- `(\w+)`: (.*)$', section(text, 'Verdicts'), re.M))
    verdict = tasks.judgment_of('reference', 'verdict')
    assert verdict.values == verdict.names == tuple(verdicts) == tuple(re.findall(r'"(\w+)"', line.split('"verdict":')[1].split(', "form_only"')[0]))
    assert verdict.captions == tuple(verdicts.values())  # the definitions, verbatim
    form_only = tasks.judgment_of('reference', 'form_only')
    assert form_only.values == form_only.names == tuple(re.findall(r'"(\w+)"', line.split('"form_only":')[1].split(', "reason"')[0]))
    sources = {'verdict': re.search(r'Your task is to judge \*\*.*?\*\*\. You do not judge .*? hard\.', text).group(0),
               'form_only': re.search(r'Also answer `form_only`: .*?Otherwise `no`\.', ' '.join(section(text, 'Verdicts').split())).group(0),
               'reason': re.search(r'"reason": "([^"]+)"', line).group(1)}
    check_descriptions(spec, sources, REFERENCE_ADAPTATIONS)
    assert tasks.judgment_of('reference', 'reason').form == 'text'
    assert tasks.judgment_of('reference', 'queries_run').form == 'count'
