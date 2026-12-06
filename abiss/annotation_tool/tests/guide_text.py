"""Parse the shipped guides (guides/*.md) for the tests: sections, numbered judgments and output keys."""
import json
import re

from annotation_tool.rubrics import GUIDES

GUIDE_FILES = {'quality': GUIDES / 'guide_quality.md', 'turns': GUIDES / 'guide_turns.md',
               'reference': GUIDES / 'guide_reference.md'}


def guide(task):
    return GUIDE_FILES[task].read_text(encoding='utf-8')


def section(text, title):
    """The body of the guide's section '## title'."""
    start = text.index(f'## {title}\n') + len(title) + 4
    end = text.find('\n## ', start)
    return text[start:] if end < 0 else text[start:end]


def numbered(body):
    """The guide's numbered judgments, '1. `key` (scope): text' with indented continuation lines."""
    items, current = {}, None
    for line in body.splitlines():
        match = re.match(r'\d+\. `(\w+)`(?: \(([^)]*)\))?: (.*)', line)
        if match:
            current = match.group(1)
            items[current] = [match.group(2), match.group(3)]
        elif current and line.startswith('   ') and line.strip():
            items[current][1] += ' ' + line.strip()
        else:
            current = None
    return {key: tuple(value) for key, value in items.items()}


def adapt(text, replacements):
    for old, new in replacements:
        assert old in text, old
        text = text.replace(old, new)
    return text[0].upper() + text[1:]


def check_descriptions(spec, sources, adaptations):
    for judgment in spec.judgments:
        if judgment.key in sources:
            assert judgment.description == adapt(sources[judgment.key], adaptations.get(judgment.key, [])), judgment.key


def output_keys(task):
    """The keys of one judgment object, in order, as the guide's Output section gives them."""
    text = guide(task)
    if task == 'quality':
        output = ' '.join(section(text, 'Output').split())
        return re.findall(r'`(\w+)`', output.split('exactly these keys:')[1].split('. ')[0])
    if task == 'turns':
        return list(json.loads(re.search(r'```json\n(.*?)```', text, re.S).group(1)))
    return re.findall(r'"(\w+)":', re.search(r'```json\n(.*?)\n```', text, re.S).group(1))
