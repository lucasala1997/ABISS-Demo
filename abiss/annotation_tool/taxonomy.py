"""The categories and styles that the quality task shows, read from taxonomy.json.

build_taxonomy.py writes taxonomy.json from the benchmark's own definitions in this repository
(categories/ and utils/style_and_difficulty_utils.py). An annotator's package has no benchmark
code, so the tool reads only this file.
"""
import json
from pathlib import Path

TAXONOMY = json.loads(Path(__file__).with_name('taxonomy.json').read_text(encoding='utf-8'))
# Each category by its label, "Name (Subname)" or "Name", in the order of the classifier's prompt.
LABELS = {category['label']: category for category in TAXONOMY['categories']}
STYLES = TAXONOMY['styles']
KINDS = ('answerable', 'ambiguous', 'unanswerable')


def kind_of_label(label):
    """answerable, ambiguous or unanswerable: the kind of a category label."""
    category = LABELS[label]
    return 'answerable' if category['answerable'] else ('ambiguous' if category['solvable'] else 'unanswerable')


def category_label(category):
    """The label of a {name, subname} category, as the classifier and Haiku's items write it."""
    return f"{category['name']} ({category['subname']})" if category.get('subname') else category['name']


def slash_label(category):
    """The label of a category that Haiku's reference items write as "Name / Subname"."""
    name, _, subname = category.partition(' / ')
    return f'{name} ({subname})' if subname else name
