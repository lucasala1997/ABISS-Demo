"""Write taxonomy.json from the benchmark's category and style definitions in this repository.

The tool shows each category's label, definition and examples, and each style's definition. An
annotator's package has no benchmark code, so this script copies them into taxonomy.json. Run it
from the repository root, in the benchmark's Python environment, after a change of categories/
or utils/style_and_difficulty_utils.py:

    python -m annotation_tool.build_taxonomy           # rewrite annotation_tool/taxonomy.json
    python -m annotation_tool.build_taxonomy --check   # exit 1 when the file differs from the code
"""
import argparse
import json
from pathlib import Path
import sys

REPOSITORY = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).with_name('taxonomy.json')


def build(repository=REPOSITORY):
    """The taxonomy that the repository's code defines, in the order of the classifier's prompt."""
    sys.path.insert(0, str(repository))
    previous, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        from categories import get_all_categories
        from utils.style_and_difficulty_utils import STYLE_DESCRIPTIONS
    finally:
        sys.path.remove(str(repository))
        sys.dont_write_bytecode = previous
    return {
        'categories': [dict(name=category.get_name(), subname=category.get_subname(), label=category.get_label(),
                            answerable=category.is_answerable(), solvable=category.is_solvable(),
                            definition=category.get_definition(), examples=category.get_examples() or [])
                       for category in get_all_categories()],
        'styles': {style.value: text for style, text in STYLE_DESCRIPTIONS.items()},
    }


def main(check=False, output=OUTPUT):
    built = build()
    if check:
        current = json.loads(output.read_text(encoding='utf-8')) if output.exists() else None
        if current != built:
            print(f'{output.name} differs from the definitions in the code. Run: python -m annotation_tool.build_taxonomy')
            return 1
        print(f'{output.name} matches the code.')
        return 0
    output.write_text(json.dumps(built, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'Wrote {output.name}')
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--check', action='store_true', help='Only report whether taxonomy.json matches the code')
    raise SystemExit(main(check=parser.parse_args().check))
