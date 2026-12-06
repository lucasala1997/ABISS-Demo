"""Coordinator commands: create a campaign, show its progress, and package it for one annotator.

Run from the folder that holds annotation_tool/ (the repository root):

    python -m annotation_tool --machine MACHINE.toml --campaign NAME create --task quality ...
    python -m annotation_tool --campaign NAME status
    python -m annotation_tool --machine MACHINE.toml --campaign NAME bundle --annotator A --output A.zip

The annotation interface itself runs through Streamlit (app.py).
"""
import argparse
import json
from pathlib import Path

from . import database, tasks
from .bundle import build_bundle
from .storage import Store


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--store', type=Path, default=Path(__file__).with_name('workspace') / 'campaigns.sqlite3',
                        help='The SQLite file of the campaigns (default: annotation_tool/workspace/campaigns.sqlite3)')
    parser.add_argument('--machine', type=Path,
                        help='The machine file whose [databases] table gives the database root of each dataset')
    parser.add_argument('--campaign', required=True, help='The campaign to create, show or package')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('status', help='Show each annotator\'s saved progress')
    bundle = commands.add_parser('bundle', help='Create a ZIP package for one annotator')
    bundle.add_argument('--annotator', required=True)
    bundle.add_argument('--output', type=Path, required=True)
    create = commands.add_parser('create', help='Create a campaign of one task')
    create.add_argument('--task', required=True, choices=sorted(tasks.TASKS))
    create.add_argument('--annotator', required=True, action='append', help='An annotator; repeat for each one')
    create.add_argument('--items', type=Path, nargs='+',
                        help="Item files in Haiku's format (quality, turns), or the same-failure list (reference)")
    create.add_argument('--ids', type=Path, help='The ids to take: a JSON list, or one id per line')
    create.add_argument('--dataset', help='quality without --items: the dataset of the question or unit ids')
    create.add_argument('--questions', nargs='+', metavar='DATASET=PATH', default=[],
                        help='The question files of the datasets, for example bird_dev=bird_dev.json: '
                             'quality built from ids, and turns')
    create.add_argument('--haiku-schemas', type=Path,
                        help="quality: the folder of Haiku's schema files (<db_id>.md), shown in place of the tool's schema view")
    create.add_argument('--haiku-key', type=Path, help="reference: key_ref.json, which names Haiku's item of each question")
    create.add_argument('--haiku-items', type=Path, nargs='+', help="reference: Haiku's reference items, ref_*.json")
    args = parser.parse_args()
    if args.machine is not None:
        database.use_machine_file(args.machine)
    store = Store(args.store)
    if args.command == 'bundle':
        print(build_bundle(store, args.campaign, args.annotator, args.output))
        return
    if args.command == 'create':
        questions = {}
        for value in args.questions:
            dataset, separator, path = value.partition('=')
            if not separator:
                parser.error(f'--questions takes DATASET=PATH, not {value}')
            questions[dataset] = Path(path)
        assignment, metadata = tasks.prepare(args.task, items=args.items,
                                             ids=tasks.read_ids(args.ids) if args.ids else None,
                                             dataset=args.dataset, question_files=questions,
                                             haiku_key=args.haiku_key, haiku_items=args.haiku_items,
                                             haiku_schemas=args.haiku_schemas)
        store.create(args.campaign, args.task, assignment, args.annotator, metadata)
        print(f'Created {args.campaign}: {args.task}, {len(assignment)} items, annotators {", ".join(args.annotator)}')
    print(json.dumps({ann: {'assigned': assigned, 'complete': done, 'revision': revision}
                      for ann in store.annotators(args.campaign)
                      for done, assigned, revision in [store.progress(args.campaign, ann)]}, indent=2))


if __name__ == '__main__':
    main()
