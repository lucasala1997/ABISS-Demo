"""Tests of the column descriptions in BIRD's format (db_datasets/column_descriptions.py): their place in the
schema prompt, in the prompts of the tested systems and the judges, and in the simulated user's reference lines."""
import sqlite3

import pytest

from db_datasets.column_descriptions import (
    column_descriptions_sha256, description_text, load_column_descriptions,
)
from db_datasets.db_dataset import DBDataset
from db_datasets.sql_schema_prompts import generate_schema_prompt
from tests.helpers.users import SQL, FakeCouncilModel, user_turn, answer_prompts, says, technical
from users.simulated_user import SimulatedUser
from users.sql_ast import format_nodes_as_nl, parse_sql_to_nodes

HEADER = "original_column_name,column_name,column_description,data_format,value_description\n"


def make_database(folder, with_descriptions: bool = True):
    """A database 'bank' with a district table of opaque columns, and BIRD-style description files."""
    folder.mkdir(parents=True)
    conn = sqlite3.connect(folder / "bank.sqlite")
    conn.execute("CREATE TABLE district (district_id INTEGER, A4 TEXT, status TEXT)")
    conn.execute("CREATE TABLE note (id INTEGER, body TEXT)")
    conn.executemany("INSERT INTO district VALUES (?, ?, ?)", [(1, "1204953", "A"), (2, "95907", "B")])
    conn.execute("INSERT INTO note VALUES (1, 'hello')")
    conn.commit()
    conn.close()
    if with_descriptions:
        descriptions = folder / "database_description"
        descriptions.mkdir()
        # Another case than the table's name, a byte-order mark, a line break inside a field, and
        # the columns in another order than the table's
        (descriptions / "District.csv").write_bytes(("﻿" + HEADER
            + 'status,,repayment status,text,"\'A\' stands for finished;\n\'B\' stands for running"\n'
            + "a4,number of inhabitants ,,text,\n"
            + "district_id,district id,district id,integer,\n").encode("utf-8"))
        # A Windows-1252 file whose only entries say nothing beyond the column names
        (descriptions / "note.csv").write_bytes((HEADER + "id,id,,integer,\nbody,Body,body,text,\n").encode("cp1252"))
    return folder / "bank.sqlite"


def test_a_description_keeps_only_the_fields_that_say_more_than_the_column_name():
    assert description_text("A4", "number of inhabitants ", "", "") == "number of inhabitants"
    assert description_text("status", "", "repayment status", "'A' stands for\nfinished") == \
        "repayment status. Values: 'A' stands for finished"
    assert description_text("gender", "", "", "F: female") == "Values: F: female"
    # An expanded name or description that repeats the column name, and a data format, add nothing
    assert description_text("district_id", "district id", "District ID", "") is None


def test_bird_files_load_whatever_their_encoding_and_header(tmp_path):
    db_path = make_database(tmp_path / "bank")
    # One more empty header column, as in one BIRD file, is ignored
    descriptions = tmp_path / "bank" / "database_description"
    (descriptions / "extra.csv").write_text(HEADER.strip() + ",\nx,expanded x,,text,,\n", encoding="cp1252")
    loaded = load_column_descriptions(db_path.parent)
    assert loaded["district"] == {"status": "repayment status. Values: 'A' stands for finished; 'B' stands for running",
                                  "a4": "number of inhabitants"}
    assert loaded["note"] == {}
    assert loaded["extra"] == {"x": "expanded x"}


def test_the_schema_prompt_puts_the_descriptions_between_the_table_and_its_rows(tmp_path):
    prompt = generate_schema_prompt(str(make_database(tmp_path / "bank")), num_rows=2)
    district = prompt[prompt.index("CREATE TABLE district"):prompt.index("CREATE TABLE note")]
    block = (" \n /* \n Column descriptions: \n A4: number of inhabitants \n "
             "status: repayment status. Values: 'A' stands for finished; 'B' stands for running \n */")
    # The table's column order and spelling (A4, where the file says a4), and the block before the example rows
    assert block in district
    assert district.index("Column descriptions") < district.index("2 example rows")
    # A table whose file says nothing informative gets no block
    assert "Column descriptions" not in prompt[prompt.index("CREATE TABLE note"):]


def test_a_database_without_descriptions_keeps_the_schema_prompt_unchanged(tmp_path):
    with_folder = generate_schema_prompt(str(make_database(tmp_path / "a" / "bank")), num_rows=2)
    without_folder = generate_schema_prompt(str(make_database(tmp_path / "b" / "bank", with_descriptions=False)),
                                            num_rows=2)
    assert "Column descriptions" not in without_folder
    # Removing the description blocks from the described prompt gives the plain one
    assert with_folder.replace(
        " \n /* \n Column descriptions: \n A4: number of inhabitants \n "
        "status: repayment status. Values: 'A' stands for finished; 'B' stands for running \n */", "") == without_folder


def test_the_hash_follows_the_description_files(tmp_path):
    db_path = make_database(tmp_path / "bank")
    first = column_descriptions_sha256(db_path.parent)
    assert first is not None and first == column_descriptions_sha256(db_path.parent)
    (db_path.parent / "database_description" / "note.csv").write_text(HEADER + "body,the text of the note,,text,\n")
    assert column_descriptions_sha256(db_path.parent) != first
    assert column_descriptions_sha256(make_database(tmp_path / "plain", with_descriptions=False).parent) is None


def test_a_tested_system_and_a_judge_see_the_descriptions_in_their_prompts(tmp_path):
    # Every prompt that shows the schema goes through generate_schema_prompt, so a system's prompt
    # and a judge's prompt both carry the description block of a described database
    from categories import get_all_categories
    from categories.answerable import AnswerableWithoutEvidenceCategory
    from dataset_dataclasses.question import Question, QuestionDifficulty, QuestionStyle
    from agents.prompts.system_category_prompt import (
        get_category_classification_prompt, get_category_classification_response_model,
    )
    from validators.prompts.sql_judge_prompt import get_gt_satisfaction_prompt

    make_database(tmp_path / "root" / "bank")
    db = DBDataset(db_root_path=str(tmp_path / "root"), db_name="test")
    question = Question(db_id="bank", question="How many people live in each district?", evidence=None,
                        sql="SELECT A4 FROM district", category=AnswerableWithoutEvidenceCategory(),
                        question_style=QuestionStyle.FORMAL, question_difficulty=QuestionDifficulty.SIMPLE)
    categories = get_all_categories()
    system_prompt = get_category_classification_prompt(
        db, question, categories, get_category_classification_response_model(categories))
    judge_prompt = get_gt_satisfaction_prompt(db, question)
    for prompt in (system_prompt, judge_prompt):
        assert "Column descriptions: \n A4: number of inhabitants" in prompt
    db.close_connections()


# --- The dataset's column descriptions in the reference lines ---------------------------------------

def _school_database(root, with_descriptions: bool):
    """A database "school" whose students table has a description for enrollment_date and none for name."""
    folder = root / "school"
    folder.mkdir(parents=True)
    conn = sqlite3.connect(folder / "school.sqlite")
    conn.execute("CREATE TABLE students (name TEXT, enrollment_date TEXT)")
    conn.commit()
    conn.close()
    if with_descriptions:
        (folder / "database_description").mkdir()
        (folder / "database_description" / "students.csv").write_text(
            "original_column_name,column_name,column_description,data_format,value_description\n"
            "name,,,text,\n"
            "enrollment_date,,the day on which the student enrolled,text,\n", encoding="utf-8")
    return DBDataset(db_root_path=str(root), db_name="test")


@pytest.mark.parametrize("with_descriptions", [True, False], ids=["with descriptions", "without descriptions"])
def test_technical_lines_show_the_datasets_column_descriptions(tmp_path, with_descriptions):
    """Over a database with a description for one column and none for another, the line that
    names the described column ends with its description and the other line is unchanged. Without descriptions,
    as in Spider, every line equals the line without descriptions."""
    member = FakeCouncilModel("m1", label=technical(1, 3), answer=says("By name, newest first."))
    user = SimulatedUser(_school_database(tmp_path, with_descriptions), [member], "council")
    conv = user_turn("How should I list them?")
    [votes] = user.get_response([conv])

    ordering = "Order by: enrollment date from students from highest to lowest"
    expected = ["Use: name from students (specifically the name field)",
                ordering + " (enrollment date from students: the day on which the student enrolled)"
                if with_descriptions else ordering]
    assert votes.resolved_fragments == expected
    [prompt] = answer_prompts(member)
    assert all(f"- {line}\n" in prompt for line in expected)
    if not with_descriptions:
        assert votes.resolved_fragments == format_nodes_as_nl(parse_sql_to_nodes(SQL), {1, 3})
