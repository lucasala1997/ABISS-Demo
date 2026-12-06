"""Tests for the leak check of simulated-user answers: no SQL keywords and no table or column names of the database."""
import sqlite3

from users.answer_check import SchemaNames, find_leakage, read_schema_names


SCHEMA = SchemaNames(
    tables=frozenset({"player", "hero_attribute"}),
    columns=frozenset({"player_api_id", "name", "date", "height"}),
)


class TestFindLeakage:
    def test_capitalised_sql_keywords_and_aggregates_are_flagged(self):
        violations = find_leakage("Just SELECT the rows WHERE the COUNT(id) is high", SCHEMA)
        assert violations == ["SQL keyword SELECT", "SQL keyword WHERE", "SQL function COUNT("]

    def test_lowercase_keywords_in_prose_are_not_flagged(self):
        assert find_leakage("Please select the players from 2020 where possible, and count them.", SCHEMA) == []

    def test_table_column_reference_is_flagged_only_with_schema_names(self):
        assert find_leakage("Use Player.height for that.", SCHEMA) == ["table.column reference Player.height"]
        # Not a table of this database, so not a reference
        assert find_leakage("See e.g. the report.", SCHEMA) == []

    def test_underscore_identifier_equal_to_a_schema_name_is_flagged(self):
        violations = find_leakage("I am player 505942 (Player_API_ID), see the hero_attribute table.", SCHEMA)
        assert violations == ["database name Player_API_ID", "database name hero_attribute"]

    def test_ordinary_words_that_are_column_names_do_not_trigger(self):
        assert find_leakage("I want the name and the date of each player, sorted by height.", SCHEMA) == []

    def test_underscore_word_outside_the_schema_does_not_trigger(self):
        assert find_leakage("Use the my_custom_value field.", SCHEMA) == []

    def test_camel_case_schema_name_of_five_or_more_characters_is_flagged(self):
        """An exact, case-sensitive schema name with an internal capital is a leak."""
        schema = SchemaNames(
            tables=frozenset({"cards"}),
            columns=frozenset({"edhrecrank"}),
            exact_names=frozenset({"cards", "edhrecRank"}),
        )
        assert find_leakage("Sort the cards by their edhrecRank, please.", schema) == ["database name edhrecRank"]

    def test_short_or_lowercase_schema_names_in_plain_text_are_not_flagged(self):
        """Names under five characters, such as IgG, and names without an internal capital stay allowed."""
        schema = SchemaNames(
            tables=frozenset({"laboratory"}),
            columns=frozenset({"igg", "name"}),
            exact_names=frozenset({"Laboratory", "IgG", "name"}),
        )
        assert find_leakage("I want the patients with a high IgG level, listed by name.", schema) == []


def test_read_schema_names_reads_tables_and_columns(tmp_path):
    db_path = tmp_path / "toy.sqlite"
    conn = sqlite3.connect(db_path)
    conn.execute('CREATE TABLE "Player" (player_api_id INTEGER, "Full Name" TEXT)')
    conn.commit()
    conn.close()

    names = read_schema_names(str(db_path))
    assert names.tables == frozenset({"player"})
    assert names.columns == frozenset({"player_api_id", "full name"})
    # The names as the database writes them, for the case-sensitive pattern
    assert names.exact_names == frozenset({"Player", "player_api_id", "Full Name"})
