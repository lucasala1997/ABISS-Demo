# Adding a dataset

This guide explains how ABISS reads databases, how to set up the paper's two datasets, and how to run the pipelines on a dataset of your own. The repository ships no databases.

## What ABISS reads

ABISS reads SQLite databases only. Every query runs through Python's `sqlite3` module on a read-only connection. A dataset is a root folder with one folder per database, in BIRD's layout:

- one folder per database, directly under the root
- one SQLite file whose name matches the folder name: `<root>/<db_id>/<db_id>.sqlite`
- optionally, a `database_description/` folder of CSV files that describe the columns, as BIRD has and Spider does not

A folder without such a file is not a database. The generation stops before it loads any model when the root holds no database, for example when it points at the folder above the database folders.

The code reads the schema and sample rows directly from the SQLite file, so you need to compute nothing in advance. During both pipelines, the code reads the schema, takes sample rows for the prompts, executes SQL read-only and under a time limit, and compares results under the benchmark's relaxed equivalence rule.

## The paper's datasets

The paper uses 11 databases of BIRD's development set and 11 databases of Spider's test set. Download them from the datasets' own pages, under their own licences: BIRD from [bird-bench.github.io](https://bird-bench.github.io/) and Spider from [yale-lily.github.io/spider](https://yale-lily.github.io/spider). The protocol files [configs/paper/generation_bird.toml](../../configs/paper/generation_bird.toml) and [configs/paper/generation_spider.toml](../../configs/paper/generation_spider.toml) list the databases in `db_ids`.

```text
datasets/
├── bird_dev/
│   └── dev_databases/
│       ├── california_schools/
│       │   ├── california_schools.sqlite
│       │   └── database_description/
│       └── ...
└── spider/
    └── test_database/
        ├── company_employee/
        │   └── company_employee.sqlite
        └── ...
```

For BIRD, the root is the `dev_databases` folder of BIRD's development set, which holds exactly these 11 databases. For Spider, the root must be the `test_database` folder of Spider's release, never its `database` folder. The `database` folder holds only the databases of Spider's training and development sets, and two of the paper's databases, `customers_and_orders` and `e_commerce`, are missing there. The `test_database` folder holds every Spider database, so a Spider run must choose the eleven with `--db_ids`, as the protocol file does.

The paper's runs read the files below. Compare your files with these SHA-256 hashes before you run, for example with `sha256sum datasets/bird_dev/dev_databases/*/*.sqlite` (`shasum -a 256` on macOS):

| Dataset | Database | SHA-256 of `<db_id>.sqlite` |
| --- | --- | --- |
| BIRD | `california_schools` | `986817d793479801ed55133e55aa27e335422c0cd3866b54a3d6317b7c5f09c1` |
| BIRD | `card_games` | `c98bdb57fe7474da798b407785544b9af0daaad5d61fd21e2a73309493bc1227` |
| BIRD | `codebase_community` | `92101be6d2a9f6adceea59d38f6d1c556087f9eea1432432a21268cb1348036d` |
| BIRD | `debit_card_specializing` | `b3d149ad05746dbbe5116e229e17e18f09c39db43cf117d9ef3441753608b691` |
| BIRD | `european_football_2` | `e4d361dbeec6591a4b315877c0c481da05c8ff5a3d389b34d6e17b6f15bee4e0` |
| BIRD | `financial` | `d15d89cdb068a202b6f2b99342af44dffc1d52545b39ceaf62efdc0ba570101e` |
| BIRD | `formula_1` | `17185981cd747f6cdc374cb02a6096db3130e6ec2ddc582fe1686a28fb4c4c8a` |
| BIRD | `student_club` | `eb89bcfe97eefa386a27904ec5aa15159811a7eac894ec659a36e48fa9f76b77` |
| BIRD | `superhero` | `75e94a2c3236ee3bb2c01fb97a1c4b4c1c269bcefd4eab1d04be323d2d0825b1` |
| BIRD | `thrombosis_prediction` | `e7e16d74b4731b4b8d33fdbe8c29cd5622620788ce8d1f335631f65fc7cf1db9` |
| BIRD | `toxicology` | `f5fa7f21af1ad878ff8fef1b0582b8cb2d7ed63dbac65ff16d2ba05667650c5b` |
| Spider | `company_1` | `a58f492277a8b1bfa575746ac8b06dcbaed059c2a24ba6eb6090debc8b6c892f` |
| Spider | `company_employee` | `86574c9edbecd80ded437d9439d6f81def0973816b1c8af8d007335e62565378` |
| Spider | `company_office` | `4514dd10d9257ccaa08acff4d272595b6d92819575c736393f89e72f956c9915` |
| Spider | `customer_complaints` | `495dbacbcd3ea5afb6c659a99cc10ef524213b66f692a8803942924d93bdb4a9` |
| Spider | `customer_deliveries` | `e4d269a357190432d3f0b154070dccf1cc5f7f7715571c1597e2fdd9ee47d485` |
| Spider | `customers_and_orders` | `061d322d229fc3d0057da9f75096285a817e3f464e7023263297161256e4b5b0` |
| Spider | `customers_card_transactions` | `c2cde3ed8c5a33dd1f708a657ef9fab552c1a74ce19010bcc0dbff37ce708d62` |
| Spider | `department_store` | `48cd35afc5b1b2eb9c10817ef20e5ce77f607d5cf27d8aeff6171446f2b904a2` |
| Spider | `e_commerce` | `5fc39a43d1eb5da15b3a18701579cbdd2420e4fd266a1286416941ea7a70b856` |
| Spider | `hr_1` | `5e3358561f210b2f75d9ced5eafc13744c773f3f27eb8e0967afddd21fb25350` |
| Spider | `store_product` | `f36004a47e0a221b56b5eab99198f0f234161399f745545b9a39338ca77a64ba` |

Every generation run records the hash of each database file in its run settings (`database_sha256`), and a resume against other files is refused.

To check the layout, list the SQLite files under each root. Each database folder should hold one `.sqlite` file, with no extra folder between the root and the database folder:

```bash
find datasets/bird_dev/dev_databases -maxdepth 2 -name '*.sqlite' | head
find datasets/spider/test_database -maxdepth 2 -name '*.sqlite' | head
```

## A dataset of your own

1. **Lay out the databases.** Put each SQLite file at `<root>/<db_id>/<db_id>.sqlite`. Add column descriptions if you have them (see below).
2. **Choose the dataset's label.** `--db_name` is a label of the dataset, such as `bird_dev`, and names neither a database nor a folder. The generation records it in its run settings, the benchmark writes it into each result file as `dataset_name`, and the analysis groups result files by it. So give every run on one dataset the same label.
3. **Add the root to your machine file.** In the `[databases]` table of your machine file, map the label to the root: `my_dataset = "/data/my_dataset"`. With the machine file, the label selects the root. Without it, pass the root with `--db_root_path`.
4. **Write the protocol files.** Copy [configs/paper/generation_bird.toml](../../configs/paper/generation_bird.toml) and [configs/paper/benchmark_bird.toml](../../configs/paper/benchmark_bird.toml), and set `db_name` to your label in both. In the generation's file, set `db_ids` to your databases, or leave it out to use every database under the root. The benchmark evaluates the questions of its question files, and its `--db_ids` keeps only the questions of some databases.
5. **Run a small generation first.** Generate on one database (`--db_ids`, `--n_samples 1`) and check that no prompt exceeds the context (see [Large schemas](#large-schemas)). Then run the full generation, and the benchmark with the same label.

```bash
python do_question_generation.py --config configs/my_generation.toml --machine my_machine.toml \
  --db_ids my_first_database \
  --intermediate_results_folder outputs/checkpoints/my_dataset \
  --output_path outputs/question_generation/my_dataset_questions.json
```

## Column descriptions

The column descriptions use BIRD's format, which is the common format for every dataset: a folder `database_description/` beside the SQLite file, with one CSV file per table, named after the table (case does not matter), and these columns:

| Column | Use |
| --- | --- |
| `original_column_name` | the column's name in the database (case does not matter) |
| `column_name` | an expanded name, shown when it says more than the column name |
| `column_description` | a description, shown when it says more than the expanded name |
| `data_format` | ignored, because the CREATE TABLE statement gives the type |
| `value_description` | what the stored values mean, such as codes, units or ranges |

The files may be UTF-8 (with or without a byte-order mark) or Windows-1252, and a field may contain line breaks. Each table's descriptions form one SQL comment between its CREATE TABLE statement and its example rows, one line per column, in the table's column order ([db_datasets/column_descriptions.py](../../db_datasets/column_descriptions.py)). A column whose fields say nothing beyond its name gets no line, and a database without the folder keeps the plain schema prompt. The files are used as the dataset ships them. BIRD's contain some errors: in `financial`, for example, the dates are described as YYMMDD but are stored as YYYY-MM-DD. The run settings record a hash of the description files of each database (`column_descriptions_sha256`).

The simulated user reads the same descriptions. When a Technical answer is written from lines that describe parts of the reference SQL, each line that names a column with its table ends with that column's description, for example `Use: A11 from district (specifically the A11 field) (A11 from district: average salary)` ([users/sql_ast.py](../../users/sql_ast.py)). A database without descriptions keeps its lines unchanged.

## Databases in WAL mode

The code opens every database with SQLite's `immutable=1` option (`open_read_only_connection` in [db_datasets/sql_schema_prompts.py](../../db_datasets/sql_schema_prompts.py)). SQLite then reads only the main database file and ignores a write-ahead log (WAL) beside it. So in a database that uses WAL mode, rows that were committed to the log but not yet copied into the main file are invisible to ABISS, and the file's hash in the run settings does not cover them either.

A database uses WAL mode when a `<db_id>.sqlite-wal` file lies beside it, or when `sqlite3 <db_id>.sqlite "PRAGMA journal_mode;"` prints `wal`. A run warns about every database whose log holds data. The warning asks for `PRAGMA wal_checkpoint(TRUNCATE)`, which copies the log into the main file but leaves the database in WAL mode, so a later write goes into a log again. Before the first run on the database, use the command below instead: it copies the log into the main file and leaves WAL mode. This changes the file and therefore its hash:

```bash
sqlite3 path/to/<db_id>/<db_id>.sqlite "PRAGMA journal_mode=DELETE;"
```

## Large schemas

Every generation prompt that shows the schema holds each table's CREATE TABLE statement, its column descriptions and its first rows. A database with many or wide tables can give a prompt longer than the models' context (32,768 tokens, `MAX_MODEL_LEN` in [utils/model_configs.py](../../utils/model_configs.py)), and such a request stops the run.

`--schema_rows N` of the generation sets the number of sample rows per table in every generation prompt that shows the schema: the writers', the challengers' and the judges'. The default is 5, the paper's value, and 0 shows no rows. A smaller number shortens these prompts. It is a protocol setting, because it changes what the council sees: a run with another value records it in its run settings, and a resume with another value is refused. The benchmark's prompts always show 5 rows per table. A run that stopped on a long prompt can also continue with a larger context ([REPRODUCIBILITY.md](../REPRODUCIBILITY.md#a-run-that-exceeds-the-context)).

## Common problems

- The SQLite file name does not match the folder name.
- The root is the folder above the database folders.
- For Spider, the root is the `database` folder instead of `test_database`.
- A database of `--db_ids` does not exist under the root.
- The downloaded files were not unpacked into one folder per database.
- The files are not readable by the user who runs ABISS.
- A database in WAL mode still has its log beside it.
