# Concepts

This document explains the ideas that the rest of the documentation and the code rely on: the council, the two-step decoding of every model answer, the simulated user, the category uses and conditions of the benchmark, and the metrics. It ends with a glossary that maps the paper's terms to the names in the code and in the stored files.

## Question kinds and categories

ABISS generates natural-language questions over a SQLite database. Each question has one of three *kinds*. An *answerable* question has one correct SQL query. An *ambiguous* question has two *meanings*, and each meaning has its own SQL query and its own *hidden knowledge*, the fact that the user knows and that fixes the meaning. An *unanswerable* question cannot be answered from the database, and its *feedback* explains why.

The taxonomy refines the kinds into 13 *categories* (the paper's subcategories). A category is a class in [categories/](../categories), and two flags of the class give its kind: `is_answerable()` and `is_solvable()`. [guides/ADD_CATEGORY.md](guides/ADD_CATEGORY.md) lists the shipped categories and explains how to add one.

## The council

The *council* is a set of LLMs that do the work which needs judgment. In the generation, every council model writes candidate questions (it is then their *writer*), writes the reference SQL of its own candidates, and votes in the council stages of the validation. In the benchmark, the council plays the simulated user and, as the *feedback graders*, judges the feedback of the tested systems. The paper's council has three models: GPT-OSS-120B, Qwen3.5-122B-A10B and Nemotron-3-Super-120B-A12B.

Two rules decide whose vote counts. The *writer rule* of the generation: in every council stage, the writer's vote on its own question is recorded but counts only when the writer is the only voter. With three models, a yes/no stage therefore keeps a question only when both other models vote Yes, while a council of one model counts its own votes. The *self-grading flag* of the benchmark: no council member is left out, also when it is the model of the tested system. Its labels and grades on that system's conversations count like the others and carry a flag, so that self-preference can be measured.

## Two-step decoding

Every model answers in two steps. The *free step* lets the model answer freely, with its makers' recommended sampling values and its reasoning, within a token budget. Its whole text is the *free output*, and the part after the reasoning is the *free answer*. The *copy* then writes that answer into the step's JSON format: a greedy continuation of the same answer under a grammar, without a new prompt. The copy has its own small token allowance (`--copy_max_tokens`).

When the free step finished and the free answer ends with a JSON object that fits the format, checked strictly, that object is the *stated answer* and no copy runs. Prose or a code fence may come before the object, and one closing fence after it. An answer with other text after its JSON, or one cut by its budget, goes to the copy. Reasoning that reaches the budget is closed before the copy. [models/stated_answer.py](../models/stated_answer.py) holds this rule, and every backend shares it.

```mermaid
flowchart LR
    P[prompt] --> F["free step<br/>sampled, with reasoning,<br/>within the budget"]
    F --> Q{"finished, and ends with<br/>a JSON object that fits?"}
    Q -- yes --> S[stated answer]
    Q -- no --> C["copy<br/>greedy, under the format's grammar,<br/>continuing the same answer"]
    S --> A[answer]
    C --> A
```

A council answer whose copy fails is sampled again, up to three tries in all. So is an empty answer of a writer or of the simulated user, and a simulated-user answer that reveals SQL or schema names. Try *r* of sample *i* uses the base seed plus *r*·*n* + *i*, where *n* is the number of samples per prompt. A council answer without a valid try after the last one stops the run, and so does a request longer than the context. A tested system answers once.

A model behind an API cannot continue an answer on its token IDs, so the API backends replace the copy with a second request or with a constrained output. [guides/API_BACKENDS.md](guides/API_BACKENDS.md) explains how each backend differs from the two steps above.

## The generation pipeline

The generation turns a database and a taxonomy into a question file. A *recipe* is one combination of category, database, question style and requested difficulty. In Phase 1, every council model writes `--n_samples` candidate questions per recipe. In Phase 2, the same model writes the reference SQL of each candidate that has one: each answerable question and each meaning of an ambiguous question. A placeholder check and ten validation stages then remove the candidates that fail, and the question file holds the rest.

The stages check different things. Stage 1 removes duplicates, and Stage 2 executes the references. Stages 3, 4, 8, 9 and 10 ask the council to judge the question, its reference, its feedback, its category against the competing categories, and its style. Stages 5, 6 and 7 let the council models write SQL themselves as *challengers*. Stage 5 removes an answerable question whose reference a challenger reaches without the evidence. Stage 6 keeps a question only when a challenger reaches its reference with the withheld information. Stage 7 removes an unanswerable question when the judges accept a challenger's query as an answer. The two meanings of an ambiguous question are kept or removed together. [ARCHITECTURE.md](ARCHITECTURE.md) has the table of the stages with their classes and the kinds that each one checks.

## The benchmark

The benchmark tests Text-to-SQL systems in conversations with a simulated user. It first leaves out each question, or pair of meanings, whose reference reads the current date or time. It then draws a balanced set from the remaining questions of the question files. In each *category use*, every tested system then holds one conversation per question. At each *turn*, the system takes exactly one action: it asks a clarification question, answers with SQL, or answers with feedback that explains why the question cannot be answered. After `--max_steps` clarification questions, a final turn allows only SQL or feedback. The evaluators then score each conversation.

### Category uses

The category use decides what the system's prompt says about the question's category. The paper calls them category modes.

| Category use (`--category_uses`) | Paper | What the system's prompt shows |
| --- | --- | --- |
| `ground_truth` | Ground Truth | the question's correct category |
| `predicted` | Predicted | the category that the system itself predicted in a classification step before the conversation |
| `no_category` | Taxonomy-Only | the definitions of every category, but no category for the question |
| `no_taxonomy` | Taxonomy-Free | neither a category nor the taxonomy |

### Conditions

The main benchmark allows three clarification questions. Two further conditions use the same questions. The *floor* (`--max_steps 0`) asks every system to answer at once. The *oracle* (`--oracle_knowledge`, with `--max_steps 1 --category_uses ground_truth`) keeps the ambiguous questions of the balanced set. It starts each conversation with one completed clarification turn, the question "Could you clarify what you mean?" answered with the meaning's hidden knowledge, and then asks for the final answer. No simulated user is called. Its EX is each system's ceiling once it knows the intended meaning. The launcher [scripts/benchmark/run_full_benchmark.sh](../scripts/benchmark/run_full_benchmark.sh) runs each condition with `CONDITION=main`, `floor` or `oracle`.

### The simulated user

The simulated user answers each clarification question in two parts, *labelling* and *answering*.

In labelling, every council member labels the clarification question as Relevant (it asks for the hidden knowledge), Technical (it asks about parts of the reference SQL) or Irrelevant, and a member that votes Technical also selects the SQL fragments that the question concerns. The label with the most votes wins, and a tie gives Irrelevant. An answerable question allows only Technical or Irrelevant, because it should need no clarification. A clarification question on an unanswerable question receives a fixed refusal sentence without any council call.

In answering, an Irrelevant label receives the fixed refusal sentence in the question's style. Under Relevant or Technical, one council member writes the answer. A draw seeded by the question and the turn orders the members, so every tested system gets its answer from the same member at the same question and turn. A Relevant answer is grounded in the hidden knowledge, and a Technical answer in the fragments that the Technical voters selected. An answer that reveals SQL or schema names is sampled again. After three leaking tries the next member of the order answers, and when every member leaks, the try with the fewest problems is used.

```mermaid
flowchart TD
    Q[clarification question] --> U{question kind}
    U -- unanswerable --> R[fixed refusal sentence]
    U -- answerable or ambiguous --> L["labelling: every council member votes<br/>Relevant, Technical or Irrelevant"]
    L --> W{winning label}
    W -- "Irrelevant, or a tie" --> R
    W -- "Relevant or Technical" --> D["answering: the first member of a<br/>seeded order writes the answer"]
    D --> K{reveals SQL or schema names?}
    K -- no --> A[answer joins the conversation]
    K -- "yes: sample again, then the next member" --> D
```

## Metrics

The evaluators in [evaluators/](../evaluators) score every conversation, and the analysis averages the scores per system, dataset and category use.

| Metric | Paper | What it measures |
| --- | --- | --- |
| Recognition | Rec. | the system's classification step predicts the correct kind |
| Classification | Cls. | the system's classification step predicts the correct category |
| Execution Accuracy | EX | the final SQL returns the same result as the reference of the meaning that the simulated user holds, under the relaxed equivalence of [db_datasets/db_dataset.py](../db_datasets/db_dataset.py) |
| Feedback Accuracy | FB | the system answers an unanswerable question with feedback, and a majority of the feedback graders accepts that feedback given the hidden knowledge |

Recognition and Classification come from the Predicted category use. SQL on an unanswerable question fails EX, and feedback on an answerable or ambiguous question fails both EX and FB. The analysis also reports dialogue statistics of the ambiguous conversations. The Answer Incorporation Rate (AIR) takes the conversations whose first Relevant clarification is followed by another turn, and gives the share in which that turn is SQL or feedback. Turns to Relevant (TTR) is the position of the first Relevant clarification, counting clarifications from 1, over the conversations that have one. [OUTPUTS.md](OUTPUTS.md) maps each metric to its evaluator class and its field in the result file.

## Glossary

The paper and the code name some things differently. This table maps the paper's terms to the names in the code and to the fields of the stored files.

| Paper | Code | Notes |
| --- | --- | --- |
| NLQ object | a question object: `Question` or `QuestionUnanswerable` in [dataset_dataclasses/question.py](../dataset_dataclasses/question.py), one record of a question file | An answerable category gives a `Question`, and every other category gives a `QuestionUnanswerable`. |
| question type: answerable, ambiguous, unanswerable | the *kind* of a category, which `is_answerable()` and `is_solvable()` set | Answerable: both are true. Ambiguous: `is_answerable()` is false and `is_solvable()` is true. Unanswerable: both are false. `is_answerable`, `is_ambiguous` and `is_unanswerable` in [dataset_dataclasses/question.py](../dataset_dataclasses/question.py) test a question's kind. |
| subcategory | a *category*: a class in [categories/](../categories) | Its label is "Name (Subname)", or "Name" alone. A record's `category` field holds the name and the subname. `--categories` takes class names. |
| interpretation | *meaning* | Each meaning of an ambiguous question is one `QuestionUnanswerable` object with `is_solvable` true, its own `hidden_knowledge` and its own `sql`. The two meanings share the fields `question` and `ambiguity_group_id`. Stored names keep the paper's word, such as the event kind `interpretations_not_distinct`. |
| Ground Truth SQL | *reference*, or reference SQL: the field `sql` | `sql` is null for an unanswerable question. Stage 4's class is `GTSatisfaction`. |
| solvable object | a question whose category has `is_solvable()` true: an answerable question or one meaning of an ambiguous question | Phase 2 writes a reference for each solvable object. |
| unanswerable | `is_solvable()` false | The class `QuestionUnanswerable` holds more than the paper's unanswerable questions. It also holds the meanings of ambiguous questions, and its field `is_solvable` tells the two apart. |
| hidden knowledge | the field `hidden_knowledge` of an ambiguous meaning | The fact that fixes the meaning. The simulated user grounds a Relevant answer in it. |
| feedback of an unanswerable question | also the field `hidden_knowledge` | The output model of an unanswerable category names the field `feedback`, and its `get_question` stores the text in `hidden_knowledge`. The feedback graders compare a system's feedback with it. |
| writer | the field `generator_model` | The folder name of the model that wrote the question. |
| the writer never votes | the *writer rule*; the field `wrote_question` of a council vote | The writer's vote is recorded but counts only when the writer is the only voter. |
| the tested system's own votes are flagged | the *self-grading flag*; the field `is_tested_system` of a council vote | The stored value `run_metadata.recusal` of a result file names the benchmark's rule (`RECUSAL_RULE` in [benchmarks/benchmark.py](../benchmarks/benchmark.py)), and the analysis compares it. |
| the two objects of an ambiguous question, one unit in validation | the field `ambiguity_group_id` | `amb_<hash>`, shared by the two meanings, and null for every other question. The meanings' `question_id` values are `q_<hash>_0` and `q_<hash>_1`, with the same hash. |
| requested and measured difficulty | the fields `requested_difficulty` and `question_difficulty` | The writer's prompt asks for `requested_difficulty`. A question with a reference gets `question_difficulty` from its SQL, so the two meanings of a pair can have different levels. An unanswerable question keeps the requested level. |
| the council models that write SQL in Stages 5 to 7 | *challengers* ([validators/challenger_sql.py](../validators/challenger_sql.py)) | Every council model writes SQL with the Phase 2 prompt: without the evidence in Stage 5, with the evidence and the hidden knowledge in Stage 6, and with the question and its evidence alone in Stage 7. Each stage saves every challenger query in its `challenger_attempts`. |
| one witness | one counted challenger whose query decides the stage | Stage 5 removes a question when one counted challenger reaches its reference without the evidence. Stage 6 keeps a question when one counted challenger reaches its reference with the withheld information. Stage 7 removes a question when its judges accept one counted challenger's query as an answer. |
| validation stage | *Stage 1* to *Stage 10*, and the placeholder check before them; a *validation step* is any of the eleven | "Stage" names only these. The simulated user's two parts are *labelling* and *answering*. |
| category mode | *category use*: `ground_truth`, `predicted`, `no_category`, `no_taxonomy` | Taxonomy-Only is `no_category`, and Taxonomy-Free is `no_taxonomy`. The `ground_truth` category use is not the Ground Truth SQL. |
| interaction step | *turn*; `--max_steps` counts the clarification turns | A conversation has at most `--max_steps` clarification turns and one final turn. |
| relevancy label | the labels of the simulated user: Relevant, Technical, Irrelevant; the key `relevancy_votes` of a turn's record | Each council member's label is one vote. |
| Rec., Cls., EX, FB | the fields `recognition`, `classification`, `solved`, `explained` of a conversation | [OUTPUTS.md](OUTPUTS.md) gives each field's evaluator and its values. |
| evaluated system | *tested system*: `--system_models`, `SystemLLM` or a plug-in class | Its name in the result file is `agent_name`. |
