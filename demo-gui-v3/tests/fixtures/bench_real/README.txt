A cut of a real benchmark run, made with "npm run cut:bench" for the tests of the import.
It holds the 12 conversations of main_spider_test_sys_gpt-oss-120b.json on 2 questions (c4cb8f02aac6867e, 1953d1ad363115b3). 18 model answers longer than 300 characters are shortened.
question_index is rebuilt on the cut, and of run_metadata only these keys are kept: db_name, max_steps, council_models, question_file_sha256, category_uses, recusal, oracle_knowledge.
