# The last line of every validation judge prompt. The response format comes before the
# database schema, so that all requests of a batch share it (prefix caching); this line
# repeats the required output after the request's own content.
from utils.prompt_utils import json_closing_line

# The same form as every other prompt that reasons before its JSON
JUDGE_CLOSING_LINE = json_closing_line("Response Format")
