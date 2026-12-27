# AI Knowledge Assistant

A Python command-line assistant that accepts questions, searches a local collection of documents, shows the source of each answer and keeps a record of the conversation. The sample company, NovaTech Solutions, is fictional.

## Features
- Ask several questions in one session
- Summarize a document
- View conversation history, saved as JSON
- View the configuration
- Detect duplicate questions
- Handle blank input, invalid choices, missing files and API errors
- Two modes: simulated answers (default) or Gemini with basic retrieval (RAG)

## Project structure
```
main.py            menu, search, summaries, history
llm.py             Gemini API call and error handling
knowledge_base/    HR policy, IT FAQ and project guidelines (TXT)
```

## Requirements
Python 3. No extra packages are needed. To read PDF files, install `pypdf`.

## How to run
```
python main.py
```

## Using Gemini on Google Colab (optional)
Upload `main.py` and `llm.py`, and put the text files in a `knowledge_base` folder. Create your own API key in Google AI Studio and save it in Colab Secrets as `GEMINI_API_KEY`. Then run:

```python
import os, json
from google.colab import userdata
os.environ["GEMINI_API_KEY"] = userdata.get("GEMINI_API_KEY")

with open("config.json", "w") as f:
    json.dump({"model": "gemini-3.5-flash-lite"}, f)
```
```
!python main.py
```

The API key is never stored in the code. Token costs shown by the program use an illustrative rate and are not a bill.

## Sample questions (simulated mode)
| Question | Observed result | Source |
|---|---|---|
| How many sick leave days do I get? | 10 paid days a year | hr_policy_document.txt |
| How do I reset my password? | Use "Forgot Password" in the self-service portal | it_faq_document.txt |
| When are production releases? | Thursdays, 2:00 PM to 4:00 PM | project_guidelines_document.txt |
| What is the learning budget? | $1,000 a year | hr_policy_document.txt |
| What is the capital of France? | Not enough information | none |

## Python topic mapping
| # | Topic | Where it appears |
|---|---|---|
| 1 | Variables | `config`, `documents`, `history` in `main` |
| 2 | Data types | `DEFAULT_CONFIG` (str, int, float, bool) |
| 3 | Operators | `calculate_token_usage` |
| 4 | If-else | `detect_intent`, menu in `main` |
| 5 | Loops | menu loop in `main`, file loop in `load_documents` |
| 6 | Functions | `clean_prompt`, `search_documents`, `generate_response` |
| 7 | Strings | `clean_prompt`, `normalize_question` |
| 8 | Lists | `history`, `matches` in `search_documents` |
| 9 | Dictionaries | `build_request`, `generate_response` |
| 10 | Tuples and sets | `SUPPORTED_MODELS`, `display_unique_questions` |
| 11 | File handling | `read_document`, `save_conversation`, `load_history` |
| 12 | Exception handling | `load_config`, `load_history`, `handle_question`, `ask_gemini` |

## How it works
1. The question is cleaned and its intent is detected.
2. Keywords are matched against the documents.
3. In simulated mode, the best matching line is shown. In Gemini mode, matching sections are sent to the model as context.
4. The question, answer, source and token count are recorded.

## Limitations
- Search matches words, not meaning, so differently worded questions can be missed.
- Gemini requests can time out or reach rate limits.
