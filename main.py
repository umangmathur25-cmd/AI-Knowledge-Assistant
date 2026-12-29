"""AI Knowledge Assistant (core version).

Retrieves text from local documents using keyword search.
With demo-model, answers are SIMULATED. With a Gemini model,
the retrieved text is sent to the LLM (basic RAG).
"""

import csv
import json
import re
import string
from datetime import datetime
from pathlib import Path

from llm import LLMError, ask_gemini

BASE_DIR = Path(__file__).resolve().parent
KNOWLEDGE_DIR = BASE_DIR / "knowledge_base"
CONFIG_FILE = BASE_DIR / "config.json"
HISTORY_FILE = BASE_DIR / "data" / "history.json"

# Tuples: fixed options that must not change while the program runs
SUPPORTED_MODELS = ("demo-model", "gemini-3.8-flash",
                    "gemini-3.5-flash-lite")
SUPPORTED_FORMATS = (".txt", ".csv", ".pdf")

DEFAULT_CONFIG = {
    "app_name": "AI Knowledge Assistant",   # str
    "model": "demo-model",                  # str
    "temperature": 0.7,                     # float (LLM only)
    "max_tokens": 1024,                      # int
    "user_name": "Student",                 # str
    "user_id": "user_001",                  # str
    "memory_enabled": True,                 # bool: save/load history
    "cost_per_1k_tokens": 0.002,            # float, illustrative rate
    "simulate_api_failure": False,          # bool: demo error handling
}

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "be", "do", "does", "did", "i", "my",
    "me", "we", "our", "you", "your", "it", "of", "to", "in", "on", "for",
    "and", "or", "can", "could", "what", "when", "where", "which", "who",
    "how", "many", "much", "there", "get", "with", "about", "tell", "please",
    "any", "have", "has", "will", "should", "company", "policy", "from", "take", "need", "provide",
}


# ---------- Configuration ----------

def load_config(path=CONFIG_FILE):
    """Return default settings, overridden by config.json if it is valid."""
    config = DEFAULT_CONFIG.copy()
    try:
        with open(path, encoding="utf-8") as file:
            user_settings = json.load(file)
        for key, value in user_settings.items():
            if key in config and type(value) is type(config[key]):
                config[key] = value
            else:
                print(f"Warning: ignored invalid setting '{key}'.")
    except FileNotFoundError:
        pass  # config.json is optional
    except (json.JSONDecodeError, UnicodeDecodeError, AttributeError, OSError):
        print("Warning: config.json is unreadable. Using default settings.")

    if config["model"] not in SUPPORTED_MODELS:
        print("Warning: unsupported model. Using demo-model.")
        config["model"] = "demo-model"
    return config


def display_config(config):
    print("\n--- Active configuration ---")
    for key, value in config.items():
        print(f"{key:22}: {value}")


# ---------- Document management ----------

def read_document(path):
    """Return the text of a TXT, CSV or PDF file."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported file format: {suffix or 'none'}")
    if suffix == ".txt":
        return path.read_text(encoding="utf-8")
    if suffix == ".csv":
        with open(path, newline="", encoding="utf-8") as file:
            return "\n".join(" | ".join(row) for row in csv.reader(file))
    try:
        from pypdf import PdfReader  # optional dependency
    except ImportError:
        raise ValueError("Install pypdf to read PDF files") from None
    return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)


def load_documents(folder=KNOWLEDGE_DIR):
    """Read every supported file into a {filename: text} dictionary."""
    documents = {}
    try:
        paths = sorted(folder.iterdir())
    except FileNotFoundError:
        print(f"Error: folder '{folder.name}' was not found.")
        return documents

    for path in paths:
        if not path.is_file():
            continue
        try:
            documents[path.name] = read_document(path)
        except Exception as error:  # one bad file must not stop the program
            print(f"Skipped {path.name}: {error}")
    return documents


# ---------- Query processing ----------

def clean_prompt(prompt):
    """Trim the ends and collapse repeated whitespace."""
    return " ".join(prompt.split())


def normalize_question(question):
    """Lower-case and remove punctuation, for duplicate detection."""
    table = str.maketrans("", "", string.punctuation)
    return clean_prompt(question.lower().translate(table))


def extract_keywords(text):
    """Return the set of meaningful words, with simple plural removal."""
    keywords = set()
    for word in re.findall(r"[a-z0-9]+", text.lower().replace("wi-fi", "wifi")):
        if word in STOP_WORDS:
            continue
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        keywords.add(word)
    return keywords


def detect_intent(question):
    """Classify a request as history, summary, search or unknown."""
    words = set(normalize_question(question).split())
    if "history" in words:
        return "history"
    elif words & {"summarize", "summarise", "summary"}:
        return "summary"
    elif extract_keywords(question):
        return "search"
    else:
        return "unknown"


def search_documents(question, documents, limit=3):
    """Return the best matching lines as a list of dictionaries."""
    keywords = extract_keywords(question)
    if not keywords:
        return []

    matches = []
    for source, text in documents.items():
        heading = ""
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            if re.match(r"\d+\.\s", line):  # section heading
                heading = line
                continue
            line_hits = keywords & extract_keywords(line)
            all_hits = line_hits | (keywords & extract_keywords(heading))
            # More than half of the keywords must match
            if line_hits and len(all_hits) * 2 > len(keywords):
                matches.append({
                    "source": source,
                    "section": heading,
                    "excerpt": line.lstrip("- "),
                    "score": len(all_hits) * 10 + len(line_hits),
                })
    matches.sort(key=lambda match: match["score"], reverse=True)
    return matches[:limit]


def retrieve_chunks(question, documents, limit=6):
    """For the LLM: return whole sections that share any keyword."""
    keywords = extract_keywords(question)
    chunks = []
    for source, text in documents.items():
        name_hits = keywords & extract_keywords(source.replace("_", " "))
        # Split before each numbered heading
        for chunk in re.split(r"\n(?=\d+\.\s)", text):
            score = len(keywords & extract_keywords(chunk)) + len(name_hits)
            if score:
                chunks.append({"source": source, "text": chunk.strip(),
                               "score": score})
    chunks.sort(key=lambda chunk: chunk["score"], reverse=True)
    return chunks[:limit]


# ---------- Responses ----------

def calculate_token_usage(question, answer, rate_per_1k):
    """Estimate tokens (about 1.3 per word) and cost."""
    words = len(question.split()) + len(answer.split())
    tokens = round(words * 1.3)
    return {"tokens": tokens, "cost": tokens / 1000 * rate_per_1k}


def build_request(question, config):
    return {
        "user_id": config["user_id"],
        "model": config["model"],
        "question": question,
        "temperature": config["temperature"],
        "max_tokens": config["max_tokens"],
    }


def generate_response(request, documents, config):
    """Answer from retrieved text, using the LLM if one is selected."""
    if config["simulate_api_failure"]:
        raise TimeoutError("Simulated API timeout")

    not_found = {"status": "not_found",
                 "answer": "The documents do not contain enough information.",
                 "source": "none", "excerpts": []}

    if request["model"] != "demo-model":
        chunks = retrieve_chunks(request["question"], documents)
        if not chunks:
            return not_found
        context = "\n\n".join(
            f"[{c['source']}]\n{c['text']}" for c in chunks)
        prompt = ("Answer using only the context below. If it does not "
                  "contain the answer, say you do not have enough "
                  f"information.\n\nContext:\n{context}\n\n"
                  f"Question: {request['question']}")
        text, tokens = ask_gemini(prompt, request["model"],
                                  request["temperature"],
                                  request["max_tokens"])
        return {"status": "success", "answer": text,
                "source": ", ".join(sorted({c["source"] for c in chunks})),
                "excerpts": [], "tokens_used": tokens}

    matches = search_documents(request["question"], documents)
    if not matches:
        return not_found

    best = matches[0]
    # Rough word limit based on max_tokens
    words = best["excerpt"].split()[:int(request["max_tokens"] / 1.3)]
    return {
        "status": "success",
        "answer": "[SIMULATED] " + " ".join(words),
        "source": best["source"],
        "excerpts": matches,
    }


def find_document(request_text, documents):
    """Match words such as 'hr' or 'project' to a filename."""
    wanted = extract_keywords(request_text) - {
        "summarize", "summarise", "summary", "document", "file", "give",
        "guideline", "txt", "csv", "pdf"}
    for name in documents:
        if wanted & extract_keywords(name.replace("_", " ")):
            return name
    return None


def summarize_document(name, documents):
    """Simulated summary: word count plus the first point of each section."""
    if name not in documents:
        return {"status": "error", "source": "none",
                "answer": "That document does not exist."}

    lines = [line.strip() for line in documents[name].splitlines()
             if line.strip()]
    points = []
    for index, line in enumerate(lines[:-1]):
        if re.match(r"\d+\.\s", line):
            points.append(f"{line}: {lines[index + 1].lstrip('- ')}")
    if not points:  # CSV or unstructured text
        points = lines[:5]

    word_count = len(documents[name].split())
    answer = (f"[SIMULATED SUMMARY] {name} ({word_count} words)\n"
              + "\n".join(points))
    return {"status": "success", "answer": answer, "source": name}


def show_response(response):
    """Check the status before displaying the answer."""
    if response["status"] == "success":
        print(f"\n{response['answer']}")
        print(f"Source: {response['source']}")
        others = response.get("excerpts", [])[1:]
        if others:
            print("Other matching excerpts:")
            for match in others:
                print(f"  - ({match['source']}) {match['excerpt']}")
    else:
        print(f"\n{response['status'].upper()}: {response['answer']}")


# ---------- History ----------

def load_history(path=HISTORY_FILE):
    """Load saved history, backing up the file if it is damaged."""
    try:
        with open(path, encoding="utf-8") as file:
            history = json.load(file)
        required = {"type", "question", "answer", "source", "tokens_used"}
        if not isinstance(history, list) or not all(
                isinstance(item, dict) and required <= item.keys()
                for item in history):
            raise ValueError("unexpected structure")
        return history
    except FileNotFoundError:
        return []
    except (ValueError, OSError):  # includes JSONDecodeError
        print("Warning: saved history is invalid. Starting a new one.")
        try:
            path.replace(path.with_suffix(".bak"))
        except OSError:
            print("Warning: could not back up the old history file.")
        return []


def save_conversation(history, path=HISTORY_FILE):
    try:
        path.parent.mkdir(exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            json.dump(history, file, indent=2)
    except OSError:
        print("Warning: conversation could not be saved.")


def record_interaction(history, kind, question, response, config):
    usage = calculate_token_usage(
        question, response["answer"], config["cost_per_1k_tokens"])
    label = "Estimated"
    if response.get("tokens_used"):  # actual count from the API
        label = "Actual"
        usage["tokens"] = response["tokens_used"]
        usage["cost"] = usage["tokens"] / 1000 * config["cost_per_1k_tokens"]
    history.append({
        "time": datetime.now().isoformat(timespec="seconds"),
        "type": kind,
        "question": question,
        "status": response["status"],
        "answer": response["answer"],
        "source": response["source"],
        "tokens_used": usage["tokens"],
        "estimated_cost": round(usage["cost"], 6),
    })
    if config["memory_enabled"]:
        save_conversation(history)
    print(f"{label} tokens: {usage['tokens']} "
          f"(illustrative cost ${usage['cost']:.6f}, not a bill)")


def display_chat_history(history):
    if not history:
        print("\nNo conversation yet.")
        return
    print("\n--- Conversation history ---")
    for number, item in enumerate(history, start=1):
        print(f"\n{number}. Q: {item['question']}")
        print(f"   A: {item['answer']}")
        print(f"   Source: {item['source']}")
    total = sum(1 for item in history if item["type"] == "question")
    print(f"\nTotal questions: {total}")


def display_unique_questions(history):
    questions = [item["question"] for item in history
                 if item["type"] == "question"]
    unique = {normalize_question(question) for question in questions}  # set
    print("\n--- Unique questions ---")
    for question in sorted(unique):
        print(f"- {question}")
    print(f"Unique: {len(unique)}")
    print(f"Duplicates: {len(questions) - len(unique)}")


# ---------- Actions and menu ----------

def handle_summary(text, documents, history, config):
    name = find_document(text, documents)
    if name is None:
        print("Document not found. Available: " + ", ".join(documents))
        return
    response = summarize_document(name, documents)
    if config["model"] != "demo-model":
        try:
            text, tokens = ask_gemini(
                "Summarize this document in 5 short bullet points:\n\n"
                + documents[name], config["model"],
                config["temperature"], config["max_tokens"])
            response = {"status": "success", "answer": text,
                        "source": name, "tokens_used": tokens}
        except LLMError as error:
            response = {"status": "error", "source": "none",
                        "answer": str(error)}
    show_response(response)
    record_interaction(history, "summary", f"Summarize {name}",
                       response, config)


def handle_question(text, documents, history, config):
    """Route a request according to its intent."""
    question = clean_prompt(text)
    if not question:
        print("Please enter a question; it cannot be blank.")
        return

    intent = detect_intent(question)
    if intent == "history":
        display_chat_history(history)
    elif intent == "summary":
        handle_summary(question, documents, history, config)
    elif intent == "search":
        normalized = normalize_question(question)
        if any(normalize_question(item["question"]) == normalized
               for item in history):
            print("Note: you have asked this question before.")
        try:
            request = build_request(question, config)
            response = generate_response(request, documents, config)
        except TimeoutError:
            response = {"status": "error", "source": "none",
                        "answer": "The service timed out. Please try again."}
        except LLMError as error:
            response = {"status": "error", "source": "none",
                        "answer": str(error)}
        show_response(response)
        record_interaction(history, "question", question, response, config)
    else:
        print("Sorry, I did not understand. Try asking about leave, "
              "working hours or deployments.")


def summary_menu(documents, history, config):
    names = list(documents)
    if not names:
        print("No documents are available.")
        return
    for number, name in enumerate(names, start=1):
        print(f"{number}. {name}")
    choice = input("Document number or name: ").strip()
    if choice.isdecimal() and 1 <= int(choice) <= len(names):
        choice = names[int(choice) - 1]
    if choice in documents:
        handle_summary(choice, documents, history, config)
    else:
        print("That document does not exist.")


def main():
    config = load_config()
    documents = load_documents()
    history = load_history() if config["memory_enabled"] else []

    print(f"\nWelcome to {config['app_name']}, {config['user_name']}!")
    if config["model"] == "demo-model":
        print("Note: answers are simulated (keyword search, no LLM).")
    else:
        print(f"Using LLM: {config['model']}")
    print(f"Loaded {len(documents)} document(s).")

    while True:
        print("\n1. Ask a question\n2. Summarize a document\n"
              "3. View conversation history\n"
              "4. View application configuration\n"
              "5. View unique questions\n6. Exit")
        try:
            choice = input("Choose 1-6: ").strip()
            if choice == "1":
                while True:  # several questions in a row
                    text = input("\nQuestion (or 'back'): ")
                    if clean_prompt(text).lower() == "back":
                        break
                    handle_question(text, documents, history, config)
            elif choice == "2":
                summary_menu(documents, history, config)
            elif choice == "3":
                display_chat_history(history)
            elif choice == "4":
                display_config(config)
            elif choice == "5":
                display_unique_questions(history)
            elif choice == "6":
                break
            else:
                print("Invalid choice. Enter a number from 1 to 6.")
        except (EOFError, KeyboardInterrupt):
            print()
            break
    print("Goodbye!")


if __name__ == "__main__":
    main()
