
import re
import requests
from enum import Enum

API_URL = "https://agents-course-unit4-scoring.hf.space"


def fetch_questions():
    response = requests.get(
        f"{API_URL}/questions",
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


class TaskType(str, Enum):
    WIKIPEDIA_TABLE = "wikipedia_table"
    WEB_RESEARCH = "web_research"
    LOCAL_REASONING = "local_reasoning"
    VIDEO = "video"
    ATTACHMENT = "attachment"


def looks_reversed(text):
    common_words = {
        "the", "this", "that", "you", "if",
        "what", "write", "answer", "word",
        "opposite", "sentence", "of", "as",
        "in", "is", "and", "to",
    }

    words = re.findall(r"[a-z]+", text.lower())

    normal = sum(w in common_words for w in words)
    reversed_count = sum(
        w[::-1] in common_words for w in words
    )

    # We need enogh evidence that the words was reversed. 
    # At least 3 words must become common english words when reversed 
    # AND Reversing the words must produce atleast 3 more common english words than the original text
    return (
        reversed_count >= 3
        and reversed_count > normal + 2
    )


def classify_task(task):
    question = task["question"].lower()

    if task.get("file_name"):
        return TaskType.ATTACHMENT

    if re.search(r"youtube\.com|youtu\.be", question):
        return TaskType.VIDEO

    if looks_reversed(question):
        return TaskType.LOCAL_REASONING

    if (
        "wikipedia" in question
        and any(
            term in question
            for term in [
                "albums",
                "discography",
                "table",
                "list of",
                "how many",
            ]
        )
    ):
        return TaskType.WIKIPEDIA_TABLE

    # Detects markdown table inside the question and classifies it as logical reasoning. The regex detects the separator row |-----|-----|-----|
    # Restored from the documented routing behavior; keep Wikipedia first.
    if re.search(r"(?m)^\s*\|(?:\s*:?-{3,}:?\s*\|){2,}\s*$", question):
        return TaskType.LOCAL_REASONING

    return TaskType.WEB_RESEARCH
