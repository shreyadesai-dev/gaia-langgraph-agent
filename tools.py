
import re
import html
import requests

from bs4 import BeautifulSoup
from ddgs import DDGS
from smolagents import tool
from urllib.parse import urlparse

from tavily import TavilyClient
from google.colab import userdata

from urllib.parse import urljoin

tavily_client = TavilyClient(
    api_key=userdata.get("TAVILY_KEY")
)


WIKI_API = "https://en.wikipedia.org/w/api.php"

WIKI_HEADERS = {
    "User-Agent": (
        "GAIALearningAgent/0.1 (educational project)"
    )
}


# --------------------------------------------
# Simple utility tool
# --------------------------------------------

@tool
def count_words(text: str) -> int:
    """
    Count words in the given text.

    Args:
        text: The text to count words in.
    """
    return len(text.split())


# --------------------------------------------
# Shared text extraction helper
# --------------------------------------------
# Extracts relevant portions of a webpage around specific keywords, instead of sending the entire webpage to Gemini.
def extract_passages(text, keywords, context=350):
    """
    Extract relevant passages around keywords,
    merging overlapping text ranges.
    """
    ranges = []

    for keyword in keywords:
        keyword = keyword.strip()

        if not keyword:
            continue

        # capture 350 characters before and after the keyword
        for match in re.finditer(
            re.escape(keyword),
            text,
            flags=re.IGNORECASE,
        ):
            ranges.append((
                max(0, match.start() - context),
                min(len(text), match.end() + context),
            ))

    if not ranges:
        return text[:3000]

    ranges.sort()
    merged = []

    # merge overlapping ranges
    for start, end in ranges:
        if merged and start <= merged[-1][1]:
            merged[-1] = (
                merged[-1][0],
                max(merged[-1][1], end),
            )
        else:
            merged.append((start, end))

    # separate passages using ---
    return "\n\n---\n\n".join(
        text[start:end]
        for start, end in merged
    )[:6000]


# --------------------------------------------
# Wikipedia search
# --------------------------------------------

@tool
def wikipedia_search(query: str) -> str:
    """
    Search Wikipedia to discover relevant article titles.

    Use this tool to FIND an article, not to read its
    full contents.

    After finding an article:
    - For tables, discographies, lists, or counts,
      use wikipedia_read_table.
    - For article details, use wikipedia_read_full
      if that tool is available.
    - Do not search repeatedly for the same article.

    Args:
        query: The search query.
    """
    response = requests.get(
        WIKI_API,
        params={
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": 3,
            "format": "json",
        },
        headers=WIKI_HEADERS,
        timeout=15,
    )
    response.raise_for_status()

    results = response.json()["query"]["search"]

    if not results:
        return "No articles found."

    output = []

    for item in results:
        snippet = re.sub(
            r"<[^>]+>", # remove html tags
            "",
            item.get("snippet", ""),
        )
        snippet = html.unescape(snippet)

        output.append(
            f"Title: {item['title']}\n"
            f"Snippet: {snippet}"
        )

    return "\n\n".join(output)


# --------------------------------------------
# Wikipedia introduction reader
# --------------------------------------------

@tool
def wikipedia_read(title: str) -> str:
    """
    Read the introductory content of a
    Wikipedia article.

    Args:
        title: Exact Wikipedia article title.
    """
    response = requests.get(
        WIKI_API,
        params={
            "action": "query",
            "prop": "extracts",
            "exintro": True,
            "explaintext": True,
            "redirects": True,
            "titles": title,
            "format": "json",
        },
        headers=WIKI_HEADERS,
        timeout=15,
    )
    response.raise_for_status()

    pages = response.json()["query"]["pages"]
    page = next(iter(pages.values()))

    if "missing" in page:
        return "Article not found."

    return page.get(
        "extract",
        "No article content available.",
    )[:6000]


# --------------------------------------------
# Full Wikipedia article reader
# --------------------------------------------

@tool
def wikipedia_read_full(
    title: str,
    keywords: str,
) -> str:
    """
    Read Wikipedia article content and return
    passages relevant to specified keywords.

    Args:
        title: Exact Wikipedia article title.
        keywords: Comma-separated terms, such as
            "discography, albums, 2009".
    """
    response = requests.get(
        WIKI_API,
        params={
            "action": "parse",
            "page": title,
            "prop": "text",
            "format": "json",
        },
        headers=WIKI_HEADERS,
        timeout=20,
    )
    response.raise_for_status()

    data = response.json()

    if "error" in data:
        return f"Wikipedia error: {data['error']}"

    # converts to tree of html elements
    soup = BeautifulSoup(
        data["parse"]["text"]["*"],
        "html.parser",
    )

    for tag in soup(["script", "style", "sup"]):
        tag.decompose()

    # Preserve table rows as readable text.
    for row in soup.select("tr"):
        cells = [
            cell.get_text(" ", strip=True)
            for cell in row.find_all(
                ["th", "td"],
                recursive=False,
            )
        ]

        # replace html rows with plain text string separated by | 
        if cells:
            row.replace_with(
                soup.new_string(
                    " | ".join(cells) + "\n"
                )
            )

    text = soup.get_text("\n", strip=True)

    terms = [
        term.strip()
        for term in keywords.split(",")
        if term.strip()
    ]

    return extract_passages(
        text,
        terms,
        context=700,
    )[:10000]


# --------------------------------------------
# Wikipedia table reader
# --------------------------------------------

@tool
def wikipedia_read_table(
    title: str,
    section: str,
) -> str:
    """
    Read tables from a specific Wikipedia
    article section.

    Args:
        title: Exact Wikipedia article title.
        section: Section heading, e.g. "Studio albums".
    """
    response = requests.get(
        WIKI_API,
        params={
            "action": "parse",
            "page": title, # Fetches only the sections, not full page
            "prop": "sections",
            "format": "json",
        },
        headers=WIKI_HEADERS,
        timeout=20,
    )
    response.raise_for_status()

    data = response.json()

    if "error" in data:
        return str(data["error"])

    sections = data["parse"]["sections"]

    # find matching section
    matching = [
        item for item in sections
        if item["line"].strip().casefold()
        == section.strip().casefold()
    ]

    if not matching:
        available = [
            item["line"] for item in sections
        ]
        return (
            f"Section not found. "
            f"Available: {available}"
        )

    section_index = matching[0]["index"]

    # get  html section content of matching section
    response = requests.get(
        WIKI_API,
        params={
            "action": "parse",
            "page": title,
            "prop": "text",
            "section": section_index,
            "format": "json",
        },
        headers=WIKI_HEADERS,
        timeout=20,
    )
    response.raise_for_status()

    data = response.json()

    if "error" in data:
        return str(data["error"])

    soup = BeautifulSoup(
        data["parse"]["text"]["*"],
        "html.parser",
    )

    tables = soup.select("table")
    output = []

    for table in tables:
        rows = []

        for tr in table.select("tr"):
            cells = [
                cell.get_text(" ", strip=True)
                for cell in tr.find_all(
                    ["th", "td"],
                    recursive=False,
                )
            ]

            if cells:
                rows.append(" | ".join(cells))

        if rows:
            output.append("\n".join(rows))

    if not output:
        return "No tables found in this section."

    return "\n\n".join(output)[:12000]


# --------------------------------------------
# General web search
# --------------------------------------------


@tool
def web_search(query: str) -> str:
    """
    Search the web for factual information.

    Use this tool to find relevant webpages, articles,
    historical records, and supporting evidence.

    Args:
        query: The search query.
    """
    try:
        response = tavily_client.search(
            query=query,
            search_depth="basic",
            max_results=5,
        )

        results = response.get("results", [])

        if not results:
            return "No search results found."

        return "\n\n".join(
            f"Title: {r.get('title', '')}\n"
            f"URL: {r.get('url', '')}\n"
            f"Content: {r.get('content', '')}"
            for r in results
        )

    except Exception as e:
        return f"Search failed: {type(e).__name__}: {e}"

        

# --------------------------------------------
# General webpage reader
# --------------------------------------------

@tool
def read_webpage(url: str, keywords: str) -> str:
    """
    Read a public webpage and find passages
    relevant to specified keywords.

    Args:
        url: Public HTTPS webpage URL to read.
        keywords: Comma-separated words, e.g.
            "horse, veterinarian, anthrax".
    """
    parsed = urlparse(url)

    if parsed.scheme != "https" or not parsed.hostname:
        return "Error: A public HTTPS URL is required."

    try:
        response = requests.get(
            url,
            headers={
                "User-Agent": "GAIALearningAgent/0.1"
            },
            timeout=15,
        )
        response.raise_for_status()

        soup = BeautifulSoup(
            response.text,
            "html.parser",
        )

        for element in soup([
            "script", "style", "nav",
            "footer", "header", "aside",
        ]):
            element.decompose()

        main = (
            soup.select_one("main")
            or soup.select_one("article")
            or soup.body
        )

        if main is None:
            return "No readable content found."

        text = main.get_text(" ", strip=True)
        text = re.sub(r"\s+", " ", text)

        terms = [
            term.strip()
            for term in keywords.split(",")
            if term.strip()
        ]

        if terms:
            content = extract_passages(text, terms)
        else:
            content = text[:6000]

        links = []

        # convert urls into absolute urls and preserve
        for anchor in main.find_all("a", href=True):
            label = anchor.get_text(" ", strip=True)
            link = urljoin(response.url, anchor["href"])

            if label and link.startswith("https://"):
                entry = f"{label}: {link}"

                if entry not in links:
                    links.append(entry)

        return (
            content
            + "\n\nReferenced links:\n"
            + "\n".join(links[-30:])
        )

    except Exception as exc:
        return (
            f"Page read failed: "
            f"{type(exc).__name__}: {exc}"
        )
        

from pathlib import Path

def read_python_source(file_path: str) -> str:
    """Read Python source code without executing it."""

    path = Path(file_path)

    if path.suffix.lower() != ".py":
        raise ValueError("Expected a Python source file")

    if not path.is_file():
        raise FileNotFoundError(file_path)

    return path.read_text(encoding="utf-8")

from decimal import Decimal
from openpyxl import load_workbook


def sum_spreadsheet_columns(
    file_path: str,
    columns: list[str],
    sheet_name: str | None = None,
) -> str:
    """Sum selected numeric columns from an Excel worksheet."""

    workbook = load_workbook(
        file_path,
        read_only=True,
        data_only=True,
    )

    try:
        sheet = (
            workbook[sheet_name]
            if sheet_name
            else workbook.worksheets[0]
        )

        rows = sheet.iter_rows(values_only=True)
        headers = next(rows)

        missing = [
            name for name in columns
            if name not in headers
        ]

        if missing:
            raise ValueError(
                f"Columns not found: {missing}"
            )

        # converts column names into their index
        indices = [
            headers.index(name)
            for name in columns
        ]

        total = Decimal("0")

        for row in rows:
            for index in indices:
                value = row[index] if index < len(row) else None

                if value is None:
                    continue

                if isinstance(value, bool) or not isinstance(
                    value, (int, float, Decimal)
                ):
                    raise ValueError(
                        f"Non-numeric value in column "
                        f"{headers[index]}: {value}"
                    )

                total += Decimal(str(value))

        return f"{total:,.2f}"

    finally:
        workbook.close()


import re


# Eg. transcript = ( "Read page 245. Solve problems 32 and 44. Read pages 132, 133 and 134. Revisit page 245." )
def extract_page_numbers(transcript: str) -> str:
    """Extract page numbers from a transcript."""

    matches = re.findall(
        r"\bpages?\s+(\d+(?:\s*,\s*\d+)*(?:\s+and\s+\d+)?)",
        transcript,
        flags=re.IGNORECASE,
    )

    pages = set()

    for match in matches:
        pages.update(
            int(number)
            for number in re.findall(r"\d+", match)
        )

    return ", ".join(
        str(page) for page in sorted(pages)
    )


def transcribe_audio(
    file_path: str,
    model,
) -> str:
    """Transcribe an audio attachment using a local Whisper model."""

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"

    result = model.transcribe(
        file_path,
        language="en",
        fp16=(device == "cuda"), # enables 16-bit floating-point precision when CUDA is available
    )

    return result["text"].strip()



import hashlib
from pathlib import Path


def transcribe_audio_cached(
    file_path: str,
    model,
    cache_dir: str = "/content/gaia_agent/transcript_cache",
) -> str:
    """Return a cached transcript or generate and save one."""

    path = Path(file_path)

    # audio file does not exists, we throw error
    if not path.is_file():
        raise FileNotFoundError(file_path)

    # Hash the audio contents so identical files share a cache entry.
    audio_hash = hashlib.sha256(path.read_bytes()).hexdigest()

    # Include the model name to avoid mixing model outputs.
    model_name = getattr(model, "name", "whisper")

    cache_key = hashlib.sha256(
        f"{audio_hash}:{model_name}:en".encode("utf-8")
    ).hexdigest()

    cache_folder = Path(cache_dir)
    cache_folder.mkdir(parents=True, exist_ok=True)

    cache_file = cache_folder / f"{cache_key}.txt"

    if cache_file.exists():
        print("Transcript cache hit:", path.name)
        return cache_file.read_text(encoding="utf-8")

    print("Transcript cache miss:", path.name)

    transcript = transcribe_audio(str(path), model)

    if not transcript.strip():
        raise ValueError("Whisper returned an empty transcript")

    cache_file.write_text(
        transcript,
        encoding="utf-8",
    )

    return transcript



def seed_transcript_cache(
    file_path: str,
    model,
    transcript: str,
    cache_dir: str = "/content/gaia_agent/transcript_cache",
):
    """Populate the cache using an existing transcription."""

    if not transcript.strip():
        raise ValueError("Cannot cache an empty transcript")

    path = Path(file_path)
    audio_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    model_name = getattr(model, "name", "whisper")

    cache_key = hashlib.sha256(
        f"{audio_hash}:{model_name}:en".encode("utf-8")
    ).hexdigest()

    folder = Path(cache_dir)
    folder.mkdir(parents=True, exist_ok=True)

    (folder / f"{cache_key}.txt").write_text(
        transcript.strip(),
        encoding="utf-8",
    )


def find_noncommutative_elements(table_text: str) -> str:
    """Find elements involved in noncommutative pairs
    in a finite operation table written in Markdown.
    """
    # split each row into cells
    rows = [
        [cell.strip() for cell in line.strip().strip("|").split("|")]
        for line in table_text.splitlines()
        if line.strip().startswith("|")
    ]

    rows = [
        row for row in rows
        if not all(set(cell) <= set("-: ") for cell in row) # removes separator rows containing only hyphens/spaces/markdown
    ]

    if not rows:
        raise ValueError("No operation table found")

    elements = rows[0][1:] # skip first header cell

    if len(rows) - 1 != len(elements):
        raise ValueError("Operation table must be square")

    operation = {}

    for row in rows[1:]:
        if len(row) != len(elements) + 1:
            raise ValueError("Invalid table row")

        left = row[0]

        # Pairs corresponding elements of 2 lists into pairs ("a", "b"), ("b", "c"), ("c", "a")
        for right, value in zip(elements, row[1:]):
            operation[(left, right)] = value

    # operation[("a", "b")] = "b"
    # operation[("b", "c")] = "a"
    # operation[("c", "b")] = "b"
    
    involved = set()

    for i, a in enumerate(elements):
        for b in elements[i + 1:]:
            if operation[(a, b)] != operation[(b, a)]:
                involved.update((a, b))

    return ", ".join(sorted(involved))

