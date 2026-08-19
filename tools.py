import os
import json
from datetime import datetime
from langchain_core.tools import Tool, tool
from langchain_community.tools import DuckDuckGoSearchRun, WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

# --------------------------------------------------------
# 1. File Saving Tool (Structured Text Output)
# --------------------------------------------------------
@tool
def save_to_txt(data: str, filename: str = "research_output.txt") -> str:
    """Saves research output in a clean, structured text format to a local file.
    Accepts string content or JSON formatted string.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Attempt to parse data as JSON to format it neatly if possible
    try:
        parsed_json = json.loads(data)
        if isinstance(parsed_json, dict):
            formatted_content = (
                f"Topic: {parsed_json.get('topic', 'N/A')}\n"
                f"Summary:\n{parsed_json.get('summary', 'N/A')}\n\n"
                f"Sources:\n" + "\n".join(f"- {s}" for s in parsed_json.get('sources', [])) + "\n\n"
                f"Tools Used:\n" + "\n".join(f"- {t}" for t in parsed_json.get('tools_used', []))
            )
        else:
            formatted_content = data
    except Exception:
        formatted_content = data

    entry = (
        f"==================================================\n"
        f"TIMESTAMP: {timestamp}\n"
        f"==================================================\n"
        f"{formatted_content}\n\n"
    )

    # Save to the same current directory
    file_path = os.path.join(os.getcwd(), filename)
    with open(file_path, "a", encoding="utf-8") as f:
        f.write(entry)

    return f"Structured research successfully saved to {file_path}"

# --------------------------------------------------------
# 2. Web Search Tool (DuckDuckGo)
# --------------------------------------------------------
_ddg_search = DuckDuckGoSearchRun()

search_tool = Tool(
    name="search_web",
    func=_ddg_search.run,
    description="Search the web for up-to-date information, news, current facts, and general web topics.",
)

# --------------------------------------------------------
# 3. Safe Wikipedia Lookup Tool (Prevents JSON Decode Crashes)
# --------------------------------------------------------
class SafeWikipediaAPIWrapper(WikipediaAPIWrapper):
    def run(self, query: str) -> str:
        try:
            return super().run(query)
        except Exception as e:
            return f"Wikipedia lookup failed or returned invalid data for query '{query}': {str(e)}"

_wiki_wrapper = SafeWikipediaAPIWrapper(
    top_k_results=2,
    doc_content_chars_max=1000
)

wikipedia_tool = WikipediaQueryRun(
    api_wrapper=_wiki_wrapper,
)

# --------------------------------------------------------
# 4. Custom Utility Tool (Get Current Time)
# --------------------------------------------------------
@tool
def get_current_time(query: str = "") -> str:
    """Returns the current date and time. Useful when queries require temporal context."""
    return f"Current UTC Date and Time: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}"

# --------------------------------------------------------
# 5. Exported Tools List (Required by main.py)
# --------------------------------------------------------
tools = [
    search_tool,
    wikipedia_tool,
    get_current_time,
    save_to_txt,
]