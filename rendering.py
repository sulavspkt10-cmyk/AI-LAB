"""Prepare model-generated math for Streamlit's Markdown renderer."""

import re


# Skip fenced code (including ~~~ fences) and inline code before matching math.
_MARKDOWN_PARTS = re.compile(
    r"^ {0,3}(?P<marker>`{3,}|~{3,})[^\n]*\n"
    r".*?(?:^ {0,3}(?P=marker)[`~]*[ \t]*$|\Z)"
    r"|(?P<ticks>`+).*?(?P=ticks)"
    r"|\\\((?P<inline>[^\n]*?)\\\)"
    r"|\\\[(?P<block>.*?)\\\]"
    r"|\$\$(?P<dollars>.*?)\$\$",
    re.MULTILINE | re.DOTALL,
)


def response_markdown(answer: str) -> str:
    """Normalize common inline and block delimiters for display only."""

    def format_match(match: re.Match) -> str:
        if match["inline"] is not None:
            return "$" + match["inline"].strip() + "$"
        for group in ("block", "dollars"):
            if match[group] is not None:
                return "\n\n$$\n" + match[group].strip() + "\n$$\n\n"
        return match[0]

    return _MARKDOWN_PARTS.sub(format_match, answer)
