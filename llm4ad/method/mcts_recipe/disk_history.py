"""Streaming JSON output for profiler histories."""

import json
import os
import tempfile


def write_history_json(path, records, *, indent=4):
    """Write a JSON array without loading every historical record in memory."""
    directory = os.path.dirname(os.path.abspath(path))
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory,
                                     suffix=".tmp", delete=False) as handle:
        temporary = handle.name
    try:
        with open(temporary, "w", encoding="utf-8") as handle:
            handle.write("[")
            separator = "\n"
            for record in records:
                handle.write(separator)
                handle.write(json.dumps(record, ensure_ascii=False, indent=indent))
                separator = ",\n"
            handle.write("\n]\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
