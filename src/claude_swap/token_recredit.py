"""Re-read the transcript window once and credit it again from the log.

For a ledger whose hourly sums were folded without plain adds and updates
as account changes. Run it once with the interpreter cswap is installed
with::

    python -m claude_swap.token_recredit

It prints one JSON line of counts and exits 0 when the ledger was saved, 1
when it was left as it was. How it reads and when it refuses is in
:meth:`claude_swap.tokens.Ledger.recredit_window`.
"""

from __future__ import annotations

import json
import sys

from claude_swap import paths, tokens


def main() -> int:
    """Re-credit the transcript window and print the counts as one JSON line."""
    result = tokens.Ledger(paths.get_backup_root()).recredit_window()
    print(json.dumps(result, sort_keys=True))
    return 0 if result.get("saved") else 1


if __name__ == "__main__":
    sys.exit(main())
