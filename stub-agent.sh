#!/bin/sh
# Stub "claude" for testing the Action without tokens: fixes calc.py only if CLAUDE.md says to run the tests.
grep -q "run the tests" CLAUDE.md 2>/dev/null && sed -i.bak 's/a - b/a + b/' calc.py && rm -f calc.py.bak
echo '{"result": "done", "total_cost_usd": 0, "num_turns": 1}'
