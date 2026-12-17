import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

# Tests are hermetic whatever a developer's .env says: no embedding service, no LLM
# API keys (so nothing can call a paid API), and a database address nothing listens on.
# Environment variables take precedence over .env in pydantic-settings.
os.environ["EMBEDDING_PROVIDER"] = "none"
os.environ["OPENAI_API_KEY"] = ""
os.environ["ANTHROPIC_API_KEY"] = ""
os.environ["DATABASE_URL"] = "postgresql://test:test@127.0.0.1:1/test"
# Events logged without a session are not written to a database in tests.
os.environ["AUDIT_DB_WRITES"] = "0"
