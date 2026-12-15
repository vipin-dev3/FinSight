"""Live smoke test: python scripts/smoke_llm.py"""

from finsight.llm import get_llm_client
from finsight.schemas import ChatMessage

result = get_llm_client().complete(
    [ChatMessage(role="user", content="Reply with the single word: pong")]
)
print(result)
