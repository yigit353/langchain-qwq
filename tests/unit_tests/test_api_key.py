"""A missing DashScope key must never fall back to the user's OpenAI key."""

from typing import Optional, Type, Union

import pytest
from pydantic import SecretStr

from langchain_qwq import ChatQwen, ChatQwQ


@pytest.mark.parametrize("model_class", [ChatQwen, ChatQwQ])
@pytest.mark.parametrize("api_key", [None, SecretStr("")])
def test_custom_base_url_does_not_use_openai_key(
    model_class: Type[Union[ChatQwen, ChatQwQ]],
    api_key: Optional[SecretStr],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret")
    with pytest.raises(ValueError, match="DASHSCOPE_API_KEY"):
        model_class(api_key=api_key, base_url="http://localhost:8000/v1")
