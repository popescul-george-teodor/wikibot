import os

import pytest

from wikibot.config import load_settings
from wikibot.providers import create_provider


def _profile(prefix: str, provider_type: str) -> dict[str, str]:
    fields = {
        "API_BASE_URL": f"{prefix}_API_BASE_URL",
        "API_KEY": f"{prefix}_API_KEY",
        "CHAT_MODEL": f"{prefix}_CHAT_MODEL",
        "EMBEDDING_MODEL": f"{prefix}_EMBEDDING_MODEL",
    }
    result = {"PROVIDER_TYPE": provider_type}
    result.update({target: os.environ[source] for target, source in fields.items() if source in os.environ})
    return result


@pytest.mark.asyncio
async def test_live_external_and_local_chat_and_embeddings() -> None:
    if os.getenv("WIKIBOT_LIVE_TESTS") != "1":
        pytest.skip("Set WIKIBOT_LIVE_TESTS=1 to enable live provider checks")

    profiles = [
        ("WIKIBOT_EXTERNAL", "external"),
        ("WIKIBOT_LOCAL", "local"),
    ]
    configured_profiles: list[tuple[str, dict[str, str]]] = []
    for prefix, provider_type in profiles:
        environment = _profile(prefix, provider_type)
        required = {"API_BASE_URL", "CHAT_MODEL", "EMBEDDING_MODEL"}
        if provider_type == "external":
            required.add("API_KEY")
        if not required.issubset(environment):
            pytest.skip("Configure both external and local endpoint profiles before running live checks")
        configured_profiles.append((provider_type, environment))

    for provider_type, environment in configured_profiles:
        provider = create_provider(load_settings(env_file=None, environ=environment))
        try:
            response = await provider.chat([{"role": "user", "content": "Reply with the word ready."}], max_tokens=8)
            vectors = await provider.embed("Wikibot provider smoke test")
            assert response.choices[0].message.content
            assert vectors and vectors[0]
        finally:
            await provider.aclose()