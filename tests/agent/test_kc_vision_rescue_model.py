"""KC: when the configured vision provider cannot build a client, the auto rescue does not carry that
provider's model to another backend (a Claude main asked for gpt-6.3-astra-900k fails every image)."""

from unittest.mock import patch

import agent.auxiliary_client as aux

ASTRA = "gpt-6.3-astra-900k"
MAIN = {"provider": "claude-subscription-directsdk-experimental", "model": "claude-opus-5-5"}
CLAUDE_CLIENT = object()


def _resolve():
    return aux._resolve_call_client(
        "vision", provider=None, model=None, base_url=None, api_key=None, resolved_provider="openai-codex",
        resolved_model=ASTRA, resolved_base_url=None, resolved_api_key=None, resolved_api_mode=None,
        main_runtime=dict(MAIN), async_mode=False)


def _unavailable_codex(provider, *_a, **_kw):
    return (None, None) if str(provider) == "openai-codex" else (CLAUDE_CLIENT, "unexpected")


def _claude_main(main_provider, main_model, runtime, resolved_model, resolved_api_mode):
    return CLAUDE_CLIENT, main_model


def test_codex_outage_rescue_uses_the_main_backends_own_model():
    with patch.object(aux, "_get_cached_client", side_effect=_unavailable_codex), \
            patch.object(aux, "_vision_main_provider_client", side_effect=_claude_main):
        route = _resolve()
    assert route.client is CLAUDE_CLIENT
    assert route.final_model == "claude-opus-5-5"
    assert route.final_model != ASTRA


def test_a_working_configured_provider_keeps_its_model():
    codex_client = object()
    with patch.object(aux, "_get_cached_client", return_value=(codex_client, ASTRA)), \
            patch.object(aux, "_vision_main_provider_client", side_effect=_claude_main):
        route = _resolve()
    assert route.client is codex_client
    assert route.final_model == ASTRA
