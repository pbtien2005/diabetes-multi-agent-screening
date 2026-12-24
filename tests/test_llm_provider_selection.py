import pytest

pytest.importorskip('fastapi')
pytest.importorskip('dotenv')

from app.api import build_llm  # noqa: E402

KEYS = ('LLM_PROVIDER', 'ANTHROPIC_API_KEY', 'GEMINI_API_KEY', 'GROQ_API_KEY', 'GROQ_MODEL', 'GROQ_JSON_MODE')


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in KEYS:
        monkeypatch.delenv(key, raising=False)


def test_no_keys_means_no_llm():
    assert build_llm() is None


def test_explicit_provider_wins_over_other_keys(monkeypatch):
    monkeypatch.setenv('GEMINI_API_KEY', 'TEST_ONLY_NOT_A_REAL_KEY')
    monkeypatch.setenv('GROQ_API_KEY', 'TEST_ONLY_NOT_A_REAL_KEY')
    monkeypatch.setenv('LLM_PROVIDER', 'groq')
    monkeypatch.setenv('GROQ_MODEL', 'openai/gpt-oss-20b')
    llm = build_llm()
    assert llm.provider == 'groq' and llm.model == 'openai/gpt-oss-20b' and llm.mode == 'schema'


def test_provider_without_its_key_is_unavailable(monkeypatch):
    monkeypatch.setenv('LLM_PROVIDER', 'groq')
    monkeypatch.setenv('GEMINI_API_KEY', 'TEST_ONLY_NOT_A_REAL_KEY')
    assert build_llm() is None


def test_auto_selection_prefers_claude_then_gemini_then_groq(monkeypatch):
    monkeypatch.setenv('GROQ_API_KEY', 'TEST_ONLY_NOT_A_REAL_KEY')
    assert build_llm().provider == 'groq'
    monkeypatch.setenv('GEMINI_API_KEY', 'TEST_ONLY_NOT_A_REAL_KEY')
    assert build_llm().model.startswith('gemini')
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'TEST_ONLY_NOT_A_REAL_KEY')
    assert build_llm().provider == 'claude'


def test_provider_list_tries_groq_before_claude(monkeypatch):
    monkeypatch.setenv('GROQ_API_KEY', 'TEST_ONLY_NOT_A_REAL_KEY')
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'TEST_ONLY_NOT_A_REAL_KEY')
    monkeypatch.setenv('LLM_PROVIDER', 'groq, claude')
    assert [client.provider for client in build_llm().clients] == ['groq', 'claude']


def test_provider_list_skips_a_provider_without_a_key(monkeypatch):
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'TEST_ONLY_NOT_A_REAL_KEY')
    monkeypatch.setenv('LLM_PROVIDER', 'groq,claude')
    assert build_llm().provider == 'claude'
