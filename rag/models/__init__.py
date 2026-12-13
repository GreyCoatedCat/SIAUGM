"""Model: embedder, reranker, dan penyedia LLM."""


def build_llm(models_cfg: dict):
    """Gemini (models.llm) + penyedia cadangan berformat OpenAI (models.llm_cadangan) dalam satu rantai."""
    from .chain import LLMChain
    from .gemini import GeminiClient
    from .openai_compat import OpenAICompatClient

    llm = models_cfg.get("llm") or {}
    providers = [GeminiClient(llm)]
    if models_cfg.get("llm_cadangan"):
        providers.append(OpenAICompatClient(models_cfg["llm_cadangan"]))
    return LLMChain(providers, switch_after_s=float(llm.get("switch_after_s", 15)),
                    cooldown_s=float(llm.get("cooldown_s", 60)))
