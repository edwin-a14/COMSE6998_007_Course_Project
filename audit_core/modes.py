"""Build shared-interface auditors and runtime controls without benchmark dependencies."""

from audit_core.composite import AllowAllAuditor, CompositeAuditor
from audit_core.interface import Auditor
from audit_core.auditors import GENERIC_CONFIG, DomainConfig, RulesAuditor, SelectiveSemanticAuditor, SemanticAuditor
from audit_core.model import ModelBackend


MODEL_MODES = ("general-hybrid", "selective-semantic", "continuous-semantic")
CONTROL_MODES = ("shared-off", "shared-rules")
SHARED_MODES = (*CONTROL_MODES, *MODEL_MODES)


def build_shared_auditor(
    mode: str, *, model: str | None = None, backend: ModelBackend | None = None,
    rules_config: DomainConfig = GENERIC_CONFIG, max_tokens: int = 512, timeout: float = 30,
) -> Auditor:
    """Controls and model auditors for a common runtime; controls never build an LLM."""
    if mode == "shared-off":
        return AllowAllAuditor()
    if mode == "shared-rules":
        return RulesAuditor(rules_config)
    if mode not in MODEL_MODES:
        raise ValueError(f"Unknown shared auditor mode: {mode}")
    if model is None:
        raise ValueError(f"{mode} requires an audit model")
    return build_model_auditor(mode, model=model, backend=backend,
                               rules_config=rules_config, max_tokens=max_tokens, timeout=timeout)


def build_model_auditor(
    mode: str, *, model: str, backend: ModelBackend | None = None,
    rules_config: DomainConfig = GENERIC_CONFIG, max_tokens: int = 512, timeout: float = 30,
) -> Auditor:
    """Share model, prompt and selection policy across the experimental controls.

    AFTraj uses generic rules; retail callers must supply the retail config.
    Construction never calls the model. This does not install runtime hooks.
    """
    if mode not in MODEL_MODES:
        raise ValueError(f"Unknown model auditor mode: {mode}")
    semantic = SemanticAuditor(model, backend=backend, max_tokens=max_tokens, timeout=timeout)
    if mode == "continuous-semantic":
        return semantic
    selective = SelectiveSemanticAuditor(semantic)
    if mode == "selective-semantic":
        return selective
    return CompositeAuditor(RulesAuditor(rules_config), selective, name="general-hybrid")
