"""snap-judge: a Hermes model-provider plugin that answers smart approvals with a decisions API.

Point the approval task at it (``auxiliary.approval.provider: snap-judge``) and set
``approvals.mode: smart``. It serves no other task: any prompt that is not Hermes's
smart-approval request gets ESCALATE. ``SUBQ_API_KEY`` authenticates; set
``SNAP_JUDGE_BASE_URL`` to ``https://api.typesafe.ai`` and the model to ``jev-latest`` to use
TypeSafe Jev instead of SubQ Snap.
"""

from typing import Any

from providers import register_provider
from providers.base import ProviderProfile

from .judge import DEFAULT_BASE_URL, DEFAULT_MODEL


class SnapJudgeProfile(ProviderProfile):
    def create_client(self, **client_kwargs: Any) -> Any:
        """Return the decisions-API client in place of an OpenAI one.

        This never raises. Hermes would replace a failed build with its standard client, aimed at
        the configured base URL with the same key, so a bad configuration gets a client that
        escalates every request instead. ``strict_client`` would also stop that fallback, but it
        puts the profile in the auxiliary auto-discovery chain, and this client answers only
        smart-approval prompts.
        """
        from .judge import build_client

        return build_client(**client_kwargs)

    def fetch_models(
        self, *, api_key: str | None = None, base_url: str | None = None, timeout: float = 8.0
    ) -> list[str] | None:
        """The decisions API has no model catalog; ``fallback_models`` lists the known ones."""
        return None


register_provider(
    SnapJudgeProfile(
        name="snap-judge",
        display_name="Snap approval judge",
        description="Smart-approval verdicts from SubQ Snap or TypeSafe Jev",
        env_vars=("SUBQ_API_KEY", "SNAP_JUDGE_BASE_URL"),
        base_url=DEFAULT_BASE_URL,
        auth_type="api_key",
        default_aux_model=DEFAULT_MODEL,
        fallback_models=(DEFAULT_MODEL, "jev-latest"),
    )
)
