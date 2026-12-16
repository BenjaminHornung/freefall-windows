"""Server-facing contract around the one-shot grounding engine."""

from __future__ import annotations

from dataclasses import dataclass

from dexter_model.grounder import Grounder, normalize_model_alias, peak_estimate_mb


@dataclass
class GroundRequest:
    instruction: str
    image_jpeg: bytes
    model: str | None = None
    min_confidence: float = 0.0


@dataclass
class GroundResult:
    found: bool
    x: int | None
    y: int | None
    norm: tuple[int, int] | None
    confidence: float
    model: str
    timings: dict[str, float]
    tokens: int = 0
    reason: str | None = None


class GroundRunner:
    def __init__(self, grounder: Grounder) -> None:
        self._grounder = grounder

    @classmethod
    def load(
        cls,
        model: str = "holo-0.8b",
        device: str = "cuda:0",
        quantize: str = "none",
        cuda_graphs: bool = True,
    ) -> "GroundRunner":
        grounder = Grounder.load(
            model=model,
            device=device,
            quantize=quantize,
            cuda_graphs=cuda_graphs,
        )
        return cls(grounder)

    def run(self, req: GroundRequest) -> GroundResult:
        if req.model is not None:
            requested = normalize_model_alias(req.model)
            if requested != self._grounder.model_alias:
                raise ValueError(
                    f"GroundRequest.model {req.model!r} does not match loaded "
                    f"model {self._grounder.model_alias!r}"
                )
        output = self._grounder.ground(
            req.instruction,
            req.image_jpeg,
            min_confidence=req.min_confidence,
        )
        return GroundResult(
            found=output.found,
            x=output.x,
            y=output.y,
            norm=output.norm,
            confidence=output.confidence,
            model=output.model,
            timings=output.timings,
            tokens=output.tokens,
            reason=output.reason,
        )

    def sleep(self) -> None:
        self._grounder.sleep()

    def wake(self) -> None:
        self._grounder.wake()

    @property
    def is_asleep(self) -> bool:
        return self._grounder.is_asleep

    @property
    def graphs_active(self) -> bool:
        return self._grounder.graphs_active

    @staticmethod
    def peak_estimate_mb(model: str, quantize: str) -> int:
        return peak_estimate_mb(model, quantize)
