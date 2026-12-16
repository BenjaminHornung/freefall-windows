from __future__ import annotations

import io
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from dexter_model.grounder import (
    Grounder,
    StaticDecodeSession,
    StaticHybridCache,
    decode_greedy_static,
    fast_recurrent_gated_delta_rule,
)


class MockConfig:
    num_hidden_layers = 2
    layer_types = ["linear_attention", "full_attention"]


class FakeDecodeTokenizer:
    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(str(int(i)) for i in ids)


class MockDynamicCache:
    def __init__(self) -> None:
        self.key_cache: dict[int, torch.Tensor] = {}
        self.value_cache: dict[int, torch.Tensor] = {}
        self.conv_states = [None, None]
        self.recurrent_states = [None, None]

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if layer_idx not in self.key_cache:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
            self.key_cache[layer_idx] = torch.cat(
                [self.key_cache[layer_idx], key_states], dim=2
            )
            self.value_cache[layer_idx] = torch.cat(
                [self.value_cache[layer_idx], value_states], dim=2
            )
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        key = self.key_cache.get(layer_idx)
        return int(key.shape[2]) if key is not None else 0

    @property
    def has_previous_state(self) -> bool:
        return self.conv_states[0] is not None


class MockHybridModel(nn.Module):
    """Tiny hybrid model with one recurrent layer and one KV-attention layer."""

    def __init__(self, vocab_size: int = 16, hidden: int = 4) -> None:
        super().__init__()
        torch.manual_seed(7)
        self.vocab_size = vocab_size
        self.hidden = hidden
        self.embed = nn.Embedding(vocab_size, hidden)
        self.pos_embed = nn.Embedding(8, hidden)
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.head = nn.Linear(hidden, vocab_size, bias=False)
        for param in self.parameters():
            nn.init.normal_(param, mean=0.0, std=0.4)

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values,
        cache_position: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = True,
        return_dict: bool = True,
        **kwargs,
    ):
        batch, seq_len = input_ids.shape
        pos = position_ids[0, 0, -seq_len:].long()
        hidden = self.embed(input_ids) + self.pos_embed(pos % 8).unsqueeze(0)

        # Recurrent layer (layer 0).
        if seq_len > 1:
            state = torch.zeros((batch, self.hidden), dtype=hidden.dtype)
            outputs = []
            for idx in range(seq_len):
                state = 0.75 * state + hidden[:, idx, :]
                outputs.append(state)
            linear_out = torch.stack(outputs, dim=1)
            past_key_values.conv_states[0] = torch.zeros_like(state)
            past_key_values.recurrent_states[0] = state.clone()
        else:
            previous = past_key_values.recurrent_states[0]
            if previous is None:
                previous = torch.zeros((batch, self.hidden), dtype=hidden.dtype)
            new_state = 0.75 * previous + hidden[:, 0, :]
            previous.copy_(new_state)
            past_key_values.recurrent_states[0] = previous
            linear_out = previous.unsqueeze(1)

        # Full-attention layer (layer 1).
        attn_in = hidden + linear_out
        query = self.q_proj(attn_in).view(batch, 1, seq_len, self.hidden)
        key = self.k_proj(attn_in).view(batch, 1, seq_len, self.hidden)
        value = self.v_proj(attn_in).view(batch, 1, seq_len, self.hidden)
        keys, values = past_key_values.update(
            key, value, 1, {"cache_position": cache_position}
        )
        if attention_mask is None:
            causal = torch.ones((seq_len, seq_len), dtype=torch.bool).tril()
            bias = torch.where(causal, 0.0, float("-inf")).view(1, 1, seq_len, seq_len)
        elif attention_mask.dtype == torch.bool:
            bias = torch.where(
                attention_mask, torch.tensor(0.0), torch.tensor(float("-inf"))
            )
        else:
            bias = attention_mask
        scores = torch.matmul(query, keys.transpose(-1, -2)) / (self.hidden**0.5)
        probs = torch.softmax(scores + bias, dim=-1)
        attn_out = torch.matmul(probs, values).squeeze(1)
        hidden = attn_in + attn_out
        logits = self.head(hidden)
        return SimpleNamespace(logits=logits)


def _prefill(model, cache, tokens: list[int]) -> torch.Tensor:
    input_ids = torch.tensor([tokens], dtype=torch.long)
    cache_position = torch.arange(len(tokens), dtype=torch.long)
    position_ids = (
        torch.arange(len(tokens), dtype=torch.long)
        .view(1, 1, -1)
        .expand(3, 1, -1)
        .clone()
    )
    with torch.inference_mode():
        out = model(
            input_ids=input_ids,
            past_key_values=cache,
            cache_position=cache_position,
            position_ids=position_ids,
            attention_mask=None,
            use_cache=True,
        )
    if isinstance(cache, StaticHybridCache):
        cache.seen_tokens = len(tokens)
        cache.finish_prefill()
    return out.logits[:, -1, :].reshape(-1)


def _run_eager_decode(
    model, prompt: list[int], steps: int
) -> tuple[torch.Tensor, list[int], MockDynamicCache]:
    cache = MockDynamicCache()
    first_logits = _prefill(model, cache, prompt)
    logits = first_logits
    tokens: list[int] = []
    for step in range(steps):
        next_id = int(torch.argmax(logits).item())
        if next_id == 0:
            break
        tokens.append(next_id)
        if step + 1 >= steps:
            break
        pos = len(prompt) + step
        mask = torch.ones((1, 1, 1, pos + 1), dtype=torch.bool)
        input_ids = torch.tensor([[next_id]], dtype=torch.long)
        with torch.inference_mode():
            out = model(
                input_ids=input_ids,
                past_key_values=cache,
                cache_position=torch.tensor([pos], dtype=torch.long),
                position_ids=torch.full((3, 1, 1), pos, dtype=torch.long),
                attention_mask=mask,
                use_cache=True,
            )
        logits = out.logits[:, -1, :].reshape(-1)
    return first_logits, tokens, cache


def test_static_cache_prefill_decode_shapes_and_snapshot():
    config = SimpleNamespace(text_config=MockConfig())
    cache = StaticHybridCache(config, max_len=8)
    layer_idx = 1
    keys = torch.randn(1, 1, 3, 4)
    values = torch.randn(1, 1, 3, 4)
    k_out, v_out = cache.update(
        keys, values, layer_idx, {"cache_position": torch.arange(3)}
    )
    assert k_out.shape == (1, 1, 3, 4)
    assert v_out.shape == (1, 1, 3, 4)
    assert torch.equal(k_out, keys)
    cache.seen_tokens = 3
    cache.finish_prefill()

    next_key = torch.randn(1, 1, 1, 4)
    next_value = torch.randn(1, 1, 1, 4)
    k_full, v_full = cache.update(
        next_key, next_value, layer_idx, {"cache_position": torch.tensor([3])}
    )
    assert k_full.shape == (1, 1, 8, 4)
    assert v_full.shape == (1, 1, 8, 4)
    assert torch.equal(k_full[:, :, 3:4, :], next_key)
    assert cache.get_mask_sizes(torch.tensor([3])) == (8, 0)

    snapshot = cache.snapshot_decode_states(3)
    cache.update(
        next_key + 1.0,
        next_value + 1.0,
        layer_idx,
        {"cache_position": torch.tensor([3])},
    )
    assert not torch.equal(cache.key_cache[layer_idx][:, :, 3:4, :], next_key)
    cache.restore_decode_states(snapshot)
    assert torch.equal(cache.key_cache[layer_idx][:, :, 3:4, :], next_key)
    cache.release_device_buffers()
    assert cache.key_cache[layer_idx] is None
    assert cache.decode_ready is False


def test_static_cache_decode_matches_eager_tokens_and_linear_state():
    config = SimpleNamespace(text_config=MockConfig())
    model = MockHybridModel()
    model.eval()
    prompt = [1, 2, 3]
    max_new = 6

    static_cache = StaticHybridCache(config, max_len=16)
    static_first_logits = _prefill(model, static_cache, prompt)
    tokenizer = FakeDecodeTokenizer()
    allowed_mask = torch.ones(model.vocab_size, dtype=torch.bool)
    allowed_mask[0] = False
    session = StaticDecodeSession(
        model,
        static_cache,
        tokenizer=tokenizer,
        allowed_mask=allowed_mask,
        eos_ids={0},
        stop_chars=(),
        device=torch.device("cpu"),
        dtype=torch.float32,
        use_cuda_graphs=True,
    )
    with torch.inference_mode():
        static_result = decode_greedy_static(
            session,
            static_first_logits,
            prompt_len=len(prompt),
            rope_delta=0,
            max_new_tokens=max_new,
        )
    # CPU must never attempt CUDA graph capture.
    assert session.graph is None
    assert session.graphs_active is False

    eager_first_logits, eager_tokens, eager_cache = _run_eager_decode(
        model, prompt, max_new
    )
    assert torch.allclose(static_first_logits, eager_first_logits, atol=1e-6)
    assert static_result.tokens == eager_tokens
    assert len(static_result.tokens) > 0
    assert static_result.text == "".join(str(t) for t in eager_tokens)
    assert torch.allclose(
        static_cache.recurrent_states[0], eager_cache.recurrent_states[0], atol=1e-6
    )


class _CharTokenizer:
    def __init__(self, chars: str) -> None:
        unique = list(dict.fromkeys(chars))
        self._vocab = {ch: idx for idx, ch in enumerate(unique)}
        self._reverse = {idx: ch for ch, idx in self._vocab.items()}
        self.vocab_size = len(unique)

    def __len__(self) -> int:
        return self.vocab_size

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [self._vocab[ch] for ch in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(self._reverse.get(int(i), "") for i in ids)


class _ScriptedGrounderModel(nn.Module):
    def __init__(self, tokenizer: _CharTokenizer, output: str) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.output = output
        self.preference = nn.Parameter(torch.zeros(1))
        self.model = SimpleNamespace(visual=None, rope_deltas=torch.zeros((1, 1)))
        self.prompt_len = 0

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values=None,
        cache_position: torch.Tensor | None = None,
        **kwargs,
    ):
        vocab = self.tokenizer.vocab_size
        seq_len = int(input_ids.shape[1])
        if seq_len > 1:
            self.prompt_len = seq_len
            target = self.output[0]
            logits = torch.full((1, seq_len, vocab), -20.0)
            logits[0, -1, self.tokenizer.encode(target)[0]] = 20.0
            return SimpleNamespace(logits=logits)
        pos = int(cache_position[0].item()) if cache_position is not None else self.prompt_len
        index = 1 + (pos - self.prompt_len)
        if index >= len(self.output):
            index = len(self.output) - 1
        logits = torch.full((1, 1, vocab), -20.0)
        logits[0, 0, self.tokenizer.encode(self.output[index])[0]] = 20.0
        return SimpleNamespace(logits=logits)


class _FakeProcessor:
    def __init__(self, tokenizer: _CharTokenizer) -> None:
        self.tokenizer = tokenizer
        self.chat_template = None

    def apply_chat_template(self, *args, **kwargs):
        ids = self.tokenizer.encode("xy0")
        return {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
            "mm_token_type_ids": torch.zeros((1, len(ids)), dtype=torch.long),
        }


def test_grounder_pipeline_with_fake_model_parses_and_handles_threshold():
    from PIL import Image

    tokenizer = _CharTokenizer('0123456789.-,:"{}xy[] ')
    output = '716,"y":91}'
    processor = _FakeProcessor(tokenizer)
    model = _ScriptedGrounderModel(tokenizer, output)
    config = SimpleNamespace(text_config=MockConfig())
    cache = StaticHybridCache(config, max_len=64)
    grounder = Grounder(
        model=model,
        processor=processor,
        model_alias="holo-0.8b",
        model_type="holo",
        quantize="none",
        device=torch.device("cpu"),
        cuda_graphs=True,
        cache=cache,
        allowed_mask=torch.ones(tokenizer.vocab_size, dtype=torch.bool),
        eos_ids=set(),
        prompt_kwargs={},
        model_label="holo-test",
    )
    buf = io.BytesIO()
    Image.new("RGB", (100, 50), (255, 255, 255)).save(buf, format="JPEG", quality=90)
    jpeg = buf.getvalue()

    result = grounder.ground("Click the Connect button", jpeg)
    assert result.found is True
    assert result.norm == (716, 91)
    assert result.x == round(0.716 * 100)
    assert result.y == round(0.091 * 50)
    assert result.reason is None
    assert result.tokens == len(output)
    assert result.confidence > 0.99
    assert set(result.timings) == {
        "prep_ms",
        "vision_ms",
        "prefill_ms",
        "decode_ms",
        "total_ms",
        "wake_ms",
    }
    assert all(value >= 0.0 for value in result.timings.values())
    assert grounder.graphs_active is False

    filtered = grounder.ground(
        "Click the Connect button", jpeg, min_confidence=1.01
    )
    assert filtered.found is False
    assert filtered.reason == "low_confidence"
    assert filtered.x is None and filtered.y is None and filtered.norm is None

    grounder.sleep()
    assert grounder.is_asleep is True
    awake = grounder.ground("Click the Connect button", jpeg)
    assert awake.found is True
    assert grounder.is_asleep is False


def test_static_cache_zero_initializes_unused_kv_slots():
    config = SimpleNamespace(text_config=MockConfig())
    cache = StaticHybridCache(config, max_len=8)
    keys = torch.ones(1, 1, 2, 4)
    values = torch.ones(1, 1, 2, 4)
    cache.update(keys, values, 1, {"cache_position": torch.arange(2)})
    unused_k = cache.key_cache[1][:, :, 2:, :]
    unused_v = cache.value_cache[1][:, :, 2:, :]
    assert torch.isfinite(unused_k).all()
    assert torch.isfinite(unused_v).all()
    assert torch.count_nonzero(unused_k) == 0
    assert torch.count_nonzero(unused_v) == 0


def test_fast_recurrent_gated_delta_rule_matches_upstream_and_updates_inplace():
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        torch_recurrent_gated_delta_rule,
    )

    torch.manual_seed(42)
    q = torch.randn(1, 1, 4, 8, dtype=torch.bfloat16)
    k = torch.randn(1, 1, 4, 8, dtype=torch.bfloat16)
    v = torch.randn(1, 1, 4, 8, dtype=torch.bfloat16)
    g = -torch.rand(1, 1, 4, dtype=torch.float32) * 0.5
    beta = torch.sigmoid(torch.randn(1, 1, 4, dtype=torch.bfloat16))
    init = torch.randn(1, 4, 8, 8, dtype=torch.float32)

    ref_out, ref_state = torch_recurrent_gated_delta_rule(
        q, k, v, g, beta, init.clone(), True, use_qk_l2norm_in_kernel=True
    )
    buf = init.clone()
    fast_out, fast_state = fast_recurrent_gated_delta_rule(
        q, k, v, g, beta, buf, True, use_qk_l2norm_in_kernel=True
    )
    assert fast_state is buf
    assert fast_out.dtype == q.dtype
    assert torch.allclose(fast_out.float(), ref_out.float(), atol=1e-4, rtol=1e-4)
    assert torch.allclose(fast_state, ref_state, atol=1e-5, rtol=1e-5)


@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("FREEFALL_RUN_GPU_TESTS") != "1",
    reason="GPU parity test requires FREEFALL_RUN_GPU_TESTS=1",
)
def test_gpu_cuda_graph_matches_eager_on_holo_fixtures():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    from PIL import Image, ImageDraw

    from dexter_model.grounder import Grounder

    def make_jpeg(text: str) -> bytes:
        image = Image.new("RGB", (640, 400), (240, 240, 240))
        draw = ImageDraw.Draw(image)
        draw.rectangle((240, 170, 400, 230), fill=(40, 110, 210))
        draw.text((290, 192), text, fill=(255, 255, 255))
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=92)
        return buf.getvalue()

    cases = [
        (make_jpeg("Send"), 'Click the "Send" button'),
        (make_jpeg("Close"), 'Click the "Close" button'),
        (make_jpeg("Settings"), 'Click the "Settings" button'),
    ]
    grounder = Grounder.load(
        model="holo-0.8b", device="cuda:0", quantize="int8", cuda_graphs=True
    )
    try:
        graph_results = [grounder.ground(instruction, jpeg) for jpeg, instruction in cases]
        assert grounder.graphs_active is True
        grounder.sleep()
        assert grounder.is_asleep is True
        grounder.cuda_graphs = False
        grounder.wake()
        eager_results = [grounder.ground(instruction, jpeg) for jpeg, instruction in cases]
        assert grounder.graphs_active is False
        for graph_result, eager_result in zip(
            graph_results, eager_results, strict=True
        ):
            assert graph_result.found == eager_result.found
            assert graph_result.norm == eager_result.norm
            assert graph_result.tokens == eager_result.tokens
            assert graph_result.confidence == pytest.approx(
                eager_result.confidence, abs=1e-5
            )
    finally:
        grounder.sleep()
