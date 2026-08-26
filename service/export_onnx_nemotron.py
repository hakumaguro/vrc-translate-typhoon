"""Exports the Typhoon Nemotron 0.6B checkpoint (typhoon-ai/typhoon-asr-streaming-nemotron-0.6b,
converted to HF-Transformers shape per issue #21's spike) to ONNX for issue #18's
offline benchmark against the #11 corpus.

Unlike codavidgarcia/nemotron-3.5-asr-streaming-onnx's export/export_onnx.py (the
reference this is adapted from), this does NOT export true streaming/chunked
encoder graphs. It exports a single "whole utterance, one shot, non-causal"
encoder graph instead: the entire clip's mel features are fed as one giant
"first chunk" with zero left-context caches and an internally-computed
attention mask, so the encoder's local sliding-window attention (57-frame
window per NeMo's `sliding_window` config) degrades to full self-attention
across the whole utterance (no chunk boundary ever appears within a call).
This matches issue #16's benchmark methodology exactly (whole-utterance,
non-causal, one-shot per clip) at the cost of not exercising this model in
its intended streaming/cache-aware regime - a deliberate, documented
methodology choice, not an oversight (see prototype-asr-onnx/bench_nemotron.md).

Decoder and joiner graphs are single-token/single-frame RNNT steps, exported
unchanged from how the base architecture always runs them (not streaming-mode
specific).

Prerequisites (not run by this script - see CLAUDE.md's Python-tooling
convention and docs/research/nemotron-checkpoint-conversion-spike.md):

  1. Download typhoon-ai/typhoon-asr-streaming-nemotron-0.6b's .nemo file.
  2. Convert it to HF-Transformers shape with transformers' own (unmodified
     apart from one Windows utf-8 fix) convert_nemotron3_5_asr_to_hf.py
     (fetch from https://github.com/huggingface/transformers/blob/main/
     src/transformers/models/nemotron3_5_asr/convert_nemotron3_5_asr_to_hf.py -
     not vendored here, it's upstream HF/Apache-2.0 code, same as the spike):
         python convert_nemotron3_5_asr_to_hf.py --nemo_file CKPT.nemo \
             --hf_repo_id typhoon-ai/typhoon-asr-streaming-nemotron-0.6b \
             --output_dir HF_CHECKPOINT_DIR
  3. Extract the correct flat vocab straight from the .nemo (the conversion
     script's tokenizer step is broken for this checkpoint's aggregate
     tokenizer - see the spike doc):
         python nemotron_extract_vocab.py CKPT.nemo vocab_flat.txt

Then:
    python export_onnx_nemotron.py --checkpoint HF_CHECKPOINT_DIR \
        --vocab vocab_flat.txt --output-dir OUT_DIR

Needs: torch, transformers>=5.13 (nemotron3_5_asr support), onnx, onnxruntime.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

PROMPT_DICTIONARY = {"th-TH": 32, "auto": 101}  # only what this repo needs


def _rel_shift(scores: torch.Tensor) -> torch.Tensor:
    batch, heads, q_len, p_len = scores.shape
    scores = F.pad(scores, (1, 0))
    scores = scores.view(batch, heads, -1, q_len)
    return scores[:, :, 1:].view(batch, heads, q_len, p_len)


class WholeUtteranceEncoderStep(nn.Module):
    """One-shot, non-causal encoder pass over an entire utterance.

    Adapted from codavidgarcia/nemotron-3.5-asr-streaming-onnx's
    StreamingEncoderStep (export/export_onnx.py, Apache-2.0), which exports
    genuinely chunked/cache-aware steps at a fixed nominal chunk size. That
    class takes `cache_mask` as an external graph input sized to the fixed
    chunk length. This version always behaves as NeMo's "first chunk" case
    (all input caches are zero - there is never a previous chunk) and computes
    the attention validity mask *inside* the graph from the actual (dynamic)
    subsampled length, instead of requiring the caller to pre-compute a
    correctly-shaped mask tensor for an utterance-length-dependent dimension
    it can't know without re-deriving the subsampling arithmetic. This is the
    only structural change; the per-layer math (subsampling, relative-position
    attention, conformer conv module, prompt fusion) is unchanged from the
    reference.
    """

    def __init__(self, model: nn.Module, left_context: int, num_layers: int):
        super().__init__()
        enc = model.encoder
        self.subsampling = enc.subsampling
        self.encode_positions = enc.encode_positions
        self.layers = enc.layers
        self.prompt_projector = model.prompt_projector
        self.encoder_projector = model.encoder_projector
        self.input_scale = enc.input_scale
        self.num_prompts = model.config.num_prompts
        self.left_context = left_context
        self.num_layers = num_layers
        enc_cfg = model.config.encoder_config
        self.num_heads = enc_cfg.num_attention_heads
        self.head_dim = enc_cfg.hidden_size // enc_cfg.num_attention_heads
        self.conv_left_pad = enc_cfg.conv_kernel_size - 1

    @staticmethod
    def _conv2d_no_pad(module: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(
            x, module.weight, module.bias,
            stride=module.stride, padding=0, dilation=module.dilation, groups=module.groups,
        )

    def _subsampling(self, input_features: torch.Tensor, conv2d_caches: list[torch.Tensor]):
        sub = self.subsampling
        kernel, stride = sub.conv_in.kernel_size[0], sub.conv_in.stride[0]
        freq_pad = (kernel - 1, stride - 1)

        x = input_features.unsqueeze(1)
        x = F.pad(x, freq_pad)
        # always the "first chunk" case: double-pad with zeros (NeMo's init_pad).
        x = torch.cat([torch.zeros_like(conv2d_caches[0]), conv2d_caches[0], x], dim=2)
        x = sub.act_fn(self._conv2d_no_pad(sub.conv_in, x))

        for layer, cache in zip(sub.layers, conv2d_caches[1:]):
            x = F.pad(x, freq_pad)
            x = torch.cat([torch.zeros_like(cache), cache, x], dim=2)
            x = self._conv2d_no_pad(layer.depthwise_conv, x)
            x = self._conv2d_no_pad(layer.pointwise_conv, x)
            x = sub.act_fn(x)

        x = x.transpose(1, 2).reshape(x.shape[0], x.shape[2], -1)
        return sub.linear(x)

    def _attention(self, attn, hidden, pos_embed, k_cache, v_cache, cache_mask):
        batch, q_len, _ = hidden.shape
        shape = (batch, q_len, self.num_heads, self.head_dim)
        q = attn.q_proj(hidden).view(shape).transpose(1, 2)
        k = attn.k_proj(hidden).view(shape).transpose(1, 2)
        v = attn.v_proj(hidden).view(shape).transpose(1, 2)

        k_all = torch.cat([k_cache, k], dim=2)
        v_all = torch.cat([v_cache, v], dim=2)
        total_kv = k_all.shape[2]

        q_u = q + attn.bias_u.view(1, self.num_heads, 1, self.head_dim)
        q_v = q + attn.bias_v.view(1, self.num_heads, 1, self.head_dim)

        rel_k = attn.relative_k_proj(pos_embed).view(batch, -1, self.num_heads, self.head_dim)
        matrix_bd = q_v @ rel_k.permute(0, 2, 3, 1)
        matrix_bd = _rel_shift(matrix_bd)[..., :total_kv] * attn.scaling

        weights = (q_u @ k_all.transpose(2, 3)) * attn.scaling + matrix_bd
        weights = weights + cache_mask
        weights = F.softmax(weights, dim=-1, dtype=torch.float32).to(q.dtype)

        out = (weights @ v_all).transpose(1, 2).reshape(batch, q_len, -1)
        return attn.o_proj(out)

    def forward(self, input_features: torch.Tensor, prompt_ids: torch.Tensor, *caches: torch.Tensor):
        n = self.num_layers
        conv2d_caches = list(caches[0:3])
        k_caches = list(caches[3:3 + n])
        v_caches = list(caches[3 + n:3 + 2 * n])
        conv1d_caches = list(caches[3 + 2 * n:3 + 3 * n])

        hidden = self._subsampling(input_features, conv2d_caches)
        hidden = hidden * self.input_scale

        q_len = hidden.shape[1]
        total_kv = self.left_context + q_len
        pos_embed = self.encode_positions(hidden, cached_frames=self.left_context)
        cache_mask = torch.cat(
            [torch.full((1, 1, 1, self.left_context), -1e9, dtype=hidden.dtype),
             torch.zeros(1, 1, 1, q_len, dtype=hidden.dtype)],
            dim=-1,
        )
        assert cache_mask.shape[-1] == total_kv

        for i, layer in enumerate(self.layers):
            hidden = hidden + 0.5 * layer.feed_forward1(layer.norm_feed_forward1(hidden))
            attn_out = self._attention(
                layer.self_attn, layer.norm_self_att(hidden), pos_embed,
                k_caches[i], v_caches[i], cache_mask,
            )
            hidden = hidden + attn_out

            conv = layer.conv
            h = conv.pointwise_conv1(layer.norm_conv(hidden).transpose(1, 2))
            h = F.glu(h, dim=1)
            h = torch.cat([conv1d_caches[i], h], dim=-1)
            h = F.conv1d(
                h, conv.depthwise_conv.weight, conv.depthwise_conv.bias,
                stride=1, padding=0, dilation=1, groups=conv.depthwise_conv.groups,
            )
            h = conv.norm(h.transpose(1, 2)).transpose(1, 2)
            h = conv.activation(h)
            h = conv.pointwise_conv2(h)
            hidden = hidden + h.transpose(1, 2)

            hidden = hidden + 0.5 * layer.feed_forward2(layer.norm_feed_forward2(hidden))
            hidden = layer.norm_out(hidden)

        one_hot = F.one_hot(prompt_ids, num_classes=self.num_prompts).to(hidden.dtype)
        one_hot = one_hot[:, None, :].expand(-1, hidden.shape[1], -1)
        fused = self.prompt_projector(torch.cat([hidden, one_hot], dim=-1))
        enc_out = self.encoder_projector(fused)
        return enc_out


class DecoderStep(nn.Module):
    def __init__(self, decoder: nn.Module):
        super().__init__()
        self.embedding = decoder.embedding
        self.lstm = decoder.lstm
        self.decoder_projector = decoder.decoder_projector

    def forward(self, token: torch.Tensor, h: torch.Tensor, c: torch.Tensor):
        emb = self.embedding(token)
        out, (h_new, c_new) = self.lstm(emb, (h, c))
        dec_out = self.decoder_projector(out[:, -1])
        return dec_out, h_new, c_new


class JoinerStep(nn.Module):
    def __init__(self, joint: nn.Module):
        super().__init__()
        self.activation = joint.activation
        self.head = joint.head

    def forward(self, enc_frame: torch.Tensor, dec_out: torch.Tensor):
        return self.head(self.activation(enc_frame + dec_out))


def _cache_shapes(model, left_context: int) -> dict:
    enc_cfg = model.config.encoder_config
    n_mels = enc_cfg.num_mel_bins
    ch = enc_cfg.subsampling_conv_channels
    kernel, stride = enc_cfg.subsampling_conv_kernel_size, enc_cfg.subsampling_conv_stride
    freq_pad = (kernel - 1) + (stride - 1)

    shapes: dict[str, tuple] = {}
    freq = n_mels
    freq_in = freq + freq_pad
    shapes["conv2d_cache_0"] = (1, 1, kernel - stride, freq_in)
    freq = (freq_in - kernel) // stride + 1
    freq_in = freq + freq_pad
    shapes["conv2d_cache_1"] = (1, ch, kernel - stride, freq_in)
    freq = (freq_in - kernel) // stride + 1
    freq_in = freq + freq_pad
    shapes["conv2d_cache_2"] = (1, ch, kernel - stride, freq_in)

    heads = enc_cfg.num_attention_heads
    head_dim = enc_cfg.hidden_size // heads
    for i in range(enc_cfg.num_hidden_layers):
        shapes[f"k_cache_{i}"] = (1, heads, left_context, head_dim)
    for i in range(enc_cfg.num_hidden_layers):
        shapes[f"v_cache_{i}"] = (1, heads, left_context, head_dim)
    for i in range(enc_cfg.num_hidden_layers):
        shapes[f"conv1d_cache_{i}"] = (1, enc_cfg.hidden_size, enc_cfg.conv_kernel_size - 1)
    return shapes


def export_encoder(model, out_dir: Path, opset: int):
    enc_cfg = model.config.encoder_config
    left_context = enc_cfg.sliding_window - 1
    n_layers = enc_cfg.num_hidden_layers
    n_mels = enc_cfg.num_mel_bins

    wrapper = WholeUtteranceEncoderStep(model, left_context, n_layers).eval()

    cache_shapes = _cache_shapes(model, left_context)
    cache_names = ["conv2d_cache_0", "conv2d_cache_1", "conv2d_cache_2"]
    cache_names += [f"k_cache_{i}" for i in range(n_layers)]
    cache_names += [f"v_cache_{i}" for i in range(n_layers)]
    cache_names += [f"conv1d_cache_{i}" for i in range(n_layers)]
    caches = [torch.zeros(*cache_shapes[name]) for name in cache_names]

    # Representative example (~2s clip) for tracing; dynamic_axes lets any
    # utterance length run at inference time.
    example_mel_frames = 200
    input_features = torch.randn(1, example_mel_frames, n_mels)
    prompt_ids = torch.tensor([32], dtype=torch.long)  # th-TH

    input_names = ["input_features", "prompt_ids"] + cache_names
    out_path = out_dir / "encoder_whole_utterance.onnx"
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (input_features, prompt_ids, *caches),
            str(out_path),
            input_names=input_names,
            output_names=["encoder_out"],
            dynamic_axes={
                "input_features": {1: "mel_frames"},
                "encoder_out": {1: "enc_frames"},
            },
            opset_version=opset,
            dynamo=False,
            do_constant_folding=True,
        )
    print(f"[encoder] wrote {out_path}")
    return out_path, wrapper, cache_shapes, cache_names


def export_decoder(model, out_dir: Path, opset: int):
    cfg = model.config
    wrapper = DecoderStep(model.decoder).eval()
    token = torch.full((1, 1), cfg.blank_token_id, dtype=torch.long)
    h = torch.zeros(cfg.num_decoder_layers, 1, cfg.decoder_hidden_size)
    c = torch.zeros_like(h)
    out_path = out_dir / "decoder.onnx"
    with torch.no_grad():
        torch.onnx.export(
            wrapper, (token, h, c), str(out_path),
            input_names=["token", "h_in", "c_in"],
            output_names=["decoder_out", "h_out", "c_out"],
            opset_version=opset, dynamo=False, do_constant_folding=True,
        )
    print(f"[decoder] wrote {out_path}")


def export_joiner(model, out_dir: Path, opset: int):
    cfg = model.config
    wrapper = JoinerStep(model.joint).eval()
    enc_frame = torch.randn(1, cfg.decoder_hidden_size)
    dec_out = torch.randn(1, cfg.decoder_hidden_size)
    out_path = out_dir / "joiner.onnx"
    with torch.no_grad():
        torch.onnx.export(
            wrapper, (enc_frame, dec_out), str(out_path),
            input_names=["encoder_frame", "decoder_out"],
            output_names=["logits"],
            opset_version=opset, dynamo=False, do_constant_folding=True,
        )
    print(f"[joiner] wrote {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, type=Path, help="HF-converted checkpoint dir")
    ap.add_argument("--vocab", required=True, type=Path, help="flat vocab file from nemotron_extract_vocab.py")
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--validate", action="store_true", help="onnx.checker + ORT-vs-PyTorch smoke compare")
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoModelForRNNT

    model = AutoModelForRNNT.from_pretrained(str(args.checkpoint), dtype=torch.float32)
    model.eval()

    enc_path, enc_wrapper, cache_shapes, cache_names = export_encoder(model, args.output_dir, args.opset)
    export_decoder(model, args.output_dir, args.opset)
    export_joiner(model, args.output_dir, args.opset)

    cfg = model.config
    enc_cfg = cfg.encoder_config
    meta = {
        "base_checkpoint": "typhoon-ai/typhoon-asr-streaming-nemotron-0.6b",
        "vocab_size": cfg.vocab_size,
        "blank_token_id": cfg.blank_token_id,
        "decoder_hidden_size": cfg.decoder_hidden_size,
        "num_decoder_layers": cfg.num_decoder_layers,
        "max_symbols_per_step": cfg.max_symbols_per_step,
        "prompt_id_th_th": PROMPT_DICTIONARY["th-TH"],
        "n_mels": enc_cfg.num_mel_bins,
        "left_context": enc_cfg.sliding_window - 1,
        "num_encoder_layers": enc_cfg.num_hidden_layers,
        "cache_shapes": {k: list(v) for k, v in cache_shapes.items()},
        "cache_input_order": cache_names,
    }
    (args.output_dir / "nemotron_onnx_config.json").write_text(json.dumps(meta, indent=2))
    print(f"[meta] wrote {args.output_dir / 'nemotron_onnx_config.json'}")

    vocab_lines = args.vocab.read_text(encoding="utf-8").splitlines()
    with open(args.output_dir / "vocab.txt", "w", encoding="utf-8") as f:
        for i, piece in enumerate(vocab_lines):
            f.write(f"{i}\t{piece}\n")
    print(f"[meta] wrote {args.output_dir / 'vocab.txt'} ({len(vocab_lines)} pieces)")

    if args.validate:
        import onnx
        import onnxruntime as ort

        onnx.checker.check_model(str(enc_path))
        print("[validate] onnx.checker OK for encoder")

        example_mel_frames = 200
        n_mels = enc_cfg.num_mel_bins
        input_features = torch.randn(1, example_mel_frames, n_mels)
        prompt_ids = torch.tensor([32], dtype=torch.long)
        caches = [torch.zeros(*cache_shapes[name]) for name in cache_names]
        with torch.no_grad():
            ref = enc_wrapper(input_features, prompt_ids, *caches)
        sess = ort.InferenceSession(str(enc_path), providers=["CPUExecutionProvider"])
        feed = {"input_features": input_features.numpy(), "prompt_ids": prompt_ids.numpy()}
        for name, t in zip(cache_names, caches):
            feed[name] = t.numpy()
        out = sess.run(["encoder_out"], feed)[0]
        diff = abs(out - ref.numpy()).max()
        print(f"[validate] encoder ONNX vs PyTorch max abs diff: {diff:.3e}")

    print("Done.")


if __name__ == "__main__":
    main()
