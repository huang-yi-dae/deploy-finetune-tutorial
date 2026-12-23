"""Bake merged Qwen3 weights into a GGUF using the base GGUF's metadata/tokenizer.

Keeps 1D norms F32 and 2D weights F16 (mixing them caused ggml binary-op
assertions in Ollama 0.15.2). The base GGUF is only read.
"""
from __future__ import annotations

import argparse
import struct
import subprocess
from pathlib import Path

import numpy as np
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]
ALIGN = 32
GGML_F32 = 0
GGML_F16 = 1
T_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def require(condition, message):
    # 不用 assert：python -O（或 PYTHONOPTIMIZE=1）会把 assert 整条移除，
    # 那样 GGUF 魔数、张量数量与形状都没人校验，仍会打印成功。
    if not condition:
        raise SystemExit(f"检查失败：{message}")


def resolve_base_gguf(tag: str) -> Path:
    result = subprocess.run(
        ["ollama", "show", "--modelfile", tag],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=True,
    )
    for line in result.stdout.splitlines():
        if line.startswith("FROM "):
            path = Path(line[5:].strip().strip('"'))
            if path.is_file():
                return path
    raise SystemExit(f"cannot resolve GGUF blob from `ollama show --modelfile {tag}`")


def read_string(f) -> str:
    size = struct.unpack("<Q", f.read(8))[0]
    return f.read(size).decode("utf-8")


def skip_value(f, kind: int) -> None:
    if kind == 8:
        f.seek(struct.unpack("<Q", f.read(8))[0], 1)
    elif kind == 9:
        element = struct.unpack("<I", f.read(4))[0]
        count = struct.unpack("<Q", f.read(8))[0]
        for _ in range(count):
            skip_value(f, element)
    else:
        f.seek(T_SIZES[kind], 1)


def parse_base(path: Path):
    with path.open("rb") as f:
        require(f.read(4) == b"GGUF", f"不是 GGUF 文件：{path}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        for _ in range(n_kv):
            read_string(f)
            skip_value(f, struct.unpack("<I", f.read(4))[0])
        meta_end = f.tell()
        rows = []
        for _ in range(n_tensors):
            name = read_string(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
            typ = struct.unpack("<I", f.read(4))[0]
            off = struct.unpack("<Q", f.read(8))[0]
            rows.append((name, dims, typ, off))
    return version, n_tensors, n_kv, meta_end, rows


def hf_name(gguf_name: str) -> str:
    if gguf_name in ("token_embd.weight", "output.weight"):
        return "model.embed_tokens.weight"
    if gguf_name == "output_norm.weight":
        return "model.norm.weight"
    if not gguf_name.startswith("blk."):
        raise KeyError(gguf_name)
    layer, tail = gguf_name[len("blk."):].split(".", 1)
    mapping = {
        "attn_norm.weight": "input_layernorm.weight",
        "attn_q.weight": "self_attn.q_proj.weight",
        "attn_k.weight": "self_attn.k_proj.weight",
        "attn_v.weight": "self_attn.v_proj.weight",
        "attn_output.weight": "self_attn.o_proj.weight",
        "attn_q_norm.weight": "self_attn.q_norm.weight",
        "attn_k_norm.weight": "self_attn.k_norm.weight",
        "ffn_norm.weight": "post_attention_layernorm.weight",
        "ffn_gate.weight": "mlp.gate_proj.weight",
        "ffn_up.weight": "mlp.up_proj.weight",
        "ffn_down.weight": "mlp.down_proj.weight",
    }
    return f"model.layers.{layer}.{mapping[tail]}"


def _harden_stdio() -> None:
    """GBK 控制台下 print 含 emoji 的路径会抛 UnicodeEncodeError，这里改成替换。"""
    import sys

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(errors="replace")
            except (OSError, ValueError):
                pass


def main() -> None:
    _harden_stdio()
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-tag", default="qwen3:0.6b")
    parser.add_argument("--base-gguf", default=None)
    parser.add_argument("--merged", default=str(ROOT / "output" / "ollama_import" / "merged_chat_lora" / "model.safetensors"))
    parser.add_argument("--out", default=str(ROOT / "output" / "ollama_import" / "qwen3-chat-lora-f16.gguf"))
    args = parser.parse_args()

    base_gguf = Path(args.base_gguf) if args.base_gguf else resolve_base_gguf(args.base_tag)
    merged = Path(args.merged)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    version, n_tensors, n_kv, meta_end, rows = parse_base(base_gguf)
    require(
        version == 3 and n_kv == 28 and n_tensors == 311,
        f"基座 GGUF 结构不符：version={version} n_kv={n_kv} n_tensors={n_tensors}",
    )
    with base_gguf.open("rb") as f:
        prefix = f.read(meta_end)

    kinds = [GGML_F32 if len(dims) == 1 else GGML_F16 for _, dims, _t, _o in rows]
    offsets = []
    cursor = 0
    for (_, dims, _typ, _off), kind in zip(rows, kinds):
        cursor += (-cursor) % ALIGN
        offsets.append(cursor)
        cursor += (4 if kind == GGML_F32 else 2) * int(np.prod(dims))

    infos = bytearray()
    for (name, dims, _typ, _off), offset, kind in zip(rows, offsets, kinds):
        raw = name.encode("utf-8")
        infos += struct.pack("<Q", len(raw)) + raw
        infos += struct.pack("<I", len(dims))
        infos += struct.pack("<" + "Q" * len(dims), *dims)
        infos += struct.pack("<I", kind)
        infos += struct.pack("<Q", offset)

    expected = {"token_embd.weight", "output_norm.weight", "output.weight"} | {
        f"blk.{i}.{t}" for i in range(28) for t in (
            "attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
            "attn_output.weight", "attn_q_norm.weight", "attn_k_norm.weight",
            "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight")
    }
    require(
        {row[0] for row in rows} == expected,
        "基座 GGUF 张量清单与预期不符："
        f"缺少 {sorted(expected - {row[0] for row in rows})} 多余 {sorted({row[0] for row in rows} - expected)}",
    )

    with out_path.open("wb") as out, safe_open(str(merged), framework="pt", device="cpu") as sf:
        out.write(prefix)
        out.write(infos)
        out.write(b"\0" * ((-out.tell()) % ALIGN))
        data_start = out.tell()
        for (name, dims, _typ, _off), offset, kind in zip(rows, offsets, kinds):
            out.seek(data_start + offset)
            array = sf.get_tensor(hf_name(name)).float().numpy()
            require(
                array.shape == tuple(reversed(dims)),
                f"{name} 形状不符：safetensors={array.shape} gguf={tuple(reversed(dims))}",
            )
            out.write(array.astype(np.float32 if kind == GGML_F32 else np.float16).tobytes(order="C"))
    print(f"wrote {out_path} ({out_path.stat().st_size} bytes, {n_tensors} tensors)")


if __name__ == "__main__":
    main()
