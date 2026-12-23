"""Transparent first-order VRAM estimator. Weight, KV and activation precision are independent."""
import argparse, json

def estimate(params_b, weight_bytes, kv_bytes, activation_bytes, layers, kv_heads, head_dim, seq, batch=1, lora_trainable=0, hidden_size=4096):
    weights = params_b * 1e9 * weight_bytes
    kv = 2 * layers * kv_heads * head_dim * seq * batch * kv_bytes
    # Rough training activation proxy; real peak depends on attention implementation and checkpointing.
    activations = 12 * layers * seq * batch * hidden_size * activation_bytes
    workspace = 2 * 1024**3
    lora = lora_trainable * 20  # fp32 master + grads + Adam moments (approx)
    total = weights + kv + activations + workspace + lora
    return {"weights_gib": weights/2**30, "kv_gib": kv/2**30, "activation_approx_gib": activations/2**30,
            "workspace_gib": 2.0, "lora_optimizer_gib": lora/2**30, "total_gib": total/2**30,
            "precision_bytes":{"weights":weight_bytes,"kv":kv_bytes,"activations":activation_bytes}}

def main():
    p=argparse.ArgumentParser(); p.add_argument("--params-b", type=float, default=1.5)
    p.add_argument("--bytes", type=float, default=2, help="weight bytes per parameter")
    p.add_argument("--kv-bytes", type=float, default=2, help="KV cache bytes per element; independent of weight quantization")
    p.add_argument("--activation-bytes", type=float, default=2, help="activation bytes per element; independent of weight quantization")
    p.add_argument("--layers", type=int, default=28); p.add_argument("--kv-heads", type=int, default=2); p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--seq", type=int, default=512); p.add_argument("--batch", type=int, default=1); p.add_argument("--hidden-size", type=int, default=4096)
    p.add_argument("--lora-trainable", type=int, default=0); p.add_argument("--vram", type=float, default=24)
    args=p.parse_args(); result=estimate(args.params_b,args.bytes,args.kv_bytes,args.activation_bytes,args.layers,args.kv_heads,args.head_dim,args.seq,args.batch,args.lora_trainable,args.hidden_size)
    result["budget_gib"]=args.vram; result["headroom_gib"]=args.vram-result["total_gib"]
    result["note"]="教学一阶估算：4bit权重不自动意味着4bit KV/激活；激活与workspace不是实测值，以torch.cuda.max_memory_allocated校准。"
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=="__main__": main()
