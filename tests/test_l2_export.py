"""Conversion LoRA KerasHub → PEFT : la mise à jour PEFT (B·A) égale celle de Keras (A @ B, échelle 1), remise
dans la disposition transformers, pour chaque projection de Qwen3."""
import pytest

np = pytest.importorskip("numpy")
h5py = pytest.importorskip("h5py")              # dépendance optionnelle (extra « llm ») : saut propre si absente

from karolin.training.l2_export import OFFSET, lora_index, read_lora, to_peft  # noqa: E402

CFG = {"num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 3,
       "hidden_size": 8, "intermediate_size": 10}


def _keras_factors(rng, r=2):
    L, H, KV, D, hid, inter = (CFG[k] for k in ("num_hidden_layers", "num_attention_heads", "num_key_value_heads",
                                                "head_dim", "hidden_size", "intermediate_size"))
    shapes = {"q_proj": (hid, H, D), "k_proj": (hid, KV, D), "v_proj": (hid, KV, D), "o_proj": (H, D, hid),
              "up_proj": (hid, inter), "gate_proj": (hid, inter), "down_proj": (inter, hid)}
    lora, kernels = {}, {}
    for layer in range(L):
        for mod, ks in shapes.items():
            a = rng.normal(size=ks[:-1] + (r,)).astype(np.float32)
            b = rng.normal(size=(r, ks[-1])).astype(np.float32)
            lora[lora_index(layer, mod)] = (a, b)
            kernels[(layer, mod)] = np.matmul(a, b)          # mise à jour Keras, disposition KerasHub
    return lora, kernels


def _to_hf(mod, k):
    """Inverse de transpose_and_reshape de KerasHub : noyau Keras → poids transformers (sortie, entrée)."""
    if mod == "o_proj":
        return k.reshape(-1, k.shape[-1]).T
    return k.reshape(k.shape[0], -1).T


def test_peft_update_equals_keras_update(tmp_path):
    rng = np.random.default_rng(0)
    lora, kernels = _keras_factors(rng)
    path = tmp_path / "x.lora.h5"
    with h5py.File(path, "w") as f:                          # même disposition que save_lora_weights
        f.create_dataset("lora/vars/rank", data=2)
        for i, (a, b) in lora.items():
            f.create_dataset(f"lora/{i}/vars/lora_kernel_a", data=a)
            f.create_dataset(f"lora/{i}/vars/lora_kernel_b", data=b)
    read, rank = read_lora(path)
    assert rank == 2 and len(read) == 14
    tensors, ranks = to_peft(read, rank, CFG)
    assert ranks == {"q_proj": 8, "k_proj": 4, "v_proj": 4, "o_proj": 2, "up_proj": 2, "gate_proj": 2, "down_proj": 2}
    for (layer, mod), k in kernels.items():
        pre = f"base_model.model.model.layers.{layer}.{'self_attn' if mod.endswith(('q_proj', 'k_proj', 'v_proj', 'o_proj')) else 'mlp'}.{mod}"
        delta = tensors[f"{pre}.lora_B.weight"] @ tensors[f"{pre}.lora_A.weight"]
        assert np.allclose(delta, _to_hf(mod, k), atol=1e-5), (layer, mod)


def test_index_formula_and_shape_checks():
    assert lora_index(0, "q_proj") == 13 and lora_index(1, "down_proj") == 16 and len(OFFSET) == 7
    rng = np.random.default_rng(1)
    lora, _ = _keras_factors(rng)
    a, b = lora[lora_index(0, "k_proj")]
    lora[lora_index(0, "k_proj")] = (a[:, :1], b)            # forme fausse : refus
    try:
        to_peft(lora, 2, CFG)
        raise AssertionError("forme fausse acceptée")
    except ValueError:
        pass
