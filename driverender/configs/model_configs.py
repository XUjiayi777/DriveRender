_SHARED_DIT = {
    "patch_size": [1, 2, 2],
    "in_dim": 16,
    "freq_dim": 256,
    "text_dim": 4096,
    "out_dim": 16,
    "eps": 1e-06,
}

DIT_CONFIGS = {
    "1.3b": dict(_SHARED_DIT, dim=1536, ffn_dim=8960, num_heads=12, num_layers=30),
    "14b": dict(_SHARED_DIT, dim=5120, ffn_dim=13824, num_heads=40, num_layers=40),
}
