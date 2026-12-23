import tempfile
import torch
from model import Encoder, Heads, slices
from transformers import RobertaConfig, RobertaModel, RobertaTokenizerFast
from tokenizers import ByteLevelBPETokenizer

torch.set_num_threads(1)
with tempfile.TemporaryDirectory() as d:
    tok = ByteLevelBPETokenizer()
    tok.train_from_iterator(
        ["int x;"],
        vocab_size=261,
        special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"],
    )
    tok.save_model(d)
    RobertaTokenizerFast(
        vocab_file=d + "/vocab.json", merges_file=d + "/merges.txt"
    ).save_pretrained(d)
    RobertaModel(
        RobertaConfig(
            vocab_size=261,
            hidden_size=16,
            num_attention_heads=2,
            intermediate_size=32,
            num_hidden_layers=1,
            max_position_embeddings=514,
        )
    ).save_pretrained(d)
    e = Encoder(d, "cpu")
    row = dict(
        code="x" * 1200,
        nodes=[[0, 1, "call"], [600, 601, "other"], [1199, 1200, "return"]],
        edges=[[0, 1, "control"], [1, 2, "data"]],
        description="example",
    )
    x = e.features(row, 2, 64)
    assert x["groups"] == [(0, 1, 2)] and x["topo"][1].tolist() == [False, True, False]
    assert not x["g"][1].any()
    assert slices(row["nodes"], row["edges"], 1, 2) == [(0, 1), (1, 2)]
    net = Heads(16)
    a = net(x)
    b = net(dict(x, groups=[]))
    torch.testing.assert_close(a["M"], b["M"])
    assert "L" not in b and "M" not in net(dict(x, text=None))
    sum(a.values()).backward()
    assert all(p.grad is None for p in e.net.parameters())
    print("Model checks passed")
