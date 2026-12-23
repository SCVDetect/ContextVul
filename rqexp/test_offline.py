"""Small offline regression checks. No external weights required."""

import tempfile, json, torch
from pathlib import Path
from transformers import LlamaForCausalLM, LlamaConfig, PreTrainedTokenizerFast
from tokenizers import Tokenizer, models, pre_tokenizers
from annotate import project, valid, load, store
from describe import Description
from experiment import toy, assign, scores, study, argparse
from assemble import validate

torch.set_num_threads(1)
torch.manual_seed(17)
with tempfile.TemporaryDirectory() as td:
    d = Path(td)
    code = "int f(){\nint x=1;\nreturn x;\n}"
    g = project(
        code,
        [
            s.split()
            for s in [
                "M f.c 1 f",
                "N f.c 1 4 2 other",
                "N f.c 1 5 3 return",
                "E f.c 1 4 5 REACHING_DEF",
            ]
        ],
    )
    g.update(graph=2, build=1)
    assert valid(g, code) and not valid(dict(g, edges=[]), code)
    path = d / "cache"
    store(path, "a", g)
    assert load(path, "a") == g and load(path, "b") is None
    path.write_text("{}")
    assert load(path, "a") is None
    tok = Tokenizer(
        models.WordLevel(
            {"<unk>": 0, "<eos>": 1, "return": 2, "x": 3}, unk_token="<unk>"
        )
    )
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    t = PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="<unk>", eos_token="<eos>"
    )
    t.chat_template = (
        "{% for message in messages %}{{ message['content'] }} {% endfor %}"
    )
    t.save_pretrained(d)
    m = LlamaForCausalLM(
        LlamaConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            vocab_size=4,
            eos_token_id=1,
            max_position_embeddings=512,
        )
    )
    m.save_pretrained(d)
    result = Description(str(d), "main", "cpu")(code)
    assert result["generation"] > 0
    data = []
    for i, r in enumerate(toy()):
        r.pop("ms")
        a = dict(
            r,
            code_sha256="example",
            timing_inputs=dict(build=1, graph=2, generation=3),
            graph_status="ok",
            text_status="ok",
        )
        if i % 19 == 0:
            a.update(nodes=[], edges=[], description=None, graph_status="too_few_lines")
            a["timing_inputs"]["generation"]=0
        elif i % 23 == 0:
            a.update(description=None, text_status="empty")
        data.append(validate(dict(r, code_sha256="example"), a))
    f = scores(
        assign(data, d),
        argparse.Namespace(
            device="cpu", encoder="toy", radius=2, cap=64, seed=17, epochs=1
        ),
        d,
    )
    assert (
        (f.seq > 0).all() and (f.route1 > 0).all() and (f.fusion >= f.after_local).all()
    )
    assert (f.M[~f.fusion_ok] == f.S[~f.fusion_ok]).all()
    study(f, d)
    assert (d / "decisions_0.01.csv").exists()
    print("Offline training, fallback and replay checks passed")
