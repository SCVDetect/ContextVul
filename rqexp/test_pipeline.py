from prepare import *
from assemble import assemble
from tempfile import TemporaryDirectory
from corpus import *

assert normalize('a/**/b\r\n"//"') == 'a b\n"//"'
assert fingerprint("a + b") == fingerprint("a+b") != fingerprint("a++b")
assert fingerprint("x + + y") != fingerprint("x++y")
assert normalize('R"(/*a*/)"') == 'R"(/*a*/)"'
with TemporaryDirectory() as t:
    d = Path(t)
    line = "int f(){return 1;}"
    r = dict(
        id="one",
        code=line,
        code_sha256=hashlib.sha256(line.encode()).hexdigest(),
        y=0,
        split="test",
    )
    src = d / "corpus.jsonl"
    src.write_text(json.dumps(r))
    (d / "manifest.json").write_text(json.dumps(dict(corpus_sha256=digest(src))))
    ann = d / "a.jsonl"
    a = dict(
        id="one",
        code_sha256=r["code_sha256"],
        nodes=[[8, 17, "return"]],
        edges=[],
        description="Returns one.",
        ms=dict(seq=1, graph=2, local=1, build=1, fusion=1, route1=0.1, route2=0.1),
    )
    ann.write_text(json.dumps(a))
    assemble(d, ann)
    assert next(rows(d / "experiment.jsonl")) == dict(r, **a)
    for bad in [
        dict(a, code_sha256="wrong"),
        dict(a, nodes=[[1, 900, "call"]]),
        dict(a, id="other"),
    ]:
        ann.write_text(json.dumps(bad))
        try:
            assemble(d, ann)
        except ValueError:
            continue
        raise AssertionError("Bad annotation accepted")
print("Preprocessing and join checks passed")
