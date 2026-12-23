import re, hashlib

LEX = re.compile(
    r"""R"([^ ()\\\t\n]{0,16})\(.*?\)\1"|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|//[^\n]*|/\*.*?\*/""",
    re.S,
)
OPS = re.compile(
    r"\w+|>>=|<<=|->\*|\.\.\.|\+\+|--|->|::|&&|\|\||>>|<<|[+*/%&|^!<>=-]=|\S"
)


def normalize(src):
    src = src.replace("\r\n", "\n").replace("\r", "\n")
    return LEX.sub(
        lambda m: " " + "\n" * m[0].count("\n") if m[0].startswith("/") else m[0], src
    )


def fingerprint(src):
    parts = []
    pos = 0
    for m in LEX.finditer(src):
        parts.extend(OPS.findall(src[pos : m.start()]))
        if not m[0].startswith("/"):
            parts.append(m[0])
        pos = m.end()
    parts.extend(OPS.findall(src[pos:]))
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()
