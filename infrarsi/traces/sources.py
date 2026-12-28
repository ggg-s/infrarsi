"""Resolve engine frames and JIT symbols in a particular source snapshot."""
import ast
from collections import defaultdict
import re


def functions(tree, prefix=""):
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            yield from functions(node, prefix + node.name + ".")
        elif isinstance(node, ast.FunctionDef) and node.lineno < node.body[0].lineno:
            yield prefix + node.name, node


class Sources:
    def __init__(self, packages):
        self.packages = packages
        self.files = {}
        self.frames = {}
        self.pattern = re.compile(
            r'(?:^|[/\s"])((?:' + "|".join(map(re.escape, packages)) +
            r')/[\w./-]+\.py)(?:\(|:|", line )(\d+)\)?(?:\s*:|, in)?\s*([\w.]*)')

    def index(self, rel):
        if rel not in self.files:
            pkg, file = rel.split("/", 1)
            base = self.packages[pkg]
            path = (base / file).resolve()
            self.files[rel] = []
            if path.is_relative_to(base.resolve()) and path.is_file():
                try:
                    tree = ast.parse(path.read_text())
                except (SyntaxError, UnicodeError):
                    return []
                for symbol, node in functions(tree):
                    start = min(d.lineno for d in [node, *node.decorator_list])
                    jit = any(re.search(r"\b(?:triton\.)?jit\b", ast.unparse(d))
                              for d in node.decorator_list)
                    self.files[rel].append((rel + ":" + symbol, node.name, start,
                                            node.end_lineno, jit))
        return self.files[rel]

    def resolve(self, frame):
        if frame in self.frames:
            return self.frames[frame]
        answer = None
        for match in self.pattern.finditer(frame):
            rel, line, name = match.groups()
            matches = [(site, int(line)) for site, func, start, end, _ in self.index(rel)
                       if start <= int(line) <= end and (not name or func == name.split(".")[-1])]
            if len(matches) == 1:
                answer = matches[0]
                break
        self.frames[frame] = answer
        return answer

    def triton(self, names):
        # Match unique exported symbols only. Never guess from similar kernel names.
        names = {name for name in names if name.isidentifier()}
        hits = defaultdict(set)
        if names:
            for pkg, base in self.packages.items():
                for path in base.rglob("*.py"):
                    if not path.resolve().is_relative_to(base.resolve()):
                        continue
                    text = path.read_text(errors="ignore")
                    if "jit" not in text or not any("def " + n + "(" in text for n in names):
                        continue
                    for site, name, _, _, jit in self.index(pkg + "/" + path.relative_to(base).as_posix()):
                        if jit and name in names:
                            hits[name].add(site)
        return {name: next(iter(sites)) for name, sites in hits.items() if len(sites) == 1}
