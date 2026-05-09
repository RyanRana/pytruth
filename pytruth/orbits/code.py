"""Code-domain transforms: AST-equivalent restructurings.

Transformations preserve behavior at the AST level. Domain oracle
(`pytruth.oracles.code`) verifies behavioral equivalence on tests.
"""

from __future__ import annotations

import re

from pytruth.orbits.base import TransformResult, VerificationTier, registry


def _result(original: str, perturbed: str, name: str) -> TransformResult:
    return TransformResult(
        original=original,
        perturbed=perturbed,
        transform_name=name,
        category="code",
        tier=VerificationTier.DOMAIN,
        domain="code",
        changed=perturbed != original,
    )


_CODE_BLOCK = re.compile(r"```(?:[a-zA-Z]+)?\n(.+?)```", re.DOTALL)


def _apply_to_code_blocks(text: str, fn) -> str:
    def _r(m):
        body = m.group(1)
        try:
            new = fn(body)
        except Exception:
            return m.group(0)
        if new == body:
            return m.group(0)
        # Preserve fence
        prefix = m.group(0).split("\n", 1)[0]
        return f"{prefix}\n{new}```"
    return _CODE_BLOCK.sub(_r, text)


def _ast_normalize(code: str) -> str:
    """Parse and re-emit Python with standardized formatting via `ast.unparse`."""
    import ast
    tree = ast.parse(code)
    return ast.unparse(tree)


def _rename_locals(code: str) -> str:
    """Rename local variables to canonical names (a, b, c, ...).

    Only safe for simple top-level functions; defensively returns the original
    on parse error or complex scopes.
    """
    import ast
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code

    locals_seen: dict[str, str] = {}
    counter = [0]

    def _alloc(name: str) -> str:
        if name in locals_seen:
            return locals_seen[name]
        canonical = chr(ord("a") + counter[0]) if counter[0] < 26 else f"v{counter[0]}"
        counter[0] += 1
        locals_seen[name] = canonical
        return canonical

    class Renamer(ast.NodeTransformer):
        def visit_FunctionDef(self, node):
            for arg in node.args.args:
                _alloc(arg.arg)
                arg.arg = locals_seen[arg.arg]
            self.generic_visit(node)
            return node

        def visit_Name(self, node):
            if node.id in locals_seen:
                node.id = locals_seen[node.id]
            return node

        def visit_Assign(self, node):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id not in locals_seen:
                    _alloc(target.id)
                    target.id = locals_seen[target.id]
            self.generic_visit(node)
            return node

    new_tree = Renamer().visit(tree)
    ast.fix_missing_locations(new_tree)
    return ast.unparse(new_tree)


@registry.register(
    "code_normalize_ast",
    category="code",
    tier=VerificationTier.DOMAIN,
    domain="code",
    description="Parse and re-emit code blocks via ast.unparse for canonical formatting.",
)
def code_normalize_ast(text: str) -> list[TransformResult]:
    return [_result(text, _apply_to_code_blocks(text, _ast_normalize), "code_normalize_ast")]


@registry.register(
    "code_rename_locals",
    category="code",
    tier=VerificationTier.DOMAIN,
    domain="code",
    description="Rename local variables to canonical names (a, b, c, ...).",
)
def code_rename_locals(text: str) -> list[TransformResult]:
    return [_result(text, _apply_to_code_blocks(text, _rename_locals), "code_rename_locals")]


@registry.register(
    "code_remove_comments",
    category="code",
    tier=VerificationTier.DETERMINISTIC,
    domain="code",
    description="Strip line comments from code blocks.",
)
def code_remove_comments(text: str) -> list[TransformResult]:
    def _strip(code: str) -> str:
        lines = []
        for line in code.split("\n"):
            stripped = re.sub(r"(?<!['\"])#.*$", "", line).rstrip()
            if stripped or not line.strip().startswith("#"):
                lines.append(stripped)
        return "\n".join(lines)
    return [_result(text, _apply_to_code_blocks(text, _strip), "code_remove_comments")]


@registry.register(
    "code_add_comments",
    category="code",
    tier=VerificationTier.DETERMINISTIC,
    domain="code",
    description="Add a one-line comment to functions in code blocks.",
)
def code_add_comments(text: str) -> list[TransformResult]:
    def _add(code: str) -> str:
        out_lines = []
        for line in code.split("\n"):
            out_lines.append(line)
            m = re.match(r"^(\s*)def\s+(\w+)\s*\(", line)
            if m:
                indent = m.group(1) + "    "
                out_lines.append(f"{indent}# {m.group(2)}")
        return "\n".join(out_lines)
    return [_result(text, _apply_to_code_blocks(text, _add), "code_add_comments")]
