"""Compile slot programs with a static check and a restricted namespace.

This is isolation, not security: Python cannot be sandboxed in-process. It
stops accidental damage (file access, imports of os/subprocess, reaching into
host internals through ``_private`` attributes). Real containment comes from
running evaluations in separate worker processes with time and memory limits
(see :mod:`advevolve.eval.pool`); run untrusted code in containers.
"""
from __future__ import annotations

import ast
import builtins
import hashlib
from typing import Callable, Dict, List

SAFE_MODULES = frozenset({"math", "random", "heapq", "itertools", "functools", "collections",
                          "bisect", "statistics", "numpy", "operator", "typing"})

_SAFE_BUILTIN_NAMES = [
    "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float", "frozenset",
    "int", "isinstance", "len", "list", "map", "max", "min", "next", "pow", "range", "reversed",
    "round", "set", "sorted", "str", "sum", "tuple", "zip", "Exception", "ValueError",
    "IndexError", "KeyError", "ZeroDivisionError", "StopIteration", "True", "False", "None",
    "hash", "iter", "slice", "type", "getattr", "hasattr",
]
FORBIDDEN_NAMES = frozenset({"eval", "exec", "compile", "open", "input", "globals", "locals", "vars",
                             "setattr", "delattr", "__import__", "breakpoint", "exit", "quit",
                             "memoryview", "object", "super", "help", "dir", "print"})
# Allowed only as getattr(obj, "literal_name"[, default]) / hasattr(obj, "literal_name").
LITERAL_ATTR_FUNCS = frozenset({"getattr", "hasattr"})
# Attribute names that reach files, the OS, global RNG state or private attributes via strings.
FORBIDDEN_ATTRS = frozenset({"load", "loads", "save", "savez", "savez_compressed", "savetxt", "loadtxt",
                             "fromfile", "tofile", "genfromtxt", "memmap", "ctypeslib", "f2py", "testing",
                             "format", "format_map", "attrgetter", "methodcaller", "seed"})


class SlotCompileError(Exception):
    pass


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0 or name.split(".")[0] not in SAFE_MODULES:
        raise ImportError(f"import of {name!r} is not allowed in slot code")
    return __import__(name, globals, locals, fromlist, level)


def _safe_builtins() -> Dict[str, object]:
    b = {n: getattr(builtins, n) for n in _SAFE_BUILTIN_NAMES if hasattr(builtins, n)}
    b["__import__"] = _safe_import
    b["__build_class__"] = builtins.__build_class__
    b["__name__"] = "slot"
    return b


def _immutable(node: ast.AST, consts: set, math_names: set) -> bool:
    """True for a module-level value that cannot be mutated: constants, tuples and frozensets of them,
    arithmetic on them, math.<name>, and names of constants defined earlier."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.Tuple):
        return all(_immutable(e, consts, math_names) for e in node.elts)
    if isinstance(node, ast.UnaryOp):
        return _immutable(node.operand, consts, math_names)
    if isinstance(node, ast.BinOp):
        return _immutable(node.left, consts, math_names) and _immutable(node.right, consts, math_names)
    if isinstance(node, ast.Name):
        return node.id in consts
    if isinstance(node, ast.Attribute):
        return isinstance(node.value, ast.Name) and node.value.id in math_names
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in ("frozenset", "tuple", "range") and not node.keywords):
        def elem_ok(a):
            if isinstance(a, (ast.List, ast.Set)):
                return all(_immutable(e, consts, math_names) for e in a.elts)
            return _immutable(a, consts, math_names)
        return all(elem_ok(a) for a in node.args)
    return False


def _stateless_problems(tree: ast.Module) -> List[str]:
    """Extra rules when slots may keep no state between calls (``memory=False``): the module level may
    hold only imports, undecorated functions with immutable defaults, and immutable constants."""
    problems = []
    consts: set = set()
    math_names = {a.asname or a.name for n in tree.body if isinstance(n, ast.Import)
                  for a in n.names if a.name == "math"}
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue        # docstring
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.decorator_list:
                problems.append(f"line {node.lineno}: no decorators on module-level functions "
                                f"(e.g. a cache keeps state between calls)")
            for d in node.args.defaults + [d for d in node.args.kw_defaults if d is not None]:
                if not _immutable(d, consts, math_names):
                    problems.append(f"line {node.lineno}: default values must be immutable (keeps no state)")
            continue
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [t for tgt in targets for t in (tgt.elts if isinstance(tgt, ast.Tuple) else [tgt])]
            if all(isinstance(t, ast.Name) for t in names) and _immutable(node.value, consts, math_names):
                consts.update(t.id for t in names)
                continue
            problems.append(f"line {node.lineno}: module-level values must be immutable constants "
                            f"(numbers, strings, tuples, frozensets): no state may be kept between calls")
            continue
        problems.append(f"line {node.lineno}: only imports, functions and constants are allowed at module "
                        f"level (no state may be kept between calls)")
    return problems


def static_check(source: str, memory: bool = True) -> List[str]:
    """Problems found by inspecting the AST (empty list = OK).

    ``memory`` (default True): slot code may keep state between calls within one planner run, e.g. in
    a module-level dict. The module is compiled afresh for every run (every task set), so such state
    never crosses task sets. With ``memory=False`` the module level may hold no mutable state.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return [f"syntax error: {e}"]
    problems = [] if memory else _stateless_problems(tree)
    literal_calls = set()
    numpy_names, random_names = {"numpy"}, {"random"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "numpy":
                    numpy_names.add(a.asname or "numpy")
                if a.name == "random":
                    random_names.add(a.asname or "random")
        elif isinstance(node, ast.ImportFrom) and node.module in ("random", "numpy.random"):
            if any(a.name != "Random" for a in node.names):
                problems.append(f"line {node.lineno}: import only Random from random (global RNG is not deterministic)")
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in LITERAL_ATTR_FUNCS):
            ok = (len(node.args) >= 2 and isinstance(node.args[1], ast.Constant)
                  and isinstance(node.args[1].value, str) and not node.args[1].value.startswith("_"))
            if ok:
                literal_calls.add(id(node.func))
            else:
                problems.append(f"line {node.lineno}: {node.func.id}() needs a literal, non-underscore attribute name")
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in LITERAL_ATTR_FUNCS and id(node) not in literal_calls:
            if not any(p.startswith(f"line {node.lineno}: {node.id}()") for p in problems):
                problems.append(f"line {node.lineno}: {node.id} may only be called directly with a literal name")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            problems.append(f"line {node.lineno}: access to private attribute {node.attr!r}")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRS:
            problems.append(f"line {node.lineno}: use of .{node.attr} is not allowed")
        elif (isinstance(node, ast.Attribute) and node.attr == "random" and isinstance(node.value, ast.Name)
              and node.value.id in numpy_names):
            problems.append(f"line {node.lineno}: numpy's global RNG is not allowed; use random.Random(seed)")
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and isinstance(node.func.value, ast.Name) and node.func.value.id in random_names
              and node.func.attr != "Random"):
            problems.append(f"line {node.lineno}: the global random module is not deterministic; "
                            f"create random.Random(seed) and use it")
        elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
            targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target]
            for t in targets:
                for sub in ast.walk(t):
                    if isinstance(sub, ast.Attribute):
                        problems.append(f"line {node.lineno}: assigning to attributes is not allowed "
                                        f"(state would leak between runs)")
                        break
        elif isinstance(node, ast.Name) and (node.id in FORBIDDEN_NAMES or node.id.startswith("__")):
            problems.append(f"line {node.lineno}: use of forbidden name {node.id!r}")
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for m in mods:
                if m.split(".")[0] not in SAFE_MODULES:
                    problems.append(f"line {node.lineno}: import of {m!r} is not allowed")
        elif isinstance(node, ast.Global):
            # `nonlocal` stays allowed: it only rebinds an enclosing function's locals (e.g. a counter in a
            # nested backtracking helper), and slot modules are compiled afresh for every planner run.
            problems.append(f"line {node.lineno}: global state is not allowed (use a nested helper with nonlocal)")
    return problems


def compile_slot(source: str, function: str, memory: bool = True) -> Callable:
    problems = static_check(source, memory)
    if problems:
        raise SlotCompileError("; ".join(problems[:5]))
    ns: Dict[str, object] = {"__builtins__": _safe_builtins()}
    try:
        exec(compile(source, "<slot>", "exec"), ns)
    except Exception as e:  # noqa: BLE001 - any failure at load time rejects the program
        raise SlotCompileError(f"error while loading: {type(e).__name__}: {e}") from None
    fn = ns.get(function)
    if not callable(fn):
        raise SlotCompileError(f"program does not define a function named {function!r}")
    return fn


def _compile_child(conn, source: str, function: str, memory: bool) -> None:
    try:
        compile_slot(source, function, memory)
        conn.send("")
    except SlotCompileError as e:
        conn.send(str(e))
    except BaseException as e:  # noqa: BLE001
        conn.send(f"error while loading: {type(e).__name__}: {e}")


def compile_check_isolated(source: str, function: str, timeout: float = 10.0, memory: bool = True) -> str:
    """Compile slot code in a short-lived child process (top-level code may loop or eat memory).

    Returns "" if the program loads, else the reason it was rejected.
    """
    problems = static_check(source, memory)
    if problems:
        return "; ".join(problems[:5])
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    parent, child = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_compile_child, args=(child, source, function, memory), daemon=True)
    proc.start()
    child.close()
    msg = "loading took longer than %gs (top-level code must be cheap)" % timeout
    if parent.poll(timeout):
        try:
            msg = parent.recv()
        except EOFError:
            msg = "loading crashed the checker process"
    proc.kill()
    proc.join(timeout=1)
    return msg


def source_hash(source: str) -> str:
    return hashlib.sha1(source.strip().encode()).hexdigest()[:12]
