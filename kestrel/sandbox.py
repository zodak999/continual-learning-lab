"""AST-verified, timeout-guarded Python execution sandbox (objective Free-Energy sensor)."""
import ast
import re
import signal
import warnings

ALLOWED_STDLIB = {
    "array", "bisect", "cmath", "collections", "copy", "decimal", "fractions",
    "functools", "heapq", "itertools", "math", "operator", "re", "statistics",
    "string", "typing",
}


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".")[0]
    if root not in ALLOWED_STDLIB:
        raise ImportError(f"Module `{name}` is blocked in Kestrel sandbox.")
    return __import__(name, globals, locals, fromlist, level)


SAFE_BUILTINS = {
    "__import__": _safe_import,
    "abs": abs, "all": all, "any": any, "bin": bin, "bool": bool, "chr": chr,
    "complex": complex, "dict": dict, "divmod": divmod, "enumerate": enumerate,
    "filter": filter, "float": float, "frozenset": frozenset, "hex": hex,
    "int": int, "isinstance": isinstance, "len": len, "list": list, "map": map,
    "max": max, "min": min, "oct": oct, "ord": ord, "pow": pow, "range": range,
    "reversed": reversed, "round": round, "set": set, "slice": slice,
    "sorted": sorted, "str": str, "sum": sum, "tuple": tuple, "type": type, "zip": zip,
}


class _SandboxTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise _SandboxTimeout("Execution timed out (>2s)")


def _run_with_timeout(fn, seconds=2):
    if hasattr(signal, "SIGALRM"):
        old = signal.signal(signal.SIGALRM, _alarm_handler)
        signal.alarm(seconds)
        try:
            return fn()
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)
    return fn()


def extract_python_module(raw_text, func_name):
    """Extract safe leading stdlib imports + `def func_name(...):` block (supports type hints)."""
    text = raw_text.replace("\r\n", "\n")
    fences = re.findall(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    pattern = rf"(def\s+{re.escape(func_name)}\s*\([^\n]*\)\s*(?:->\s*[^\n:]+)?\s*:.*)"

    for cand in fences + [text]:
        m_def = re.search(pattern, cand, flags=re.DOTALL)
        if not m_def:
            continue

        prefix = cand[:m_def.start()]
        imports = []
        for ln in prefix.split("\n"):
            st = ln.strip()
            if st.startswith(("import ", "from ")):
                m_mod = re.match(r"^(?:from|import)\s+([a-zA-Z_]\w*)", st)
                if m_mod and m_mod.group(1) in ALLOWED_STDLIB:
                    imports.append(st)

        lines = m_def.group(1).split("\n")
        kept = [lines[0]]
        for ln in lines[1:]:
            if not ln.strip():
                kept.append("")
            elif ln.startswith((" ", "\t")):
                kept.append(ln)
            else:
                break
        body = "\n".join(kept).rstrip()
        return ("\n".join(imports) + "\n\n" + body) if imports else body
    return None


def _compile_namespace(code_str, func_name, extra_imports=()):
    ns = {"__builtins__": SAFE_BUILTINS}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        for imp in extra_imports:
            exec(compile(imp, "<kestrel_imp>", "exec"), ns, ns)
        exec(compile(code_str, "<kestrel_sandbox>", "exec"), ns, ns)
    fn = ns.get(func_name)
    if not callable(fn):
        raise ValueError(f"Function `{func_name}` not defined.")
    return ns, fn


def verify_io_cases(code_str, func_name, io_cases):
    """Verify candidate function against list of (args_tuple, expected_output)."""
    if not code_str:
        return 0, len(io_cases), f"No valid `def {func_name}(...):` block found."
    try:
        _, fn = _run_with_timeout(lambda: _compile_namespace(code_str, func_name))
    except Exception as exc:
        return 0, len(io_cases), f"Compile/Exec error: {type(exc).__name__}: {exc}"

    passed, first_err = 0, None
    for args, expected in io_cases:
        try:
            got = _run_with_timeout(lambda: fn(*args))
            if got == expected:
                passed += 1
            elif first_err is None:
                first_err = f"{func_name}{args} returned {got!r}, expected {expected!r}"
        except Exception as exc:
            if first_err is None:
                first_err = f"{func_name}{args} raised {type(exc).__name__}: {exc}"
    return passed, len(io_cases), first_err


def verify_asserts(code_str, func_name, assert_lines, test_imports=()):
    """Verify candidate function against real Python `assert ...` statements (e.g. MBPP)."""
    if not code_str:
        return 0, len(assert_lines), f"No valid `def {func_name}(...):` block found."
    try:
        ns, _ = _run_with_timeout(lambda: _compile_namespace(code_str, func_name, extra_imports=test_imports))
    except Exception as exc:
        return 0, len(assert_lines), f"Compile/Exec error: {type(exc).__name__}: {exc}"

    passed, first_err = 0, None
    for line in assert_lines:
        try:
            _run_with_timeout(lambda: exec(compile(line, "<kestrel_assert>", "exec"), ns, ns))
            passed += 1
        except Exception as exc:
            if first_err is None:
                first_err = f"Failed `{line}` -> {type(exc).__name__}: {exc}"
    return passed, len(assert_lines), first_err


def inspect_mbpp_function(ref_code, test_list, max_lines=20):
    """Extract (func_name, signature_str) from a reference MBPP task via AST (never shown to Kestrel)."""
    non_empty = [ln for ln in ref_code.splitlines() if ln.strip()]
    if len(non_empty) > max_lines:
        return None, None
    try:
        tree = ast.parse(ref_code)
    except SyntaxError:
        return None, None
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if len(funcs) != 1:
        return None, None
    fn = funcs[0]
    if not any(fn.name in t for t in test_list):
        return None, None
    args = [a.arg for a in fn.args.args]
    if fn.args.vararg or fn.args.kwarg or fn.args.defaults:
        return None, None
    return fn.name, f"def {fn.name}({', '.join(args)}):"
