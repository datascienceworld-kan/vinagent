import json
import logging
import subprocess
import sys
import tempfile
import os
from typing import Dict, Any, Optional
from langchain_core.language_models import BaseLanguageModel

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal shared helpers
# ---------------------------------------------------------------------------


def _fix_double_escaped(code: str) -> str:
    """
    Repair code strings where the LLM double-escaped newlines/tabs.

    When an LLM returns JSON and double-escapes its output, every structural
    newline between statements arrives as the two-character sequence  \\ + n
    instead of a real newline character.  We detect this by checking whether
    the field contains *any* real newline at all: if it does, json.loads
    decoded the JSON correctly and we must not touch it (a blanket replace
    would corrupt legitimate \\n escape sequences inside Python string
    literals).  Only when there are zero real newlines do we do the unescape.
    """
    if "\n" not in code:
        # Entire code is on one line — LLM double-escaped.
        code = code.replace("\\n", "\n").replace("\\t", "\t")
    return code


def _strip_self_imports(code: str, test_code: str) -> str:
    """
    Remove import lines from *test_code* that try to import names already
    defined in *code*.

    LLMs frequently emit patterns like ``from your_module import fn`` or
    ``from script import fn`` even though the function is already present
    in the temp script above the test section.  This strips those lines so
    the test can reference the function directly.
    """
    import re

    # Collect all top-level names defined in code (functions & classes).
    defined_names = set(re.findall(r"^(?:def|class)\s+(\w+)", code, re.MULTILINE))
    if not defined_names:
        return test_code

    cleaned_lines = []
    for line in test_code.splitlines():
        stripped = line.strip()
        # Match:  from <anything> import name1, name2  OR  import <name>
        m_from = re.match(r"^from\s+\S+\s+import\s+(.+)$", stripped)
        m_import = re.match(r"^import\s+(\S+)", stripped)
        if m_from:
            imported = {n.strip().split(" as ")[0] for n in m_from.group(1).split(",")}
            if imported & defined_names:  # any overlap → drop line
                continue
        elif m_import:
            name = m_import.group(1).split(".")[0]
            if name in defined_names:  # importing a defined name
                continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def _fix_main_wrapper(code: str) -> str:
    """
    Collapse the common LLM anti-pattern where the real implementation is
    placed in an undecorated helper and @primary_function is put on a trivial
    ``main()`` wrapper that only calls that helper.

    Before::

        def compute_stats(df): ...

        @primary_function
        def main(df):
            return compute_stats(df)

    After::

        @primary_function
        def compute_stats(df): ...
    """
    import re, ast

    # Quick exit: no main() wrapper at all.
    if not re.search(r"@primary_function\s+def main\b", code):
        return code

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code  # Can't parse; leave as-is for the error reporter.

    # Find the @primary_function-decorated main() and the single call inside it.
    main_node = None
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == "main"
            and any(
                (isinstance(d, ast.Name) and d.id == "primary_function")
                or (isinstance(d, ast.Attribute) and d.attr == "primary_function")
                for d in node.decorator_list
            )
        ):
            main_node = node
            break

    if main_node is None:
        return code

    # Find the single function name called inside main().
    body = main_node.body  # type: ignore[union-attr]
    # Strip a leading docstring if present.
    stmts = [
        s
        for s in body
        if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))
    ]
    if len(stmts) != 1:
        return code  # Complex body — leave it alone.

    stmt = stmts[0]
    # Accept both  `return fn(...)` and bare `fn(...)`.
    if isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.Call):
        call_node = stmt.value
    elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        call_node = stmt.value
    else:
        return code

    if isinstance(call_node.func, ast.Name):  # type: ignore[union-attr]
        delegate_name = call_node.func.id  # type: ignore[union-attr]
    elif isinstance(call_node.func, ast.Attribute):  # type: ignore[union-attr]
        delegate_name = call_node.func.attr  # type: ignore[union-attr]
    else:
        return code

    if delegate_name == "main":
        return code  # Recursive — skip.

    # Rewrite: add @primary_function before the delegate def, remove main().
    lines = code.splitlines()

    # Remove the   @primary_function / def main ... block (including its body).
    main_start = main_node.lineno - 1  # 0-indexed
    main_end = main_node.end_lineno  # exclusive slice end
    # Also remove the @primary_function decorator line just above def main.
    decorator_line = main_node.decorator_list[0].lineno - 1
    # Go one further up in case there's a blank line between decorator & def.
    new_lines = lines[:decorator_line] + lines[main_end:]  # type: ignore[misc]

    # Find the delegate function definition and inject @primary_function.
    result_lines = []
    injected = False
    for i, line in enumerate(new_lines):
        if not injected and re.match(
            rf"^def {re.escape(delegate_name)}\b", line.lstrip()
        ):
            indent = len(line) - len(line.lstrip())
            result_lines.append(" " * indent + "@primary_function")
            injected = True
        result_lines.append(line)

    return "\n".join(result_lines) if injected else code


def _generate_and_test(
    llm: BaseLanguageModel,
    prompt: str,
    assets_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Send *prompt* to the LLM, parse the returned JSON, write the resulting
    code to a temp file, execute it, and return the standardised result dict.
    """
    try:
        response = llm.invoke(prompt)
        response_text = (
            response.content.strip()
            if hasattr(response, "content")
            else str(response).strip()
        )

        # Strip markdown fences
        if response_text.startswith("```"):
            lines = response_text.split("\n")
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            response_text = "\n".join(lines).strip()

        # Parse JSON
        result: dict = {}
        try:
            result = json.loads(response_text)
        except json.JSONDecodeError:
            start = response_text.find("{")
            end = response_text.rfind("}")
            if start != -1 and end != -1:
                result = json.loads(response_text[start : end + 1])
            else:
                raise ValueError("Could not extract JSON from LLM response.")

        code = result.get("code", "")
        test_code = result.get("test_code", "")
        setup_code = result.get("setup_code", "")
        dependencies = result.get("dependencies", [])

        # LLMs sometimes double-escape newlines — the entire code arrives as a
        # single line with literal \n two-char sequences between statements.
        # We only unescape when there are NO real newlines in the field at all
        # (safe heuristic: proper JSON decoding always produces real newlines
        # for structural line breaks, so a zero-newline string is proof of
        # double-escaping).  Doing a blanket replace would corrupt \n escape
        # sequences that are legitimately inside Python string literals.
        code = _fix_double_escaped(code)
        test_code = _fix_double_escaped(test_code)
        setup_code = _fix_double_escaped(setup_code)

        # Remove any import lines in test_code that try to import names
        # already defined in code (e.g. `from your_module import fn`).
        test_code = _strip_self_imports(code, test_code)

        # Collapse @primary_function main() wrapper → decorator on real fn.
        code = _fix_main_wrapper(code)

        # Assemble: setup fixtures first, then tool definition, then assertions.
        # Prepend a sys.path bootstrap so the subprocess can import vinagent
        # and any other local packages — more reliable than PYTHONPATH env var
        # which can be mangled by shells, conda wrappers, or empty-string entries.
        # Convert all sys.path entries to absolute paths. This ensures that empty
        # strings ('') representing the parent's CWD are correctly translated to
        # absolute paths, preventing them from resolving incorrectly when the
        # subprocess runs in `cwd=assets_dir`.
        abs_sys_path = [os.path.abspath(p) if p else os.getcwd() for p in sys.path]
        sys_path_repr = repr(abs_sys_path)
        path_header = (
            "import sys as _sys\n" f"_sys.path = {sys_path_repr} + _sys.path\n"
        )
        parts = [path_header]
        if setup_code.strip():
            parts.append(f"# --- SETUP: create test fixtures ---\n{setup_code}")
        parts.append(code)
        parts.append(f"# --- TEST CODE ---\n{test_code}")
        full_script = "\n\n".join(parts)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(full_script)
            temp_path = f.name

        try:
            # Inherit all env vars (API keys, proxy settings, etc.) from the
            # parent process.  PYTHONPATH is no longer needed because sys.path
            # is injected directly into the script above.
            env = os.environ.copy()

            exe_result = subprocess.run(
                [sys.executable, temp_path],
                capture_output=True,
                text=True,
                timeout=30,
                env=env,
                cwd=assets_dir if assets_dir else None,
            )

            if exe_result.returncode == 0:
                logger.info("Generated tool passed the tests.")
                return {
                    "success": True,
                    "code": code,
                    "dependencies": dependencies,
                    "test_code": test_code,
                    "output": exe_result.stdout,
                    "error": None,
                }
            else:
                error = f"{exe_result.stderr}\n{exe_result.stdout}".strip()
                logger.error(f"Generated tool failed the tests:\n{error}")
                return {
                    "success": False,
                    "code": code,
                    "dependencies": dependencies,
                    "test_code": test_code,
                    "error": f"Test failed: {error}",
                }

        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    except Exception as exc:
        logger.error(f"Error in tool generation: {exc}")
        return {
            "success": False,
            "code": "",
            "dependencies": [],
            "test_code": "",
            "error": str(exc),
        }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def suggest_tool(
    llm: BaseLanguageModel,
    description: str,
    input_desc: str,
    output_desc: str,
    assets_dir: Optional[str] = None,
    *args,
    **kwargs,
) -> Dict[str, Any]:
    """
    Suggest a Python tool (function) from a description, input, and output spec.

    Uses an LLM to generate the function code, a versioned pip dependency list,
    and a test sample.  The tool is considered successful only if the test passes.

    Returns
    -------
    dict
        Keys: ``success``, ``code``, ``dependencies``, ``test_code``,
        ``output`` (stdout on success), ``error`` (stderr on failure).
    """
    prompt = f"""You are an expert Python developer.
I need a Python function based on the following specifications:

- Description: {description}
- Input constraints: {input_desc}
- Output constraints: {output_desc}

Provide a robust, well-documented Python function implementation.
IMPORTANT — @primary_function placement rule:
  - Add `from vinagent.register import primary_function` at the top.
  - Place `@primary_function` DIRECTLY above the actual tool function (the one that implements the task).
  - Do NOT create a separate wrapper or stub called `main`. Decorate the real function itself.
  - There must be exactly ONE function decorated with @primary_function.
  - WRONG PATTERN (forbidden):  def real_fn(...): ...  |  @primary_function  |  def main(...): return real_fn(...)
  - RIGHT PATTERN:  @primary_function  |  def real_fn(...): ...
Provide a list of third-party pip dependencies WITH their minimum compatible version
(e.g. "pandas>=2.0.0", "openpyxl>=3.1.0").
Provide a test code sample that calls the function directly and verifies it with assert statements.
CRITICAL for test_code:
  - The function is already defined in the same script — do NOT import it.
  - Do NOT use `from <anything> import <function_name>` or `import <module>`.
  - Call the function directly by name and assert the results.
Provide setup_code that creates any test fixtures the test needs (sample files, directories, etc.).
CRITICAL for setup_code:
  - setup_code runs BEFORE the function definition in the same script.
  - If the test reads a file (e.g. an Excel, CSV, JSON file), create it here with in-memory data.
  - Example: if the tool reads 'test.xlsx', write a small DataFrame to 'test.xlsx' using openpyxl/pandas.
  - If no fixtures are needed, set setup_code to an empty string "".

Return STRICT JSON (no backticks, no markdown, no explanations):
{{
    "code": "The raw Python code for the tool function (include all necessary imports and @primary_function)",
    "dependencies": ["package>=X.Y.Z", "..."],
    "setup_code": "Python code that creates any test fixtures needed by test_code (or empty string)",
    "test_code": "Python code with assert statements. Call the function directly — do not import it."
}}
"""
    return _generate_and_test(llm, prompt, assets_dir=assets_dir)


def fix_tool_code(
    llm: BaseLanguageModel,
    description: str,
    input_desc: str,
    output_desc: str,
    previous_code: str,
    error_log: str,
    assets_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Ask the LLM to fix a tool that failed its subprocess test.

    The full error log from the failed run is injected into the prompt so the
    LLM can address the root cause directly.

    Returns
    -------
    dict
        Same format as :func:`suggest_tool`.
    """
    prompt = f"""You are an expert Python developer fixing a broken tool.

## Original specification
- Description: {description}
- Input: {input_desc}
- Output: {output_desc}

## Previous code (FAILED)
```python
{previous_code}
```

## Error log from the failed test
```
{error_log}
```

Fix the code so it passes the test assertions. Address the root cause shown in the error log.
IMPORTANT — @primary_function placement rule:
  - Add `from vinagent.register import primary_function` at the top.
  - Place `@primary_function` DIRECTLY above the actual tool function (the one that implements the task).
  - Do NOT create a separate wrapper or stub called `main`. Decorate the real function itself.
  - WRONG PATTERN (forbidden):  def real_fn(...): ...  |  @primary_function  |  def main(...): return real_fn(...)
  - RIGHT PATTERN:  @primary_function  |  def real_fn(...): ...
Include versioned pip dependencies (e.g. "pandas>=2.0.0").
Include setup_code that creates any test fixtures the test needs.
CRITICAL for setup_code:
  - setup_code runs BEFORE the function definition in the same script.
  - If the test reads a file (e.g. an Excel, CSV, JSON file), create it here with in-memory data.
  - If no fixtures are needed, set setup_code to an empty string "".

Return STRICT JSON (no markdown, no explanations):
{{
    "code": "Fixed Python code including all imports and @primary_function",
    "dependencies": ["package>=X.Y.Z", "..."],
    "setup_code": "Python code that creates any test fixtures needed by test_code (or empty string)",
    "test_code": "Python test code with assert statements. The fixed function is already defined above — call it directly, do NOT import it."
}}
"""
    return _generate_and_test(llm, prompt, assets_dir=assets_dir)
