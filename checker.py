"""checker.py — Comprehensive deep semantic/type-aware syntax checker for SQL, Python, and R.
Exposed as POST /check-syntax  { language, code } → { errors: [...] }

Each error: { type, line, language, message, fix }
"""

import re
import ast
import keyword

try:
    import ast
except ImportError:
    ast = None

MAX_PAYLOAD_BYTES = 100 * 1024  # 100 KB


def _lines(code):
    return code.split('\n')


def _dedupe_errors(errors):
    seen = set()
    deduped = []
    for e in errors:
        key = (e.get('line'), e.get('language'), e.get('message', '')[:80])
        if key not in seen:
            seen.add(key)
            deduped.append(e)
    return deduped


def _strip_sql_comments_and_strings(code):
    unclosed_block = bool(re.search(r'/\*.*\Z', code, re.DOTALL))
    code = re.sub(r'/\*.*?\*/', ' ', code, flags=re.DOTALL)
    code = re.sub(r'--[^\n]*', ' ', code)
    code = re.sub(r"'[^']*'", "''", code)
    code = re.sub(r'"[^"]*"', '""', code)
    return code, unclosed_block


def _strip_py_comments_and_strings(code):
    lines = code.split('\n')
    out_lines = []
    for line in lines:
        line = re.sub(r'""".*?"""', ' "" "', line, flags=re.DOTALL)
        line = re.sub(r"'''.*?'''", " '' '", line, flags=re.DOTALL)
        in_single = False
        in_double = False
        comment_idx = None
        for i, ch in enumerate(line):
            if ch == "'" and not in_double:
                in_single = not in_single
            elif ch == '"' and not in_single:
                in_double = not in_double
            elif ch == '#' and not in_single and not in_double:
                comment_idx = i
                break
        if comment_idx is not None:
            line = line[:comment_idx]
        line = re.sub(r"'[^']*'", "''", line)
        line = re.sub(r'"[^"]*"', '""', line)
        out_lines.append(line)
    return '\n'.join(out_lines)


def _strip_r_comments_and_strings(code):
    lines = code.split('\n')
    out_lines = []
    for line in lines:
        line = re.sub(r'"[^"]*"', '""', line)
        line = re.sub(r"'[^']*'", "''", line)
        in_single = False
        in_double = False
        comment_idx = None
        for i, ch in enumerate(line):
            if ch == "'" and not in_double:
                in_single = not in_single
            elif ch == '"' and not in_single:
                in_double = not in_double
            elif ch == '#' and not in_single and not in_double:
                comment_idx = i
                break
        if comment_idx is not None:
            line = line[:comment_idx]
        out_lines.append(line)
    return '\n'.join(out_lines)


def _err(ln, lang, msg, fix, kind='error'):
    return {'type': kind, 'line': ln, 'language': lang, 'message': msg, 'fix': fix}


SQL_KEYWORDS = {
    'SELECT', 'FROM', 'WHERE', 'INSERT', 'UPDATE', 'DELETE', 'CREATE', 'DROP',
    'ALTER', 'TABLE', 'INDEX', 'VIEW', 'INTO', 'VALUES', 'SET', 'JOIN', 'LEFT',
    'RIGHT', 'INNER', 'OUTER', 'ON', 'GROUP', 'ORDER', 'BY', 'HAVING', 'LIMIT',
    'OFFSET', 'UNION', 'ALL', 'DISTINCT', 'AS', 'AND', 'OR', 'NOT', 'NULL',
    'IS', 'LIKE', 'IN', 'BETWEEN', 'EXISTS', 'CASE', 'WHEN', 'THEN', 'ELSE',
    'END', 'CAST', 'CONVERT', 'NULLIF', 'COALESCE', 'INSERT', 'TRUNCATE',
    'COMMIT', 'ROLLBACK', 'GRANT', 'REVOKE', 'PRAGMA', 'EXPLAIN', 'ANALYZE',
    'VALUE', 'TYPE', 'COMMENT', 'LIST', 'QUOTE', 'LATERAL', 'ACTION',
    'STATUS', 'DATE', 'KEY', 'DATA', 'NAME',
}

SQL_BUILTINS = {
    'COUNT', 'SUM', 'AVG', 'MIN', 'MAX', 'ROUND', 'CEIL', 'CEILING', 'FLOOR',
    'ABS', 'SQRT', 'MOD', 'POWER', 'EXP', 'LOG', 'LN', 'SIGN', 'TRUNC',
    'STDEV', 'STDDEV', 'VARIANCE', 'VAR', 'UPPER', 'LOWER', 'LENGTH',
    'SUBSTR', 'SUBSTRING', 'TRIM', 'LTRIM', 'RTRIM', 'REPLACE', 'CONCAT',
    'CHARINDEX', 'INSTR', 'LPAD', 'RPAD', 'REVERSE', 'LEFT', 'RIGHT',
    'INITCAP', 'TRANSLATE',
}

SQL_NUMERIC_FUNCS = {
    'AVG', 'SUM', 'ROUND', 'CEIL', 'CEILING', 'FLOOR', 'ABS', 'SQRT',
    'MOD', 'POWER', 'EXP', 'LOG', 'LN', 'SIGN', 'TRUNC', 'TRUNCATE',
    'STDEV', 'STDDEV', 'VARIANCE', 'VAR',
}

_TEXT_COL_HINTS = {'name', 'email', 'title', 'description', 'label', 'address',
                   'text', 'message', 'comment', 'note', 'status', 'type',
                   'category', 'tag', 'slug', 'username', 'password', 'phone'}


def _split_sql_statements(code):
    code, _ = _strip_sql_comments_and_strings(code)
    statements = []
    current = []
    depth = 0
    i = 0
    while i < len(code):
        ch = code[i]
        if ch == '(':
            depth += 1
            current.append(ch)
        elif ch == ')':
            depth -= 1
            current.append(ch)
        elif ch == ';' and depth == 0:
            stmt = ''.join(current).strip()
            if stmt:
                statements.append(stmt)
            current = []
        else:
            current.append(ch)
        i += 1
    stmt = ''.join(current).strip()
    if stmt:
        statements.append(stmt)
    return statements
def check_sql(code):
    errors = []
    raw_lines = _lines(code)

    if len(code.encode('utf-8')) > MAX_PAYLOAD_BYTES:
        errors.append(_err(1, 'sql',
                           f'Code exceeds {MAX_PAYLOAD_BYTES // 1024} KB limit',
                           'Reduce code size or split into multiple files'))
        return errors

    code_no_comments, unclosed_block = _strip_sql_comments_and_strings(code)

    if unclosed_block:
        errors.append(_err(1, 'sql',
                           'Unclosed /* ... */ block comment',
                           'Close with */'))

    statements = _split_sql_statements(code)

    last_non_empty = None
    for i in range(len(raw_lines) - 1, -1, -1):
        if raw_lines[i].strip():
            last_non_empty = raw_lines[i]
            break
    if last_non_empty and not last_non_empty.strip().endswith(';'):
        errors.append(_err(len(raw_lines), 'sql',
                           'Missing trailing semicolon at end of file',
                           'Add ; at end of last statement'))

    for i, raw in enumerate(raw_lines):
        ln = i + 1
        if re.search(r';;', raw):
            errors.append(_err(ln, 'sql',
                               'Double semicolon ;; — extra empty statement',
                               'Remove extra semicolon'))

    for i, raw in enumerate(raw_lines):
        ln = i + 1
        stripped = re.sub(r'--.*$', '', raw).strip()
        if not stripped:
            continue
        clean = re.sub(r"'[^']*'", "''", stripped)
        clean = re.sub(r'"[^"]*"', '""', clean)
        upper = clean.upper()

        if '>>' in stripped:
            errors.append(_err(ln, 'sql',
                               'Invalid operator >> — SQL uses >, >=, <, <=, =, <>, !=',
                               'Replace >> with the correct comparison operator'))
        if '<<' in stripped:
            errors.append(_err(ln, 'sql',
                               'Invalid operator << — SQL uses <, <=, >, >=, =, <>, !=',
                               'Replace << with the correct comparison operator'))
        if '===' in stripped:
            errors.append(_err(ln, 'sql',
                               'Invalid operator === — SQL uses = for equality',
                               'Use: WHERE id = 5'))
        if re.search(r'(?<!=)={2}(?!=)', clean):
            if '==' in clean:
                errors.append(_err(ln, 'sql',
                                   "SQL uses single = for equality, not ==",
                                   'Use: WHERE col = value'))

        if re.search(r'\b(=|!=|<|>|<=|>=|AND|OR|LIKE|IN|BETWEEN)\s*;?\s*$', stripped.rstrip()):
            if not re.search(r'\b(WHERE|GROUP|ORDER|HAVING|LIMIT|UNION|INNER|LEFT|RIGHT|OUTER|JOIN|ON|SET|VALUES)\s*$', upper):
                last_word = re.findall(r'\b\w+\b', stripped)
                if last_word and last_word[-1].upper() in ('=', '!=', '<', '>', '<=', '>=', 'AND', 'OR', 'LIKE', 'IN', 'BETWEEN'):
                    errors.append(_err(ln, 'sql',
                                       f'Dangling operator {last_word[-1]} at end of line — condition is incomplete',
                                       'Complete the condition: AND column = value'))

        if re.search(r'/\s*0\b', clean):
            errors.append(_err(ln, 'sql',
                               'Division by zero literal / 0',
                               'Use a non-zero divisor or check for zero first'))

        if re.search(r'\b0x[0-9A-Fa-f]*[G-Zg-z][0-9A-Za-z]*\b', stripped):
            errors.append(_err(ln, 'sql',
                               'Invalid hexadecimal literal — contains non-hex characters',
                               'Hex literals use 0-9 and A-F only: 0xFF or 0x1A3C'))

        for typo, fix in [('TRUEE', 'TRUE'), ('FALSEE', 'FALSE'),
                          ('FLASE', 'FALSE'), ('NULLS ', 'NULL '),
                          ('NILL', 'NULL'), ('NULE', 'NULL')]:
            if re.search(rf'\b{typo}\b', upper):
                errors.append(_err(ln, 'sql',
                                   f'Possible typo — "{typo}" should be "{fix}"',
                                   f'Replace {typo} with {fix}'))

        if re.search(r'\bNOT\s+NOT\b', upper):
            errors.append(_err(ln, 'sql',
                               'Redundant double NOT NOT — double negation cancels out',
                               'Remove one NOT or rewrite the condition positively'))

        # SQL keyword typos
        sql_typos = [
            ('SELCT', 'SELECT'), ('SELCET', 'SELECT'), ('SELCT', 'SELECT'),
            ('INSER', 'INSERT'), ('INSRET', 'INSERT'),
            ('UPDAT', 'UPDATE'), ('UPDTE', 'UPDATE'),
            ('DELET', 'DELETE'), ('DELETe', 'DELETE'),
            ('FRM', 'FROM'), ('FORM', 'FROM'),
            ('WHR', 'WHERE'), ('WHER', 'WHERE'),
            ('GRP', 'GROUP'), ('GRUP', 'GROUP'),
            ('ORD', 'ORDER'), ('ORDRE', 'ORDER'),
            ('HAVNG', 'HAVING'),
            ('JOIN', 'JOIN'),  # valid, skip
        ]
        for typo, fix in sql_typos:
            if typo != fix and re.search(rf'\b{typo}\b', upper):
                errors.append(_err(ln, 'sql',
                                   f'Possible keyword typo — "{typo}" should be "{fix}"',
                                   f'Replace {typo} with {fix}'))

        if re.search(r'\bREFERENCES\b', upper) and not re.search(r'\bREFERENCES\s*\(', upper):
            if re.search(r'\bREFERENCES\s*;?\s*$', upper) or re.search(r'\bREFERENCES\s*$', upper):
                errors.append(_err(ln, 'sql',
                                   'Dangling REFERENCES clause',
                                   'Add foreign key definition: REFERENCES parent_table(col)'))

        if re.search(r'\bDEFAULT\b', upper) and not re.search(r'\bDEFAULT\s*[\'\"\w\(]', upper):
            if re.search(r'\bDEFAULT\s*;?\s*$', upper) or re.search(r'\bDEFAULT\s*$', upper):
                errors.append(_err(ln, 'sql',
                                   'Dangling DEFAULT clause',
                                   'Add default value: DEFAULT value'))

        if re.search(r"OR\s+1\s*=\s*1", upper) or re.search(r"1\s*=\s*1\s*OR", upper):
            errors.append(_err(ln, 'sql',
                               'SQL tautology: 1=1 — always true, potential SQL injection bypass',
                               'Review WHERE clause for injection vulnerabilities', 'warning'))

        if re.search(r'\b\d+\.\d+\.\d+\b', stripped):
            errors.append(_err(ln, 'sql',
                               'Invalid number format — "1.2.3" is not a valid SQL numeric literal',
                               'Use a valid number: 1.2'))
    for stmt_idx, stmt in enumerate(statements):
        stmt_clean = re.sub(r"'[^']*'", "''", stmt)
        stmt_clean = re.sub(r'"[^"]*"', '""', stmt_clean)
        stmt_upper = stmt_clean.upper()

        stmt_start_line = 1
        accumulated = 0
        for i, raw in enumerate(raw_lines):
            accumulated += len(raw) + 1
            if accumulated >= sum(len(s) + 1 for s in statements[:stmt_idx]) + 1:
                stmt_start_line = i + 1
                break

        if re.search(r',\s*(FROM|WHERE|GROUP|ORDER|HAVING|LIMIT|UNION|;|\))', stmt_upper):
            errors.append(_err(stmt_start_line, 'sql',
                               'Trailing comma before clause/parenthesis',
                               'Remove the trailing comma'))

        if re.search(r'=\s*NULL\b', stmt_upper) or re.search(r'<>\s*NULL\b', stmt_upper) or re.search(r'!=\s*NULL\b', stmt_upper):
            errors.append(_err(stmt_start_line, 'sql',
                               'Use IS NULL / IS NOT NULL instead of = NULL / <> NULL / != NULL',
                               'Use: WHERE col IS NULL or WHERE col IS NOT NULL'))

        single_count = stmt.count("'") - stmt.count("''")
        if single_count % 2 != 0:
            errors.append(_err(stmt_start_line, 'sql',
                               'Unclosed single quote string literal',
                               'Close the string with a matching quote'))
        double_count = stmt.count('"') - stmt.count('""')
        if double_count % 2 != 0:
            errors.append(_err(stmt_start_line, 'sql',
                               'Unclosed double quote string literal',
                               'Close the string with a matching quote'))

        open_paren = stmt.count('(')
        close_paren = stmt.count(')')
        if open_paren != close_paren:
            errors.append(_err(stmt_start_line, 'sql',
                               f'Unmatched parentheses — {open_paren} opening, {close_paren} closing',
                               'Balance all opening and closing parentheses'))

        join_matches = list(re.finditer(r'\bJOIN\b', stmt_upper))
        for jm in join_matches:
            rest = stmt_upper[jm.end():]
            next_clause = re.search(r'\b(ON|USING|WHERE|GROUP|ORDER|LIMIT|JOIN|;)', rest)
            if not next_clause or next_clause.group(1) not in ('ON', 'USING'):
                errors.append(_err(stmt_start_line, 'sql',
                                   'JOIN missing ON or USING clause',
                                   'Add ON or USING: JOIN table2 ON table1.id = table2.id'))

        if re.search(r'(=|!=|<|>|<=|>=|AND|OR|LIKE|IN|BETWEEN)\s*;?\s*$', stmt_clean.rstrip()):
            if not re.search(r'\b(WHERE|GROUP|ORDER|HAVING|LIMIT|UNION)\s*$', stmt_upper):
                errors.append(_err(stmt_start_line, 'sql',
                                   'Dangling operator at end of statement',
                                   'Complete the condition before the semicolon'))

        for kw in ('IN', 'VALUES', 'CHECK', 'DISTINCT ON'):
            if re.search(rf'\b{kw}\s*\(\s*\)', stmt_upper):
                errors.append(_err(stmt_start_line, 'sql',
                                   f'Empty {kw}() — must contain at least one value or subquery',
                                   f'Add content: {kw}(1) or {kw}(SELECT id FROM ...)'))

        if '>>' in stmt_clean:
            errors.append(_err(stmt_start_line, 'sql',
                               'Invalid operator >> — SQL uses >, >=, <, <=, =, <>, !=',
                               'Replace >> with correct operator'))
        if '<<' in stmt_clean:
            errors.append(_err(stmt_start_line, 'sql',
                               'Invalid operator << — SQL uses <, <=, >, >=, =, <>, !=',
                               'Replace << with correct operator'))
        if '===' in stmt_clean:
            errors.append(_err(stmt_start_line, 'sql',
                               'Invalid operator === — SQL uses = for equality',
                               'Use: WHERE id = 5'))

        ins = re.search(r'INSERT\s+INTO\s+\w+\s*\(([^)]+)\)\s*VALUES\s*\(([^)]*)\)', stmt_upper)
        if ins:
            cols = [c.strip() for c in ins.group(1).split(',') if c.strip()]
            vals = [v.strip() for v in ins.group(2).split(',') if v.strip()]
            if cols and vals and len(cols) != len(vals):
                errors.append(_err(stmt_start_line, 'sql',
                                   f'INSERT column/value count mismatch — {len(cols)} column(s) but {len(vals)} value(s)',
                                   'Make sure column count matches VALUES count'))

        union_parts = re.split(r'\bUNION\b', stmt_upper)
        if len(union_parts) > 1:
            col_counts = []
            for part in union_parts:
                select_match = re.search(r'SELECT\s+(.+?)\s+FROM', part, re.IGNORECASE | re.DOTALL)
                if select_match:
                    cols_part = select_match.group(1)
                    depth = 0
                    comma_count = 0
                    for ch in cols_part:
                        if ch == '(':
                            depth += 1
                        elif ch == ')':
                            depth -= 1
                        elif ch == ',' and depth == 0:
                            comma_count += 1
                    col_counts.append(comma_count + 1 if cols_part.strip() else 0)
            if len(set(col_counts)) > 1 and len(col_counts) > 1:
                errors.append(_err(stmt_start_line, 'sql',
                                   f'UNION column count mismatch — parts have {set(col_counts)} columns',
                                   'All UNION parts must have the same number of columns'))

        case_matches = list(re.finditer(r'\bCASE\b', stmt_upper))
        for cm in case_matches:
            rest = stmt_upper[cm.end():]
            if not re.search(r'\bEND\b', rest):
                errors.append(_err(stmt_start_line, 'sql',
                                   'CASE missing END — every CASE must end with END',
                                   'Add END: CASE WHEN x = 1 THEN "a" ELSE "b" END'))

        if re.search(r'\bPARTITION\s+BY\s+ORDER\s+BY', stmt_upper):
            errors.append(_err(stmt_start_line, 'sql',
                               'PARTITION BY ORDER BY — invalid window clause order',
                               'Use: PARTITION BY col ORDER BY col'))
        if re.search(r'\bUNBOUNDED\s+(?!PRECEDING|FOLLOWING)', stmt_upper):
            errors.append(_err(stmt_start_line, 'sql',
                               'UNBOUNDED must be followed by PRECEDING or FOLLOWING',
                               'Use: UNBOUNDED PRECEDING or UNBOUNDED FOLLOWING'))

        if re.search(r'\bLIMIT\s+-\d+\b', stmt_upper):
            errors.append(_err(stmt_start_line, 'sql',
                               'LIMIT cannot be negative',
                               'Use: LIMIT 10'))
        if re.search(r'\bOFFSET\s+-\d+\b', stmt_upper):
            errors.append(_err(stmt_start_line, 'sql',
                               'OFFSET cannot be negative',
                               'Use: OFFSET 0'))

        if re.search(r"OR\s+['\"]1['\"]\s*=\s*['\"]1['\"]", stmt_upper) or re.search(r'OR\s+1\s*=\s*1', stmt_upper):
            errors.append(_err(stmt_start_line, 'sql',
                               'SQL tautology: OR 1=1 — always true, potential SQL injection bypass',
                               'Review WHERE clause for injection vulnerabilities', 'warning'))

    return _dedupe_errors(errors)
PY_WRONG_ARGS = {
    'list':  (r'list\s*\(\s*\d+(?:\s*,\s*[\d"\'])',
              'list() takes one iterable: list(range(5)) or list([1,2,3]), not list(1,2,3)'),
    'tuple': (r'tuple\s*\(\s*\d+(?:\s*,\s*\d+)',
              'tuple() takes one iterable: tuple([1,2,3]) not tuple(1,2,3)'),
    'set':   (r'set\s*\(\s*\d+(?:\s*,\s*\d+)+\s*\)',
              'set() takes one iterable: set([1,2,3]) not set(1,2,3)'),
    'dict':  (r'dict\s*\(\s*\[' ,
              'dict() takes keyword args or a mapping: dict(a=1) not dict([1,2])'),
    'len':   (r'len\s*\(\s*\d+',
              'len() requires a sequence/collection, not a number'),
    'abs':   (r'abs\s*\(\s*["\']',
              'abs() requires a numeric argument, not a string'),
    'round': (r'round\s*\(\s*["\']',
              'round() requires a numeric argument, not a string'),
    'pow':   (r'pow\s*\(\s*["\']',
              'pow() requires numeric arguments, not strings'),
    'sum':   (r'sum\s*\(\s*["\']',
              'sum() requires an iterable of numbers, not a string'),
}

PY_BUILTINS = {
    'abs', 'all', 'any', 'ascii', 'bin', 'bool', 'bytearray', 'bytes',
    'callable', 'chr', 'classmethod', 'compile', 'complex', 'delattr',
    'dict', 'dir', 'divmod', 'enumerate', 'eval', 'exec', 'filter',
    'float', 'format', 'frozenset', 'getattr', 'globals', 'hasattr',
    'hash', 'help', 'hex', 'id', 'input', 'int', 'isinstance', 'issubclass',
    'iter', 'len', 'list', 'locals', 'map', 'max', 'memoryview', 'min',
    'next', 'object', 'oct', 'open', 'ord', 'pow', 'print', 'property',
    'range', 'repr', 'reversed', 'round', 'set', 'setattr', 'slice',
    'sorted', 'staticmethod', 'str', 'sum', 'super', 'tuple', 'type',
    'vars', 'zip',
}

PY_BUILTIN_EXCEPTIONS = {
    'ArithmeticError', 'AssertionError', 'AttributeError',
    'BaseException', 'BlockingIOError', 'BrokenPipeError',
    'BufferError', 'BytesWarning', 'ChildProcessError',
    'ConnectionAbortedError', 'ConnectionError', 'ConnectionRefusedError',
    'ConnectionResetError', 'DeprecationWarning', 'EOFError',
    'EnvironmentError', 'Exception', 'FileExistsError',
    'FileNotFoundError', 'FloatingPointError', 'FutureWarning',
    'GeneratorExit', 'IOError', 'ImportError', 'ImportWarning',
    'IndentationError', 'IndexError', 'InterruptedError',
    'IsADirectoryError', 'KeyError', 'KeyboardInterrupt',
    'LookupError', 'MemoryError', 'ModuleNotFoundError',
    'NameError', 'NotADirectoryError', 'NotImplemented',
    'NotImplementedError', 'OSError', 'OverflowError',
    'PendingDeprecationWarning', 'PermissionError',
    'ProcessLookupError', 'RecursionError',
    'ReferenceError', 'ResourceWarning', 'RuntimeError',
    'RuntimeWarning', 'StopIteration', 'SyntaxError',
    'SyntaxWarning', 'SystemError', 'SystemExit', 'TabError',
    'TimeoutError', 'TypeError', 'UnboundLocalError',
    'UnicodeDecodeError', 'UnicodeEncodeError',
    'UnicodeError', 'UnicodeTranslateError', 'UnicodeWarning',
    'UserWarning', 'ValueError', 'Warning', 'ZeroDivisionError',
}

def _count_paren_depth(s):
    depth = 0
    for ch in s:
        if ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
    return depth
def check_python(code):
    errors = []
    raw_lines = _lines(code)

    if len(code.encode('utf-8')) > MAX_PAYLOAD_BYTES:
        errors.append(_err(1, 'python',
                           f'Code exceeds {MAX_PAYLOAD_BYTES // 1024} KB limit',
                           'Reduce code size or split into multiple files'))
        return errors

    code_for_ast = code
    syntax_errors = []
    for _pass in range(50):
        try:
            if ast:
                ast.parse(code_for_ast)
            break
        except (SyntaxError, IndentationError, TabError) as e:
            lineno = e.lineno or 1
            offset = e.offset or 0
            msg = e.msg or 'Syntax error'
            text = raw_lines[lineno - 1] if lineno <= len(raw_lines) else ''
            syntax_errors.append({
                'line': lineno,
                'offset': offset,
                'message': msg,
                'text': text,
            })
            lines = code_for_ast.split('\n')
            if lineno <= len(lines):
                # If error is about missing indented block, also neutralize the previous line
                # (the if/for/while/def statement missing a colon)
                if 'indented block' in msg or 'unexpected indent' in msg:
                    prev_lineno = lineno - 1
                    if prev_lineno >= 1 and prev_lineno <= len(lines):
                        lines[prev_lineno - 1] = 'pass'
                indent = ''
                for ch in lines[lineno - 1]:
                    if ch in (' ', '\t'):
                        indent += ch
                    else:
                        break
                line_content = lines[lineno - 1]
                open_parens = line_content.count('(') - line_content.count(')')
                open_brackets = line_content.count('[') - line_content.count(']')
                open_braces = line_content.count('{') - line_content.count('}')
                closings = ')' * max(0, open_parens) + ']' * max(0, open_brackets) + '}' * max(0, open_braces)
                if line_content.count('"""') % 2 == 1:
                    closings += '"""'
                elif line_content.count("'''") % 2 == 1:
                    closings += "'''"
                lines[lineno - 1] = indent + 'pass' + closings
                code_for_ast = '\n'.join(lines)
            else:
                break
        except Exception:
            break

    for se in syntax_errors:
        errors.append(_err(se['line'], 'python',
                           f'Syntax error: {se["message"]}',
                           f'Fix at line {se["line"]}: {se["text"].strip() if se["text"] else ""}'))

    try:
        if ast:
            tree = ast.parse(code_for_ast)
    except (SyntaxError, IndentationError, TabError):
        tree = None
    except Exception:
        tree = None

    if tree is not None:
        defined_names = set(dir(__builtins__)) if hasattr(__builtins__, '__dict__') else set()
        defined_names.update(PY_BUILTINS)
        defined_names.update(PY_BUILTIN_EXCEPTIONS)

        assigned_names = set()
        function_defs = set()
        class_defs = set()

        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        assigned_names.add(target.id)
            elif isinstance(node, ast.FunctionDef):
                function_defs.add(node.name)
                assigned_names.add(node.name)
            elif isinstance(node, ast.AsyncFunctionDef):
                function_defs.add(node.name)
                assigned_names.add(node.name)
            elif isinstance(node, ast.ClassDef):
                class_defs.add(node.name)
                assigned_names.add(node.name)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.asname or alias.name.split('.')[0]
                    assigned_names.add(name)
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    name = alias.asname or alias.name
                    assigned_names.add(name)
            elif isinstance(node, ast.AnnAssign):
                if isinstance(node.target, ast.Name):
                    assigned_names.add(node.target.id)

        defined_names.update(assigned_names)
        defined_names.update(function_defs)
        defined_names.update(class_defs)

        class ScopeTracker(ast.NodeVisitor):
            def __init__(self):
                self.errors = []
                self.in_function = False
                self.in_loop = False
                self.in_async = False
                self.return_seen = False

            def visit_FunctionDef(self, node):
                old = self.in_function
                self.in_function = True
                self.return_seen = False
                self.generic_visit(node)
                self.in_function = old

            def visit_AsyncFunctionDef(self, node):
                old = self.in_async
                self.in_async = True
                self.in_function = True
                self.return_seen = False
                self.generic_visit(node)
                self.in_async = old
                self.in_function = old

            def visit_For(self, node):
                old = self.in_loop
                self.in_loop = True
                self.generic_visit(node)
                self.in_loop = old

            def visit_While(self, node):
                old = self.in_loop
                self.in_loop = True
                self.generic_visit(node)
                self.in_loop = old

            def visit_Return(self, node):
                if self.in_function and self.return_seen:
                    self.errors.append(_err(node.lineno, 'python',
                                            'Unreachable code after return statement',
                                            'Remove code after return or restructure'))
                if not self.in_function:
                    self.errors.append(_err(node.lineno, 'python',
                                            'return statement outside of a function',
                                            'Place return inside a def block'))
                self.return_seen = True
                self.generic_visit(node)

            def visit_Await(self, node):
                if not self.in_async:
                    self.errors.append(_err(node.lineno, 'python',
                                            'await used outside async function',
                                            'Add async keyword: async def my_func():'))

            def visit_Yield(self, node):
                if not self.in_function:
                    self.errors.append(_err(node.lineno, 'python',
                                            'yield outside function — yield can only appear inside a def',
                                            'Wrap in a generator function: def gen(): yield value'))

            def visit_Break(self, node):
                if not self.in_loop:
                    self.errors.append(_err(node.lineno, 'python',
                                            'break outside loop — can only be used inside for/while',
                                            'Place break inside a for or while loop'))

            def visit_Continue(self, node):
                if not self.in_loop:
                    self.errors.append(_err(node.lineno, 'python',
                                            'continue outside loop — can only be used inside for/while',
                                            'Place continue inside a for or while loop'))

        tracker = ScopeTracker()
        tracker.visit(tree)
        errors.extend(tracker.errors)

        for node in ast.walk(tree):
            if not hasattr(node, 'lineno'):
                continue
            lineno = node.lineno

            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for default in node.args.defaults:
                    if isinstance(default, (ast.List, ast.Dict)):
                        errors.append(_err(lineno, 'python',
                                           f'Mutable default argument in function "{node.name}"',
                                           'Use None default and assign inside function: def f(x=None): if x is None: x = []'))
                for default in node.args.kw_defaults:
                    if default and isinstance(default, (ast.List, ast.Dict)):
                        errors.append(_err(lineno, 'python',
                                           f'Mutable default argument in function "{node.name}"',
                                           'Use None default and assign inside function'))

            if isinstance(node, ast.ExceptHandler):
                if node.type is None:
                    errors.append(_err(lineno, 'python',
                                       'Bare except: clause — catches all exceptions including SystemExit and KeyboardInterrupt',
                                       'Use: except Exception:'))

            if isinstance(node, ast.Compare):
                for op in node.ops:
                    if isinstance(op, ast.Eq):
                        for comp in node.comparators:
                            if isinstance(comp, ast.Constant) and comp.value is None:
                                errors.append(_err(lineno, 'python',
                                                   'Use "is None" instead of "== None"',
                                                   'Use: if x is None:'))
                    if isinstance(op, ast.NotEq):
                        for comp in node.comparators:
                            if isinstance(comp, ast.Constant) and comp.value is None:
                                errors.append(_err(lineno, 'python',
                                                   'Use "is not None" instead of "!= None"',
                                                   'Use: if x is not None:'))

            if isinstance(node, ast.Compare):
                for op in node.ops:
                    if isinstance(op, ast.Eq):
                        # Check left side for type(x) == Y pattern
                        if isinstance(node.left, ast.Call) and isinstance(node.left.func, ast.Name) and node.left.func.id == 'type':
                            errors.append(_err(lineno, 'python',
                                               'Use isinstance(x, Y) instead of type(x) == Y',
                                               'Use: isinstance(x, int)'))
                        for comp in node.comparators:
                            if isinstance(comp, ast.Call) and isinstance(comp.func, ast.Name) and comp.func.id == 'type':
                                errors.append(_err(lineno, 'python',
                                                   'Use isinstance(x, Y) instead of type(x) == Y',
                                                   'Use: isinstance(x, int)'))

            if isinstance(node, ast.JoinedStr):
                has_formatted = any(isinstance(v, ast.FormattedValue) for v in node.values)
                if not has_formatted and len(node.values) > 0:
                    errors.append(_err(lineno, 'python',
                                       'Empty f-string — no variables being formatted',
                                       'Use a regular string: f"no vars" -> "no vars"', 'warning'))

            if isinstance(node, ast.BinOp):
                if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                    if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                        if node.right.value == 0:
                            errors.append(_err(lineno, 'python',
                                               f'Literal division/modulo by zero ({type(node.op).__name__} by 0)',
                                               'Use a non-zero divisor'))

            if isinstance(node, ast.Assert):
                if isinstance(node.test, ast.Tuple):
                    errors.append(_err(lineno, 'python',
                                       'assert((cond, msg)) creates a tuple — always truthy',
                                       'Use: assert condition, "message" (no outer parens)', 'warning'))

            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                name = node.id
                if name not in defined_names:
                    errors.append(_err(lineno, 'python',
                                       f'Undefined variable "{name}"',
                                       f'Define {name} before use or import it'))

    for i, raw in enumerate(raw_lines):
        ln = i + 1
        stripped = raw.strip()
        if not stripped or stripped.startswith('#'):
            continue
        clean = _strip_py_comments_and_strings(raw)

        for fname, (pat, fix_msg) in PY_WRONG_ARGS.items():
            if re.search(pat, clean):
                errors.append(_err(ln, 'python', fix_msg, fix_msg))

        m = re.search(r'sys\.exit\s*\(([^)]+)\)', clean)
        if m:
            args = [a.strip() for a in m.group(1).split(',') if a.strip()]
            if len(args) > 1:
                errors.append(_err(ln, 'python',
                                   f'sys.exit() takes at most 1 argument, got {len(args)}',
                                   'Use: sys.exit(0) or sys.exit("error message")'))

        if re.match(r'\s*print\s+["\']', raw) and not re.match(r'\s*print\s*\(', raw):
            errors.append(_err(ln, 'python',
                               'print used as a statement — in Python 3 print is a function',
                               'Use: print("hello") with parentheses'))

        block_kws = ('def ', 'async def ', 'class ', 'if ', 'elif ', 'else',
                     'for ', 'while ', 'with ', 'try', 'except', 'finally')
        is_block = any(stripped.startswith(k) for k in block_kws)
        if is_block and stripped and not stripped.endswith(':') \
                and not stripped.endswith('\\') and not stripped.endswith('(') \
                and '#' not in stripped:
            if not re.search(r'[\\(\\[{]', stripped) or re.search(r'[\\)\\]}]\\s*$', stripped):
                errors.append(_err(ln, 'python',
                                   f'Missing colon at end of block statement',
                                   f'Add : at end: {stripped[:60]}:'))

    return _dedupe_errors(errors)
R_RESERVED_KEYWORDS = {
    'if', 'else', 'for', 'while', 'repeat', 'function', 'TRUE', 'FALSE', 'NULL',
    'Inf', 'NaN', 'NA', 'NA_integer_', 'NA_real_', 'NA_complex_', 'NA_character_',
}

def check_r(code):
    errors = []
    raw_lines = _lines(code)

    if len(code.encode('utf-8')) > MAX_PAYLOAD_BYTES:
        errors.append(_err(1, 'r',
                           f'Code exceeds {MAX_PAYLOAD_BYTES // 1024} KB limit',
                           'Reduce code size or split into multiple files'))
        return errors

    code_no_comments = _strip_r_comments_and_strings(code)

    for i, raw in enumerate(raw_lines):
        ln = i + 1
        stripped = raw.strip()
        if not stripped:
            continue

        clean = re.sub(r'"[^"]*"', '""', re.sub(r"'[^']*'", "''", stripped))

        for kw in R_RESERVED_KEYWORDS:
            if re.search(rf'\b{kw}\b\s*(<-|=)', clean):
                errors.append(_err(ln, 'r',
                                   f'Reserved keyword "{kw}" cannot be used as a variable name',
                                   f'Rename variable: use a different name instead of {kw}'))
                break

        if re.search(r'<\s+-\s*$|<\s+-', clean):
            errors.append(_err(ln, 'r',
                               'Assignment operator typo — space inside <-',
                               'Use: x <- 5 (no space between < and -)'))
        if re.search(r'->\s*$', stripped):
            errors.append(_err(ln, 'r',
                               'Dangling right-assignment -> at end of line',
                               'Complete: x -> value'))
        if re.search(r'(?<![!<>=])=(?!=)', clean) and not re.search(r'=\s*$', clean):
            if not re.search(r'==|<=|>=|!=', clean):
                errors.append(_err(ln, 'r',
                                   'Standalone == used as assignment — R uses <- for assignment',
                                   'Use: x <- 5 not x == 5'))
        if re.search(r'[+\-*/%^]\s*[+\-*/%^]', clean):
            errors.append(_err(ln, 'r',
                               'Consecutive operators',
                               'Check operator sequence: x + * y -> x * y'))
        if '&&&' in clean or '|||' in clean:
            errors.append(_err(ln, 'r',
                               'Triple &&& or ||| operator — invalid',
                               'Use && or || for logical operators'))
        if re.search(r'%%\s*$|%%\s*[,)\]}]', clean):
            errors.append(_err(ln, 'r',
                               'Dangling %% modulo operator',
                               'Complete: x %% y'))
        if re.search(r'1:\s*$', stripped):
            errors.append(_err(ln, 'r',
                               'Incomplete sequence 1: — missing end value',
                               'Use: 1:10'))

        if re.search(r'\b\d+[a-zA-Z_]\w*', clean):
            if not re.search(r'\b\d+[eE][+-]?\d+\b', clean) and \
               not re.search(r'\b0[xX][0-9A-Fa-f]+\b', clean) and \
               not re.search(r'\b\d+[Ll]\b', clean):
                errors.append(_err(ln, 'r',
                                   f'Identifier starting with digit — invalid R identifier',
                                   'Start identifiers with a letter or dot: var1 not 1var'))
        if re.search(r'"\s*"', clean):
            errors.append(_err(ln, 'r',
                               'Adjacent string literals — missing comma or concatenation',
                               'Use: paste("a", "b") or c("a", "b")'))
        if re.search(r'\\[q]', clean):
            errors.append(_err(ln, 'r',
                               'Unrecognized string escape \\q',
                               "Valid escapes: \\n, \\t, \\\\, ', \", \\'"))

        if re.search(r'%>%\s*$|\|\>\s*$', stripped):
            errors.append(_err(ln, 'r',
                               'Trailing pipe %>% or |-> with no right-hand expression',
                               'Complete: x %>% f(y)'))

        if re.search(r'\$\s*$|\$\s*[,)\]}]', clean):
            errors.append(_err(ln, 'r',
                               'Incomplete $ extraction — df$ with no column name',
                               'Use: df$column_name'))
        if re.search(r'\[\s*\]', clean):
            errors.append(_err(ln, 'r',
                               'Empty [[ ]] indexing',
                               'Use: df[[1]] or df[["col"]]'))

        # mean() with multiple scalars
        if re.search(r'\bmean\s*\(\s*\d+\s*,', clean):
            errors.append(_err(ln, 'r',
                               'mean() takes a single vector, not comma-separated scalars',
                               'Use: mean(c(1, 2, 3)) or mean(my_vector)'))

        # sum() on strings
        if re.search(r'\bsum\s*\(\s*"', clean):
            errors.append(_err(ln, 'r',
                               'sum() called on string(s) — sum() requires a numeric vector',
                               'Use: sum(c(1, 2, 3)) or sum(numeric_column)'))

        # length() on scalar
        if re.search(r'\blength\s*\(\s*\d+\s*\)', clean):
            errors.append(_err(ln, 'r',
                               'length(scalar) always returns 1 — use nchar() for string length',
                               'Use nchar("string") for character count or length(vector) for vector length',
                               'warning'))

        # Empty c()
        if re.search(r'\bc\s*\(\s*\)', clean):
            errors.append(_err(ln, 'r',
                               'c() called with no arguments',
                               'Provide at least one argument: c(x)'))

        # Empty print()
        if re.search(r'\bprint\s*\(\s*\)', clean):
            errors.append(_err(ln, 'r',
                               'print() called with no arguments',
                               'Provide at least one argument: print(x)'))
        open_paren = clean.count('(')
        close_paren = clean.count(')')
        open_bracket = clean.count('[')
        close_bracket = clean.count(']')
        open_brace = clean.count('{')
        close_brace = clean.count('}')
        if open_paren != close_paren:
            errors.append(_err(ln, 'r',
                               f'Unmatched parentheses — {open_paren} opening, {close_paren} closing',
                               'Balance all parentheses'))
        if open_bracket != close_bracket:
            errors.append(_err(ln, 'r',
                               f'Unmatched brackets — {open_bracket} opening, {close_bracket} closing',
                               'Balance all brackets'))
        if open_brace != close_brace:
            errors.append(_err(ln, 'r',
                               f'Unmatched braces — {open_brace} opening, {close_brace} closing',
                               'Balance all braces'))

        if re.search(r'~\s*[+*/]', clean):
            errors.append(_err(ln, 'r',
                               'Invalid formula operator — ~ + * not valid',
                               'Use: y ~ x + z for formula terms'))
        if re.search(r'~\s*$', stripped):
            errors.append(_err(ln, 'r',
                               'Dangling formula operator ~',
                               'Complete: y ~ x'))
        if re.match(r'^\s*else\s*$', stripped):
            errors.append(_err(ln, 'r',
                               'Top-level else on new line outside braces',
                               'Use: if (cond) { ... } else { ... }'))
        if re.search(r'\bbreak\s*\(', clean):
            errors.append(_err(ln, 'r',
                               'break() called as function — break is not a function',
                               'Use: break (no parentheses)'))
        if re.search(r'\bnext\s*\(', clean):
            errors.append(_err(ln, 'r',
                               'next() called as function — next is not a function',
                               'Use: next (no parentheses)'))
        if re.search(r'\bbreak\b', clean) and not re.search(r'\b(for|while|repeat)\b', code_no_comments[:len(raw)]):
            errors.append(_err(ln, 'r',
                               'break outside loop — can only be used in for/while/repeat',
                               'Place break inside a loop'))
        if re.search(r'\bnext\b', clean) and not re.search(r'\b(for|while|repeat)\b', code_no_comments[:len(raw)]):
            errors.append(_err(ln, 'r',
                               'next outside loop — can only be used in for/while/repeat',
                               'Place next inside a loop'))
        if re.match(r'\s*return\s*\(', clean):
            errors.append(_err(ln, 'r',
                               'return() outside function — can only be used in function',
                               'Wrap in function: my_fun <- function() { return(x) }'))
        if re.search(r'\bfunction\s*\(\s*\)\s*$', clean):
            errors.append(_err(ln, 'r',
                               'function(...) missing a body',
                               'Use: function(x) { x + 1 }'))
        if re.search(r'=\s*,\s*', clean) or re.search(r'=\s*\)', clean):
            errors.append(_err(ln, 'r',
                               'Empty default/named argument value',
                               'Provide a value: f(x = 1) not f(x = )'))

    return _dedupe_errors(errors)
def run_checks(language, code):
    """Return list of error dicts for the given language/code."""
    lang = language.lower().strip()
    if lang == 'sql':
        return check_sql(code)
    if lang in ('python', 'py'):
        return check_python(code)
    if lang == 'r':
        return check_r(code)
    return [{'type': 'warning', 'line': 1, 'language': lang,
             'message': f'No deep checker available for language: {language}',
             'fix': 'Supported: sql, python, r'}]
