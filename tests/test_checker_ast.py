import unittest

from checker import check_python


class PythonAstSyntaxTests(unittest.TestCase):
    def test_reports_invalid_python_syntax_with_line_number(self):
        errors = check_python("value = 1\ndef broken(:\n    pass\n")
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["type"], "error")
        self.assertEqual(errors[0]["language"], "python")
        self.assertEqual(errors[0]["line"], 2)
        self.assertIn("syntax error", errors[0]["message"].lower())

    def test_accepts_valid_python_syntax(self):
        errors = check_python("def add(a, b):\n    return a + b\n\nresult = add(1, 2)\n")
        self.assertEqual(errors, [])

    def test_ast_error_short_circuits_regex_heuristics(self):
        errors = check_python("await 123\n")
        self.assertEqual(len(errors), 1)
        self.assertIn("syntax error", errors[0]["message"].lower())


if __name__ == "__main__":
    unittest.main()
