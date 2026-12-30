import pytest

from research_agent.calculator import CalculatorError, calculate, calculator, format_number


@pytest.mark.parametrize(
    "expression,expected",
    [
        ("2+3", 5),
        ("10-4", 6),
        ("6*7", 42),
        ("20/8", 2.5),
        ("20//8", 2),
        ("20%6", 2),
        ("2**10", 1024),
        ("(2+3)*4", 20),
        ("-5+3", -2),
        ("18/100*2450", 441),
        ("sqrt(144)", 12),
        ("abs(-9)", 9),
        ("max(3, 9, 4)", 9),
        ("min(3, 9, 4)", 3),
        ("floor(3.7)", 3),
        ("ceil(3.2)", 4),
    ],
)
def test_calculate_valid_expressions(expression, expected):
    assert calculate(expression) == expected


def test_calculate_constants():
    assert calculate("pi") == pytest.approx(3.14159, abs=1e-4)
    assert calculate("e") == pytest.approx(2.71828, abs=1e-4)


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('echo hi')",
        "open('/etc/passwd').read()",
        "().__class__.__bases__",
        "[x for x in range(10)]",
        "lambda x: x",
        "unknown_name + 1",
        "eval('1+1')",
        "1; 2",
        "'string'",
        "True",
        "{'a': 1}",
    ],
)
def test_calculate_rejects_code_and_unknown_names(expression):
    with pytest.raises(CalculatorError):
        calculate(expression)


def test_calculate_rejects_division_by_zero():
    with pytest.raises(CalculatorError, match="zero"):
        calculate("1/0")


def test_calculate_rejects_huge_exponent():
    with pytest.raises(CalculatorError):
        calculate("10**100000")


def test_calculate_rejects_empty_and_broken():
    with pytest.raises(CalculatorError):
        calculate("")
    with pytest.raises(CalculatorError):
        calculate("2 +* 3")


def test_calculator_tool_formats_result():
    assert calculator.invoke({"expression": "6*7"}) == "6*7 = 42"


def test_calculator_tool_reports_error_instead_of_raising():
    output = calculator.invoke({"expression": "1/0"})
    assert output.startswith("Calculator error:")


def test_format_number_trims_whole_floats():
    assert format_number(441.0) == "441"
    assert format_number(2.5) == "2.5"
