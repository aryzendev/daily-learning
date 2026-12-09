import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from calc import CalcError, calculate, main, to_rpn, tokenize  # noqa: E402


def test_tokenize():
    assert tokenize("3 + 4.5*(2-1)") == [3.0, "+", 4.5, "*", "(", 2.0, "-", 1.0, ")"]


def test_rpn_shape():
    assert to_rpn(tokenize("2+3*4")) == [2.0, 3.0, 4.0, "*", "+"]


@pytest.mark.parametrize("expr,expected", [
    ("2+3*4", 14),
    ("(2+3)*4", 20),
    ("10/4", 2.5),
    ("10-3-2", 5),          # chapdan o'ngga
    ("2^3^2", 512),         # o'ngdan chapga
    ("-2^2", -4),
    ("-(1+2)*3", -9),
    ("2*-3", -6),
    ("--5", 5),
    ("  1.5 + 1.5 ", 3),
])
def test_calculate(expr, expected):
    assert calculate(expr) == pytest.approx(expected)


@pytest.mark.parametrize("expr", ["", "2+", "(1+2", "1+2)", "1/0", "2 $ 3", "1..2+1", "* 3"])
def test_errors(expr):
    with pytest.raises(CalcError):
        calculate(expr)


def test_cli(capsys):
    assert main(["2", "+", "3", "*", "4"]) == 0
    assert capsys.readouterr().out.strip() == "14"
    assert main(["1/0"]) == 1
    assert "Xato" in capsys.readouterr().out
