"""Stack asosidagi arifmetik kalkulyator.

Uch bosqich:
1. tokenize  - matnni bo'laklarga (token) ajratadi
2. to_rpn    - Shunting-yard algoritmi: infiks -> postfiks (RPN)
3. eval_rpn  - stack yordamida postfiks ifodani hisoblaydi
"""
import sys

# operator: (ustuvorlik, o'ngdan-chapga assotsiativlikmi?)
OPS = {
    "+": (1, False),
    "-": (1, False),
    "*": (2, False),
    "/": (2, False),
    "^": (4, True),
}
UNARY_MINUS = "neg"  # unar minus ichki belgisi
UNARY_PREC = 3       # ^ dan past, * dan yuqori: -2^2 == -(2^2), -2*3 == (-2)*3


class CalcError(Exception):
    """Ifodada xato bo'lganda ko'tariladi."""


def tokenize(text):
    """'3 + 4.5*(2-1)' -> [3.0, '+', 4.5, '*', '(', 2.0, '-', 1.0, ')']"""
    tokens = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch.isspace():
            i += 1
        elif ch.isdigit() or ch == ".":
            j = i
            while j < len(text) and (text[j].isdigit() or text[j] == "."):
                j += 1
            try:
                tokens.append(float(text[i:j]))
            except ValueError:
                raise CalcError(f"noto'g'ri son: {text[i:j]!r}")
            i = j
        elif ch in OPS or ch in "()":
            tokens.append(ch)
            i += 1
        else:
            raise CalcError(f"noma'lum belgi: {ch!r}")
    return tokens


def to_rpn(tokens):
    """Shunting-yard: infiks tokenlarni postfiks (RPN) ro'yxatga aylantiradi."""
    output, stack = [], []
    prev = None  # oldingi token: unar minusni aniqlash uchun
    for tok in tokens:
        if isinstance(tok, float):
            output.append(tok)
        elif tok == "(":
            stack.append(tok)
        elif tok == ")":
            while stack and stack[-1] != "(":
                output.append(stack.pop())
            if not stack:
                raise CalcError("ortiqcha ')' qavs")
            stack.pop()  # '(' ni olib tashlaymiz
        else:
            # '-' ifoda boshida yoki operator / '(' dan keyin bo'lsa - unar
            if tok == "-" and (prev is None or prev == "(" or prev in OPS or prev == UNARY_MINUS):
                stack.append(UNARY_MINUS)
                prev = UNARY_MINUS
                continue
            prec, right = OPS[tok]
            while stack and stack[-1] != "(":
                top = stack[-1]
                top_prec = UNARY_PREC if top == UNARY_MINUS else OPS[top][0]
                if top_prec > prec or (top_prec == prec and not right):
                    output.append(stack.pop())
                else:
                    break
            stack.append(tok)
        prev = tok
    while stack:
        top = stack.pop()
        if top == "(":
            raise CalcError("yopilmagan '(' qavs")
        output.append(top)
    return output


def eval_rpn(rpn):
    """Postfiks ifodani stack yordamida hisoblaydi."""
    stack = []
    for tok in rpn:
        if isinstance(tok, float):
            stack.append(tok)
        elif tok == UNARY_MINUS:
            if not stack:
                raise CalcError("unar minus uchun operand yo'q")
            stack.append(-stack.pop())
        else:
            if len(stack) < 2:
                raise CalcError(f"{tok!r} uchun operand yetarli emas")
            b, a = stack.pop(), stack.pop()  # tartibga e'tibor: avval b
            if tok == "+":
                stack.append(a + b)
            elif tok == "-":
                stack.append(a - b)
            elif tok == "*":
                stack.append(a * b)
            elif tok == "/":
                if b == 0:
                    raise CalcError("nolga bo'lish")
                stack.append(a / b)
            elif tok == "^":
                stack.append(a ** b)
    if len(stack) != 1:
        raise CalcError("ifoda noto'g'ri tuzilgan")
    return stack[0]


def calculate(text):
    """Matn ifodani hisoblaydi: calculate('2+3*4') == 14.0"""
    if not text.strip():
        raise CalcError("bo'sh ifoda")
    return eval_rpn(to_rpn(tokenize(text)))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print("Ishlatish: python calc.py \"2 + 3 * (4 - 1)\"")
        return 2
    try:
        result = calculate(" ".join(argv))
    except CalcError as e:
        print(f"Xato: {e}")
        return 1
    print(int(result) if result == int(result) else result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
