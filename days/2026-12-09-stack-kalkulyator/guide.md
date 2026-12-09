<div class="cover" markdown="1">

# Stack yordamida kalkulyator yasash

**Shunting-yard algoritmi bilan noldan**

Sana: 2026-12-09 · Daraja: boshlang'ich · O'qish vaqti: ~40 daqiqa

</div>

## 1. Kirish

Kompyuter `2 + 3 * 4` ifodasini matn sifatida ko'radi. Uni to'g'ri hisoblash uchun nima qilish kerak? Agar chapdan o'ngga ketma-ket hisoblasak, `(2+3)*4 = 20` chiqadi, lekin to'g'ri javob `14`, chunki `*` ustuvorroq. Bugun shu muammoni **stack** ma'lumotlar tuzilmasi bilan hal qilamiz va o'zimizning kalkulyatorimizni yozamiz.

## 2. Nazariya

### Stack nima?
Stack — "oxirgi kirgan, birinchi chiqadi" (LIFO) tuzilma, xuddi taxlangan likopchalar kabi. Python'da oddiy ro'yxat yetarli:

```python
s = []
s.append(1)   # push
s.append(2)
print(s.pop())  # 2  (oxirgi qo'shilgani)
```

### Infiks va postfiks
- **Infiks** — odamlar yozadigan shakl: `2 + 3 * 4`
- **Postfiks (RPN)** — operator operandlardan keyin: `2 3 4 * +`

Postfiksda qavs va ustuvorlik kerak emas: stack bilan chapdan o'ngga o'qib hisoblash mumkin.

| Postfiks token | Stack |
|---|---|
| 2 | [2] |
| 3 | [2, 3] |
| 4 | [2, 3, 4] |
| * | [2, 12] |
| + | [14] |

### Shunting-yard
Dijkstra algoritmi infiksni postfiksga o'tkazadi. Ikki tuzilma ishlatiladi: `output` (natija ro'yxati) va operatorlar stacki. Qoida:
1. Son → to'g'ridan-to'g'ri `output` ga.
2. Operator → stack tepasidagi ustuvorligi **katta yoki teng** (o'ngdan assotsiativ bo'lsa — faqat katta) operatorlarni `output` ga o'tkazib, keyin o'zini stackka qo'y.
3. `(` → stackka. `)` → `(` topilguncha stackdan `output` ga ko'chir.
4. Oxirida stackda qolganlarni `output` ga ko'chir.

## 3. Bosqichma-bosqich amaliyot

### 1-qadam: tokenlarga ajratish
Matnni sonlar va belgilarga bo'lamiz.

```python
OPS = {"+": (1, False), "-": (1, False), "*": (2, False),
       "/": (2, False), "^": (4, True)}   # (ustuvorlik, o'ngdan assotsiativmi)

def tokenize(text):
    tokens, i = [], 0
    while i < len(text):
        ch = text[i]
        if ch.isspace():
            i += 1
        elif ch.isdigit() or ch == ".":
            j = i
            while j < len(text) and (text[j].isdigit() or text[j] == "."):
                j += 1
            tokens.append(float(text[i:j]))   # "1..2" bo'lsa ValueError
            i = j
        elif ch in OPS or ch in "()":
            tokens.append(ch); i += 1
        else:
            raise CalcError(f"noma'lum belgi: {ch!r}")
    return tokens
```
Ichki `while` ko'p xonali va o'nli sonlarni (`12.5`) bitta token qiladi.

### 2-qadam: Shunting-yard
```python
def to_rpn(tokens):
    output, stack = [], []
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
            stack.pop()
        else:
            prec, right = OPS[tok]
            while stack and stack[-1] != "(":
                top_prec = OPS[stack[-1]][0]
                if top_prec > prec or (top_prec == prec and not right):
                    output.append(stack.pop())
                else:
                    break
            stack.append(tok)
    while stack:
        top = stack.pop()
        if top == "(":
            raise CalcError("yopilmagan '(' qavs")
        output.append(top)
    return output
```
`top_prec == prec and not right` sharti `10-3-2` ni `(10-3)-2` qiladi, `2^3^2` ni esa `2^(3^2)` qiladi.

### 3-qadam: RPN ni hisoblash
```python
def eval_rpn(rpn):
    stack = []
    for tok in rpn:
        if isinstance(tok, float):
            stack.append(tok)
        else:
            b, a = stack.pop(), stack.pop()   # avval b, keyin a!
            if tok == "+": stack.append(a + b)
            elif tok == "-": stack.append(a - b)
            elif tok == "*": stack.append(a * b)
            elif tok == "/": stack.append(a / b)
            elif tok == "^": stack.append(a ** b)
    return stack[0]
```
To'liq versiyada (`src/calc.py`) operand yetishmasligi va nolga bo'lish tekshiriladi.

### 4-qadam: unar minus
`-5` va `3 - 5` dagi `-` har xil ma'noga ega. Agar `-` ifoda boshida, `(` yoki boshqa operatordan keyin kelsa — u **unar**. Biz uni alohida `"neg"` belgisi qilib, ustuvorligini `*` dan yuqori, `^` dan past qilamiz (shuning uchun `-2^2 = -4`). `to_rpn` ichida oldingi tokenni (`prev`) eslab qolamiz.

### 5-qadam: birlashtirish
```python
def calculate(text):
    return eval_rpn(to_rpn(tokenize(text)))
```
Ishga tushirish: `python3 src/calc.py "2 + 3 * (4 - 1)"` → `11`.

## 4. Ko'p uchraydigan xatolar

- **`a` va `b` tartibini adashtirish.** `pop()` avval o'ng operandni qaytaradi. Aks holda `10 - 3` o'rniga `3 - 10` hisoblanadi.
- **`^` ni chapdan assotsiativ qilish.** `2^3^2` 64 chiqadi, to'g'risi 512.
- **Unar minusni binar deb o'ylash.** `-5` da stackda operand yetishmaydi → xato.
- **Qavslarni tekshirmaslik.** `(1+2` jimgina noto'g'ri natija beradi. Oxirida stackda `(` qolsa — xato.
- **Nolga bo'lish.** `ZeroDivisionError` o'rniga o'z xatongni ko'tar.

## 5. Mashqlar

1. **(Oson)** `%` (qoldiq) operatorini qo'sh. Ustuvorligi `*` bilan bir xil.
2. **(O'rta)** `calculate` ni `sqrt(16)` kabi bitta argumentli funksiyalarni qo'llaydigan qilib kengaytir (`sqrt`, `abs`).
3. **(Qiyin)** Kalkulyatorga o'zgaruvchilar qo'sh: `x = 5` va keyin `x * 2`. Interaktiv rejim (REPL) yoz.

## 6. Xulosa va qo'shimcha manbalar

Bugun stackning ikkita qo'llanilishini ko'rdik: operatorlarni saqlash (Shunting-yard) va natijani hisoblash (RPN). Xuddi shu g'oya haqiqiy parserlarda ishlatiladi.

Qo'shimcha: Wikipedia — "Shunting yard algorithm" va "Reverse Polish notation"; Python hujjatlari — "More on Lists" (ro'yxatni stack sifatida ishlatish).
