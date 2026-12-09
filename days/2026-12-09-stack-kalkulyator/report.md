# 2026-12-09 — Stack bilan arifmetik kalkulyator (Shunting-yard)

**Tanlov sababi:** bu birinchi kun, shuning uchun eng asosiy ma'lumotlar tuzilmalaridan biri — stack — bilan boshladim. Kalkulyator stackning real qo'llanilishini aniq ko'rsatadi.

## Bugun nima qilindi
Matn ifodani hisoblaydigan kalkulyator yozildi: `tokenize` (bo'laklarga ajratish), `to_rpn` (Shunting-yard algoritmi bilan postfiks shaklga o'tkazish) va `eval_rpn` (stack yordamida hisoblash). Operator ustuvorligi, chapdan/o'ngdan assotsiativlik (`2^3^2 = 512`), qavslar va unar minus (`-2^2 = -4`) qo'llab-quvvatlanadi. Xatolar (nolga bo'lish, qavs mos kelmasligi) tushunarli xabar bilan qaytariladi. CLI orqali ishga tushadi.

## Nima uchun bu muhim
Stack kompilyatorlarda, brauzerning "orqaga" tugmasida, funksiya chaqiruvlarida (call stack), qavslarni tekshirishda ishlatiladi. Shunting-yard — parserlarning asosiy g'oyasi.

## Asosiy tushunchalar
- Stack (LIFO) va uning operatsiyalari: push/pop
- Infiks va postfiks (RPN) yozuv
- Operator ustuvorligi va assotsiativlik
- Unar va binar minusni ajratish
- Maxsus xatolar (`CalcError`)

## Natija
- Fayllar: `src/calc.py`, `tests/test_calc.py`, `README.md`, `guide.md`, `guide.pdf`; umumiy `tools/build_pdf.py`
- Testlar: 21/21 o'tdi

## Ertaga
2-yo'nalish: kichik amaliy loyiha (masalan, CLI vazifalar ro'yxati — JSON saqlash bilan).
