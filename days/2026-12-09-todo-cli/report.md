# 2026-12-09 — Todo CLI (argparse + JSON)

## Bugun nima qilindi
Navbat 2-yo'nalishda (kichik amaliy loyiha) edi. Bir kunda tugatsa bo'ladigan va kundalik hayotda foydali narsa sifatida terminal vazifalar menejerini tanladim. Dastur `add`, `list`, `done`, `remove` buyruqlarini qo'llaydi va ma'lumotni JSON faylda saqlaydi. Mantiq (sof funksiyalar) va CLI qatlami ajratildi, shuning uchun test qilish oson.

## Nima uchun bu muhim
`argparse` bilan subbuyruqlar, fayl bilan ishlash va xatolarni to'g'ri qaytarish (exit code) deyarli har bir CLI/skript uchun kerak.

## Asosiy tushunchalar
- `argparse` subparser'lari
- JSON saqlash, `ensure_ascii=False` (o'zbekcha harflar uchun)
- Sof funksiyalar va I/O ni ajratish
- Exit code (0 — muvaffaqiyat, 1 — xato)
- `tmp_path` bilan pytest testlari

## Natija
- Fayllar: `src/todo.py`, `tests/test_todo.py`, `README.md`, `guide.md`, `guide.pdf`
- Testlar: 8/8 o'tdi

## Ertaga
3-yo'nalish: texnologiya darsi (masalan, Git yoki SQL asoslari).
