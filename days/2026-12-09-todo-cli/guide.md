<div class="cover" markdown="1">

# Todo CLI yozamiz

**Python 3 · argparse · JSON**

Sana: 2026-12-09 · Daraja: boshlang'ich → o'rta · O'qish vaqti: ~35 daqiqa

</div>

## 1. Kirish

Har kuni biror narsani eslab qolish kerak. Brauzer yoki telefon ilovasi o'rniga terminalda ishlaydigan o'z vazifalar ro'yxatingizni yozamiz. Bu orqali CLI dasturlar qanday tuzilishini, ma'lumotni faylda saqlashni va testlashni o'rganasiz.

## 2. Nazariya

**CLI** — buyruq satridan ishlaydigan dastur: `todo add "matn"`. Bu yerda `add` — *subbuyruq*, `"matn"` — *argument*.

**argparse** — standart kutubxona, argumentlarni o'qiydi, `--help` ni o'zi yaratadi va noto'g'ri kiritishda xabar beradi.

**JSON** — matn ko'rinishidagi ma'lumot formati. Python ro'yxati va lug'atlari `json.dumps` / `json.loads` bilan unga aylanadi. Bizning vazifa shunday: `{"id": 1, "text": "Git", "done": false}`.

**Exit code** — dastur tugagach qaytaradigan son. `0` — hammasi joyida, boshqasi — xato. Skriptlar shu orqali natijani biladi.

**Dizayn qoidasi:** mantiqni (qo'shish, o'chirish) fayl va ekrandan alohida funksiyalarga ajrating. Shunda ularni faylsiz test qilish mumkin.

## 3. Bosqichma-bosqich amaliyot

### 1-qadam: saqlash va o'qish

```python
import json
from pathlib import Path

def load(path):
    p = Path(path)
    if not p.exists():
        return []
    return json.loads(p.read_text(encoding="utf-8"))

def save(path, tasks):
    Path(path).write_text(
        json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf-8")
```

Fayl yo'q bo'lsa — bo'sh ro'yxat. `ensure_ascii=False` — `oʻ`, `gʻ` harflari `ʻ` ko'rinishiga aylanib ketmasligi uchun.

### 2-qadam: qo'shish

```python
def add_task(tasks, text):
    text = text.strip()
    if not text:
        raise ValueError("Vazifa matni bo'sh bo'lishi mumkin emas")
    new_id = max((t["id"] for t in tasks), default=0) + 1
    task = {"id": new_id, "text": text, "done": False}
    tasks.append(task)
    return task
```

`id` = eng katta id + 1. `len(tasks)+1` ishlatmaymiz: o'chirishdan keyin id takrorlanib qoladi.

### 3-qadam: topish, bajarish, o'chirish

```python
def _find(tasks, task_id):
    for t in tasks:
        if t["id"] == task_id:
            return t
    raise KeyError(f"{task_id}-raqamli vazifa topilmadi")

def mark_done(tasks, task_id):
    task = _find(tasks, task_id)
    task["done"] = True
    return task

def remove_task(tasks, task_id):
    task = _find(tasks, task_id)
    tasks.remove(task)
    return task
```

### 4-qadam: chiroyli chiqarish

```python
def format_tasks(tasks, only_open=False):
    rows = [t for t in tasks if not (only_open and t["done"])]
    if not rows:
        return "Vazifalar yo'q."
    return "\n".join(
        f"{t['id']:>3}. [{'x' if t['done'] else ' '}] {t['text']}" for t in rows)
```

### 5-qadam: argparse

```python
import argparse

def build_parser():
    parser = argparse.ArgumentParser(description="Oddiy todo CLI")
    parser.add_argument("--file", default=str(Path.home() / ".todo.json"))
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("add").add_argument("text")
    sub.add_parser("list").add_argument("--open", action="store_true")
    sub.add_parser("done").add_argument("id", type=int)
    sub.add_parser("remove").add_argument("id", type=int)
    return parser
```

`type=int` matnni songa aylantiradi, `store_true` — bayroq (`--open` yozilsa `True`).

### 6-qadam: main

```python
def main(argv=None):
    args = build_parser().parse_args(argv)
    tasks = load(args.file)
    try:
        if args.cmd == "add":
            print("Qo'shildi:", add_task(tasks, args.text)["text"])
        elif args.cmd == "list":
            print(format_tasks(tasks, args.open)); return 0
        # done va remove xuddi shunday
    except (KeyError, ValueError) as e:
        print(f"Xato: {e.args[0]}", file=sys.stderr)
        return 1
    save(args.file, tasks)
    return 0
```

`argv=None` — testda `main(["add", "x"])` deb chaqirish imkonini beradi. Xatoda faylni saqlamaymiz.

### 7-qadam: test

```python
def test_id_not_reused_after_remove():
    tasks = []
    todo.add_task(tasks, "a")
    todo.add_task(tasks, "b")
    todo.remove_task(tasks, 1)
    assert todo.add_task(tasks, "c")["id"] == 3
```

Ishga tushirish: `python3 -m pytest -q`. Fayl bilan ishlovchi testlarda pytest'ning `tmp_path` vaqtinchalik papkasidan foydalaning.

## 4. Ko'p uchraydigan xatolar

| Xato | Sabab / yechim |
|------|----------------|
| `ʻ` ko'rinishidagi harflar | `ensure_ascii=False` va `encoding="utf-8"` unutilgan |
| `id` takrorlanadi | `len(tasks)+1` ishlatilgan; `max(...)+1` ishlating |
| `id` matn bo'lib qoladi | `type=int` yozilmagan |
| Testda haqiqiy `~/.todo.json` buziladi | Testda `--file` bilan `tmp_path` bering |
| Xato bo'lsa ham exit code 0 | `main` dan `return 1` qaytaring |

## 5. Mashqlar

1. **(Oson)** `clear` buyrug'i qo'shing: bajarilgan vazifalarning hammasini o'chirsin.
2. **(O'rta)** `edit ID "yangi matn"` buyrug'ini qo'shing va test yozing.
3. **(Qiyin)** Har bir vazifaga `due` (muddat, `YYYY-MM-DD`) maydonini qo'shing; `list --overdue` muddati o'tganlarni ko'rsatsin (`datetime.date` ishlating).

## 6. Xulosa va manbalar

Siz subbuyruqli CLI yozdingiz, ma'lumotni JSON'da saqladingiz va mantiqni test bilan qopladingiz. Manbalar: Python hujjatlari — `argparse`, `json`, `pathlib` (docs.python.org); pytest hujjatlari — `tmp_path` (docs.pytest.org).
