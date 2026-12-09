"""Oddiy vazifalar (todo) CLI: argparse + JSON fayl.

Buyruqlar: add, list, done, remove.
Ma'lumotlar JSON faylda saqlanadi (standart: ~/.todo.json, --file bilan o'zgartiriladi).
"""
import argparse
import json
import sys
from pathlib import Path


def load(path):
    """Fayldan vazifalar ro'yxatini o'qiydi. Fayl yo'q bo'lsa - bo'sh ro'yxat."""
    p = Path(path)
    if not p.exists():
        return []
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        raise SystemExit(f"Xato: {p} buzilgan JSON fayl")


def save(path, tasks):
    """Ro'yxatni JSON ko'rinishida yozadi (o'zbekcha harflar saqlanadi)."""
    Path(path).write_text(
        json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def add_task(tasks, text):
    """Yangi vazifa qo'shadi; id = mavjud eng katta id + 1."""
    text = text.strip()
    if not text:
        raise ValueError("Vazifa matni bo'sh bo'lishi mumkin emas")
    new_id = max((t["id"] for t in tasks), default=0) + 1
    task = {"id": new_id, "text": text, "done": False}
    tasks.append(task)
    return task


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


def format_tasks(tasks, only_open=False):
    """Vazifalarni chiroyli matn ko'rinishiga keltiradi."""
    rows = [t for t in tasks if not (only_open and t["done"])]
    if not rows:
        return "Vazifalar yo'q."
    return "\n".join(
        f"{t['id']:>3}. [{'x' if t['done'] else ' '}] {t['text']}" for t in rows
    )


def build_parser():
    parser = argparse.ArgumentParser(description="Oddiy todo CLI")
    parser.add_argument("--file", default=str(Path.home() / ".todo.json"))
    sub = parser.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add", help="vazifa qo'shish")
    a.add_argument("text")
    l = sub.add_parser("list", help="ro'yxatni ko'rish")
    l.add_argument("--open", action="store_true", help="faqat bajarilmaganlar")
    d = sub.add_parser("done", help="bajarildi deb belgilash")
    d.add_argument("id", type=int)
    r = sub.add_parser("remove", help="o'chirish")
    r.add_argument("id", type=int)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    tasks = load(args.file)
    try:
        if args.cmd == "add":
            t = add_task(tasks, args.text)
            print(f"Qo'shildi: {t['id']}. {t['text']}")
        elif args.cmd == "list":
            print(format_tasks(tasks, args.open))
            return 0
        elif args.cmd == "done":
            t = mark_done(tasks, args.id)
            print(f"Bajarildi: {t['id']}. {t['text']}")
        elif args.cmd == "remove":
            t = remove_task(tasks, args.id)
            print(f"O'chirildi: {t['id']}. {t['text']}")
    except (KeyError, ValueError) as e:
        print(f"Xato: {e.args[0]}", file=sys.stderr)
        return 1
    save(args.file, tasks)
    return 0


if __name__ == "__main__":
    sys.exit(main())
