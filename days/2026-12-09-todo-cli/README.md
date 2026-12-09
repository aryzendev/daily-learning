# Todo CLI

Terminalda ishlaydigan vazifalar menejeri (argparse + JSON).

```bash
python3 src/todo.py --file /tmp/t.json add "Python o'rganish"
python3 src/todo.py --file /tmp/t.json list
python3 src/todo.py --file /tmp/t.json done 1
python3 src/todo.py --file /tmp/t.json list --open
python3 src/todo.py --file /tmp/t.json remove 1
```

`--file` berilmasa `~/.todo.json` ishlatiladi.

## Testlar

```bash
pip install pytest
python3 -m pytest -q
```
