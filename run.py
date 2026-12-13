# Запуск из корня проекта, отдельное ядро для каждой работы

from pathlib import Path

import nbformat
from nbclient import NotebookClient

for path in sorted(Path("notebooks").glob("*.ipynb")):
    print(path, flush=True)
    book = nbformat.read(path, as_version=4)
    nbformat.validate(book)
    NotebookClient(book, timeout=300, kernel_name="python3").execute(
        cwd=str(path.parent)
    )
    nbformat.write(book, path)
