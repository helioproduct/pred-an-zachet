"""Run every notebook cell with this interpreter and replace the notebook only on success."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "anomaly_detection.ipynb"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT.parent / "TASK")
    args = parser.parse_args()
    data = args.data.resolve()
    expected = json.loads((ROOT / "data_manifest.json").read_text(encoding="utf-8"))
    actual = {p.relative_to(data).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(data.glob("*/*.csv"))}
    if actual != expected:
        mismatches = [name for name in sorted(actual.keys() | expected.keys())
                      if actual.get(name) != expected.get(name)]
        parser.error(f"Проверьте путь к данным или содержимое файлов: {data}. Отличия: {mismatches}")
    print(f"Проверены контрольные суммы {len(actual)} файлов.", flush=True)

    book = nbformat.read(NOTEBOOK, as_version=4)
    cells = [cell for cell in book.cells if cell.cell_type == "code"]
    for cell in cells:
        cell.outputs = []
        cell.execution_count = None
        cell.metadata.pop("execution", None)
    with tempfile.TemporaryDirectory() as temp:
        spec = Path(temp) / "kernels" / "pump-study"
        spec.mkdir(parents=True)
        (spec / "kernel.json").write_text(json.dumps({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "Pump study", "language": "python"}), encoding="utf-8")
        os.environ.update(JUPYTER_PATH=temp, PUMP_DATA_DIR=str(data), PYTHONHASHSEED="42",
                          OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
                          VECLIB_MAXIMUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
        client = NotebookClient(book, kernel_name="pump-study", timeout=600, record_timing=False,
                                resources={"metadata": {"path": str(ROOT)}})
        client.execute()
    if any(cell.execution_count is None or any(out.output_type == "error" for out in cell.outputs)
           for cell in cells):
        raise RuntimeError("Выполнение ячеек не завершено.")
    nbformat.validate(book)
    with tempfile.NamedTemporaryFile(dir=ROOT, delete=False, suffix=".ipynb", mode="w",
                                     encoding="utf-8") as tmp:
        nbformat.write(book, tmp)
    Path(tmp.name).replace(NOTEBOOK)
    print(f"Выполнено ячеек кода: {len(cells)}. Ноутбук сохранён.")


if __name__ == "__main__":
    main()
