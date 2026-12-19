import re
import sys
from pathlib import Path

ALLOWED_EXTRA_FILES: set[str] = set()

# Ожидаемый путь внутри PR: reports/<Фамилия>/Lab_<Номер>/...
LAB_DIR_RE = re.compile(r"^reports/[^/]+/Lab_\d+$")


def main() -> int:
    changed_files = [line.strip() for line in sys.stdin if line.strip()]
    if not changed_files:
        print("не соответствует требованиям")
        return 1

    lab_roots = set()
    foreign_files = []

    for f in changed_files:
        parts = Path(f).parts
        if len(parts) < 4 or parts[0] != "reports":
            foreign_files.append(f)
            continue
        lab_roots.add(Path(*parts[:3]))

    errors = []

    if foreign_files:
        errors.extend(foreign_files)

    for root in sorted(lab_roots):
        if not LAB_DIR_RE.match(root.as_posix()):
            errors.append(str(root))
            continue

        lab_name = root.name
        num_match = re.search(r"(\d+)$", lab_name)
        lab_num = num_match.group(1) if num_match else ""

        expected_pdf = root / "rep" / f"lab{lab_num}.pdf"
        expected_py = root / "src" / f"lab{lab_num}.py"

        if not expected_pdf.is_file():
            errors.append(f"missing: {expected_pdf}")
        if not expected_py.is_file():
            errors.append(f"missing: {expected_py}")

        for p in root.rglob("*"):
            if p.is_dir():
                continue
            if p.name in ALLOWED_EXTRA_FILES:
                continue
            if p not in {expected_pdf, expected_py}:
                errors.append(f"extra: {p}")

    if errors:
        print("не соответствует требованиям")
        for err in errors:
            print(f" - {err}")
        return 1

    print("Структура и состав файлов корректны.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
