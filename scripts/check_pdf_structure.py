import re
import sys
from pathlib import Path

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

# Базовые разделы «Структуры отчёта» (можно адаптировать под конкретную лабу)
REQUIRED_SECTIONS = [
    ("условие", [r"условие\s+лабораторн", r"постановка\s+задач", r"вариант\s+задан"]),
    ("описание метода", [r"описание\s+метод", r"описание\s+изменен"]),
    ("код программы", [r"код\s+программ", r"листинг"]),
    ("результаты", [r"результат\w*\s+тестирован", r"результат\w*\s+обучен", r"результат\w*\s+работ", r"таблиц\w*\s+результат"]),
    ("графики", [r"график\w*", r"визуализац\w*", r"блок\s+визуализац"]),
    ("режим функционирования", [r"режим\s+функционирован"]),
    ("рукописные расчёты", [r"рукописн\w*\s+расчёт", r"скан", r"фото.*лист"]),
    ("вывод", [r"\bвывод\b", r"заключен"]),
]


def extract_pdf_text(pdf_path: Path) -> str:
    if PdfReader is not None:
        reader = PdfReader(str(pdf_path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    raise RuntimeError("Не установлен pypdf")


def normalize(text: str) -> str:
    text = text.lower().replace("ё", "е")
    text = re.sub(r"\s+", " ", text)
    return text


def main() -> int:
    changed_files = [line.strip() for line in sys.stdin if line.strip()]
    pdfs = [Path(f) for f in changed_files if f.lower().endswith(".pdf") and Path(f).is_file()]

    if not pdfs:
        print("PDF-файл для проверки структуры отчёта не найден.")
        return 1

    failed = False

    for pdf in pdfs:
        try:
            raw_text = extract_pdf_text(pdf)
        except Exception as exc:
            print(f"{pdf}: не удалось прочитать PDF ({exc})")
            failed = True
            continue

        norm = normalize(raw_text)
        missing = []

        for title, patterns in REQUIRED_SECTIONS:
            if not any(re.search(pat, norm) for pat in patterns):
                missing.append(title)

        if missing:
            failed = True
            print(f"{pdf}: не соответствует структуре отчёта. Не найдены разделы: {', '.join(missing)}")
        else:
            print(f"{pdf}: структура отчёта пройдена.")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
