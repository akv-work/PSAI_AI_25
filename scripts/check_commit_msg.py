import re
import sys
from pathlib import Path

# Примеры валидных форматов:
#   lab1: Иванов — отчёт и код
#   lab2: Петрова — правки после ревью
#   s2_lab1: Сидоров — отчёт и код
#   lab1: Иванов - правки после ревью (если разрешить обычный дефис)
COMMIT_RE = re.compile(
    r"^(?:s[12]_)?lab[1-5]:\s+[А-ЯЁA-Z][а-яёa-z-]+(?:\s+[А-ЯЁA-Z]\.[А-ЯЁA-Z]\.)?\s+[—–-]\s+(?:отчёт\s+и\s+код|правки\s+после\s+ревью|доработка)$"
)

# Служебные коммиты GitHub/merge, которые обычно пропускают в CI
IGNORED_PREFIXES = (
    "Merge ",
    "Revert ",
)


def main() -> int:
    msg = ""

    if len(sys.argv) > 1:
        arg = Path(sys.argv[1])
        if arg.is_file():
            msg = arg.read_text(encoding="utf-8")
        else:
            msg = " ".join(sys.argv[1:])
    else:
        msg = sys.stdin.read()

    # Берём первую строку (subject) без лишних пробелов
    subject = msg.strip().splitlines()[0].strip() if msg.strip() else ""

    if not subject:
        print("не соответствует требованиям")
        return 1

    if subject.startswith(IGNORED_PREFIXES):
        print("Служебный коммит пропущен.")
        return 0

    if not COMMIT_RE.match(subject):
        print("не соответствует требованиям")
        print(f"Получено: {subject}")
        print("Ожидается: lab<N>: <Фамилия> — отчёт и код  |  lab<N>: <Фамилия> — правки после ревью")
        return 1

    print("Формат коммита корректен.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
