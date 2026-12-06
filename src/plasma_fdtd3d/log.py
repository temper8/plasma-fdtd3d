"""Настройка логирования: консоль и опциональный файл в папке запуска."""

import logging

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
LOG_DATE_FORMAT = "%H:%M:%S"


def setup_logging(level="INFO", log_file=None):
    """Настраивает корневой логгер.

    :param level: уровень логирования (``"DEBUG"``, ``"INFO"``, ``"WARNING"``,
                  ``"ERROR"``); неизвестное значение → ``ValueError``.
    :param log_file: путь к файлу лога или ``None`` (только консоль).
    :returns: корневой логгер.

    Повторный вызов удаляет ранее установленные обработчики.
    """
    level_name = str(level).upper()
    level_value = logging.getLevelNamesMapping().get(level_name)
    if level_value is None:
        raise ValueError(f"Неизвестный уровень логирования: {level!r}")

    root = logging.getLogger()
    root.setLevel(level_value)
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()

    # Приглушаем болтливые сторонние логгеры
    for name in ("numba_cuda_mlir", "matplotlib", "PIL"):
        logging.getLogger(name).setLevel(logging.WARNING)

    formatter = logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT)

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    root.addHandler(console)

    if log_file:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

    return root
