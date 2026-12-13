"""Локальное состояние учебной работы и граница доступа к контролю."""
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import sqlite3
from uuid import uuid4

from src.didactic_media import preview_video, process_video, video_name  # публичный вход для UI
from src.didactic_tasks import TASKS, attempt_task, choice, freeze_answer, number, words
from src.self_check import check, usable_preliminary  # публичный вход для UI


DEFAULT_DB = Path(__file__).resolve().parents[1] / "data/results/didactic/attempts.sqlite3"
STORAGE_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS attempts (
    id TEXT PRIMARY KEY,
    parent_id TEXT REFERENCES attempts(id) ON DELETE CASCADE,
    owner TEXT NOT NULL,
    task_id TEXT NOT NULL,
    task_revision INTEGER NOT NULL,
    criterion_revision INTEGER NOT NULL,
    settings TEXT NOT NULL,
    frozen TEXT,
    verification TEXT,
    reflection TEXT
);
CREATE TABLE IF NOT EXISTS events (
    sequence INTEGER PRIMARY KEY,
    attempt_id TEXT NOT NULL REFERENCES attempts(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    at TEXT NOT NULL,
    detail TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS videos (
    sequence INTEGER PRIMARY KEY,
    id TEXT NOT NULL UNIQUE,
    attempt_id TEXT NOT NULL REFERENCES attempts(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    name TEXT NOT NULL,
    source TEXT NOT NULL,
    digest TEXT NOT NULL,
    settings TEXT NOT NULL,
    at TEXT NOT NULL,
    result TEXT NOT NULL,
    plot BLOB,
    track BLOB,
    UNIQUE (attempt_id, digest, settings)
);
CREATE INDEX IF NOT EXISTS video_digest ON videos(digest);
CREATE INDEX IF NOT EXISTS attempt_parent ON attempts(parent_id);
"""


def _now():
    return datetime.now(timezone.utc).isoformat()


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


def _control_open(attempt):
    task = attempt_task(attempt)
    return attempt["frozen"] is not None and (not task.independent_check or attempt["verification"] is not None)


def _facts(raw, source, task):
    facts = {key: raw.get(key) is True for key in (
        "timing_verified", "setup_verified", "new_trial", "blind_control",
    )}
    facts["provenance"] = "demo" if source == "synthetic" else choice(
        raw.get("provenance", "own"), ("own", "provided"), "Происхождение записи",
    )
    for key in ("condition", "uncertainty_basis"):
        facts[key] = words(raw.get(key, ""), key, optional=True)
    for key, label in (
        ("drop_height_m", "Измеренная высота сброса"), ("drop_height_unc_m", "Неопределённость высоты сброса"),
        ("angle_deg", "Начальное отклонение"), ("extra_uncertainty", "Дополнительная неопределённость"),
    ):
        facts[key] = number(raw.get(key), label, optional=True, positive=key == "drop_height_m")
    if task.rule == "surface_loss":
        facts["surface"] = words(raw.get("surface", ""), "Покрытие", optional=True)
    if task.model == "spring":
        facts["max_extension_m"] = number(raw.get("max_extension_m"), "Максимальное удлинение пружины",
                                          optional=True, positive=True)
    if task.rule == "adjustment":
        facts["setting_value"] = number(raw.get("setting_value"), "Фактическая настройка",
                                        optional=True, positive=True)
        if task.id == "D07" and facts["setting_value"] is not None and facts["setting_value"] >= 90:
            raise ValueError("Фактический угол должен быть меньше 90°.")
    if task.id == "D10":
        temperature = raw.get("temperature_c")
        if temperature is not None and (type(temperature) not in (int, float) or not isfinite(temperature)):
            raise ValueError("Укажите конечную температуру жидкости в градусах Цельсия.")
        facts["temperature_c"] = temperature
    return facts


def _task_settings(task, settings):
    saved = {
        "tolerance_s": number(settings.get("tolerance_s"), "Допуск", optional=True, positive=True)
        if task.rule == "duration_series" else task.tolerance,
        "coverage_factor": number(settings.get("coverage_factor"), "Коэффициент охвата",
                                  optional=True, positive=True),
        "coverage_basis": words(settings.get("coverage_basis", ""), "Основание охвата", optional=True),
    }
    if task.rule == "bounce_height_target":
        saved["height_tolerance_m"] = number(settings.get("height_tolerance_m"), "Допуск высоты отскока",
                                             optional=True, positive=True)
        saved["safe_drop_height_m"] = number(settings.get("safe_drop_height_m"),
                                             "Безопасная высота сброса", positive=True)
        saved["safety_basis"] = words(settings.get("safety_basis"), "Основание безопасной высоты сброса")
    if task.model == "spring":
        for key, label in (
            ("spring_mass_kg", "Масса пружины"), ("spring_mass_unc_kg", "Неопределённость массы пружины"),
            ("safe_mass_kg", "Допустимая подвешенная масса"), ("safe_travel_m", "Допустимое удлинение"),
        ):
            optional = key == "spring_mass_unc_kg"
            saved[key] = number(settings.get(key), label, optional=optional, positive=not optional)
        saved["safety_basis"] = words(settings.get("safety_basis"), "Основание безопасного рабочего диапазона")
    if task.rule == "spring_ratio":
        factor = number(settings.get("period_factor", task.target), "Коэффициент увеличения периода", positive=True)
        if factor <= 1:
            raise ValueError("Коэффициент увеличения периода должен быть больше единицы.")
        saved["period_factor"] = factor
        saved["ratio_tolerance"] = number(settings.get("ratio_tolerance"), "Допуск отношения периодов",
                                          optional=True, positive=True)
    if task.rule == "adjustment":
        trial_target = number(settings.get("pilot_target"), "Пробная целевая скорость",
                              optional=True, positive=True)
        if task.target is not None and trial_target is not None:
            raise ValueError("Численная цель задана постановкой задачи.")
        saved.update(pilot_target=trial_target, pilot_target_basis=words(
            settings.get("pilot_target_basis", ""), "Основание пробной цели", optional=trial_target is None),
            pilot_tolerance=number(settings.get("pilot_tolerance"), "Пробный допуск",
                                   optional=True, positive=True))
    return saved


def _spring_limits(settings, mass, extension=None, mass_uncertainty=None):
    if mass + (mass_uncertainty or 0) > settings["safe_mass_kg"]:
        raise ValueError("Масса превышает согласованную нагрузку. Используйте другую настройку или пружину.")
    if extension is not None and extension > settings["safe_travel_m"]:
        raise ValueError("Удлинение превышает согласованный ход. Прекратите этот опыт и измените установку.")


class Store:
    """Попытка открывается по непрогнозируемому UUID, без общего списка участников."""

    def __init__(self, path=None):
        self.path = Path(path or os.environ.get("LAB_TRACKING_DB") or DEFAULT_DB)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection(write=True) as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                for statement in SCHEMA.split(";"):
                    if statement.strip():
                        db.execute(statement)
                db.execute(f"PRAGMA user_version = {STORAGE_VERSION}")
            elif version != STORAGE_VERSION:
                raise ValueError("Эта версия файла попыток не поддерживается.")

    @contextmanager
    def _connection(self, *, write=False):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("PRAGMA secure_delete = ON")
        try:
            with db:
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield db
        finally:
            db.close()

    def _state(self, db, attempt_id):
        row = db.execute("SELECT * FROM attempts WHERE id = ?", (attempt_id,)).fetchone()
        if row is None:
            raise ValueError("Попытка не найдена. Проверьте ссылку или код.")
        state = dict(row)
        state["alias"] = state.pop("owner")
        for key in ("settings", "frozen", "verification", "reflection"):
            state[key] = json.loads(state[key]) if state[key] is not None else None
        return state

    def _event(self, db, attempt_id, kind, detail=None):
        db.execute("INSERT INTO events(attempt_id, kind, at, detail) VALUES(?, ?, ?, ?)",
                   (attempt_id, kind, _now(), _json(detail)))

    def _chain(self, db, state):
        ids = [state["id"]]
        parent = state["parent_id"]
        while parent:
            ids.append(parent)
            parent = self._state(db, parent)["parent_id"]
        return ids

    def _record(self, row, inherited=False):
        record = dict(row)
        record.update(json.loads(record.pop("settings")))
        record["result"] = json.loads(record["result"])
        record["inherited"] = inherited
        return record

    def _records(self, db, state, *, role=None):
        task = attempt_task(state)
        records = []
        ids = self._chain(db, state) if task.min_preliminary else [state["id"]]
        for item in reversed(ids):
            inherited = item != state["id"]
            effective_role = "preliminary" if inherited or not _control_open(state) else role
            if role and effective_role and role != effective_role:
                continue
            rows = db.execute(
                "SELECT * FROM videos WHERE attempt_id = ? AND (? IS NULL OR role = ?) ORDER BY sequence",
                (item, effective_role, effective_role),
            )
            records.extend(self._record(row, inherited) for row in rows)
        return records

    def create(self, task_id, alias, settings=None, parent_id=None):
        task = TASKS.get(task_id)
        if task is None or not task.available:
            raise ValueError("Эта задача пока в подготовке.")
        saved_settings = _task_settings(task, settings or {})
        alias = words(alias, "Псевдоним")
        if len(alias) > 80:
            raise ValueError("Псевдоним должен быть не длиннее 80 знаков.")
        with self._connection(write=True) as db:
            if parent_id:
                parent = self._state(db, parent_id)
                if parent["task_id"] != task_id or parent["alias"] != alias or not parent["reflection"]:
                    raise ValueError("Повтор доступен после вывода по этой же задаче.")
            attempt_id = uuid4().hex
            db.execute(
                """INSERT INTO attempts(id, parent_id, owner, task_id, task_revision, criterion_revision, settings)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (attempt_id, parent_id, alias, task.id, task.revision, task.criterion_revision, _json(saved_settings)),
            )
            self._event(db, attempt_id, "created", {"parent_id": parent_id})
        return attempt_id

    def get(self, attempt_id):
        with self._connection() as db:
            state = self._state(db, attempt_id)
            state["records"] = self._records(db, state)
            rows = db.execute("SELECT kind, at, detail FROM events WHERE attempt_id = ? ORDER BY sequence",
                              (attempt_id,))
            state["events"] = [dict(row, detail=json.loads(row["detail"])) for row in rows]
            return state

    def set_pilot_target(self, attempt_id, value, basis, *, tolerance=None):
        value = number(value, "Пробная целевая скорость", positive=True)
        basis = words(basis, "Основание пробной цели")
        tolerance = number(tolerance, "Пробный допуск", optional=True, positive=True)
        with self._connection(write=True) as db:
            state = self._state(db, attempt_id)
            task = attempt_task(state)
            if task.rule != "adjustment" or task.target is not None or state["frozen"] is not None:
                raise ValueError("Пробную цель можно задать для открытой задачи до фиксации расчёта.")
            settings = state["settings"]
            if settings["pilot_target"] is not None:
                raise ValueError("Пробная цель для этой попытки уже записана.")
            settings.update(pilot_target=value, pilot_target_basis=basis)
            if tolerance is not None:
                settings["pilot_tolerance"] = tolerance
            db.execute("UPDATE attempts SET settings = ? WHERE id = ?", (_json(settings), attempt_id))
            self._event(db, attempt_id, "pilot_target_set",
                        {"value": value, "basis": basis, "tolerance": settings.get("pilot_tolerance")})

    def freeze(self, attempt_id, answer):
        with self._connection(write=True) as db:
            state = self._state(db, attempt_id)
            task = attempt_task(state)
            snapshot = freeze_answer(task, answer)
            if state["frozen"] is not None:
                saved = {k: v for k, v in state["frozen"].items()
                         if k not in ("at", "preliminary_ids", "baseline_mass_kg")}
                if snapshot != saved:
                    raise ValueError("Исходный расчёт уже зафиксирован. Откройте актуальную попытку.")
                return state["frozen"]
            preliminary = usable_preliminary(task, self._records(db, state, role="preliminary"))
            if len(preliminary) < task.min_preliminary:
                raise ValueError(f"Нужно не менее {task.min_preliminary} пригодных предварительных записей.")
            if task.min_preliminary:
                groups = {(record["source"], record["facts"]["condition"]) for record in preliminary}
                if len(groups) != 1 or not next(iter(groups))[1]:
                    raise ValueError("Используйте одну предварительную серию с общим идентификатором установки.")
            if task.rule == "adjustment":
                if task.target is None and state["settings"]["pilot_target"] is None:
                    raise ValueError("Сначала задайте пробную целевую скорость и обоснуйте её выбор.")
                if task.id in {"D08", "D09"} and len({r["facts"]["setting_value"] for r in preliminary}) < 2:
                    raise ValueError("Нужны пригодные предварительные записи при двух разных настройках.")
                fixed = {"D08": ("mass1_kg",), "D09": ("mass1_kg", "mass2_kg"),
                         "D10": ("sphere_density_kg_m3", "fluid_density_kg_m3", "vessel_width_m")}
                if any(len({r["options"].get(key) for r in preliminary}) != 1 for key in fixed.get(task.id, ())):
                    raise ValueError("Сохраните постоянные параметры установки в предварительных запусках.")
            if task.rule == "spring_ratio":
                _spring_limits(state["settings"], snapshot["value"])
                masses = {record["options"]["mass_kg"] for record in preliminary}
                if len(masses) != 1 or snapshot["value"] <= next(iter(masses)):
                    raise ValueError("Нужна одна исходная масса и бо́льшая расчётная масса.")
                snapshot["baseline_mass_kg"] = next(iter(masses))
            if task.rule == "spring_series":
                _spring_limits(state["settings"], max(snapshot["masses_kg"]))
            if task.rule == "bounce_height_target" and snapshot["value"] > state["settings"]["safe_drop_height_m"]:
                raise ValueError("Расчётная высота превышает согласованную безопасную высоту сброса.")
            snapshot.update(at=_now(), preliminary_ids=[record["id"] for record in preliminary])
            db.execute("UPDATE attempts SET frozen = ? WHERE id = ?", (_json(snapshot), attempt_id))
            self._event(db, attempt_id, "frozen")
            return snapshot

    def verify(self, attempt_id, answer):
        with self._connection(write=True) as db:
            state = self._state(db, attempt_id)
            if not attempt_task(state).independent_check or state["frozen"] is None:
                raise ValueError("Сначала зафиксируйте проект маятника.")
            cycles = answer.get("cycles")
            elapsed = answer.get("elapsed_s")
            if cycles is not None or elapsed is not None:
                if type(cycles) is not int or cycles < 1:
                    raise ValueError("Укажите целое число полных колебаний.")
                elapsed = number(elapsed, "Время по секундомеру", positive=True)
                period = elapsed / cycles
            else:
                period = number(answer.get("value"), "Период по секундомеру", positive=True)
            snapshot = {
                "value": period, "cycles": cycles, "elapsed_s": elapsed,
                "uncertainty": number(answer.get("uncertainty"), "Неопределённость ручного периода", optional=True),
                "video_extra_uncertainty": number(answer.get("video_extra_uncertainty"),
                                                  "Неопределённость окна и модели", optional=True),
                "basis": words(answer.get("basis"), "Метод хронометража и обоснование вкладов"),
                "independent": answer.get("independent") is True,
            }
            if state["verification"] is not None:
                saved = {k: v for k, v in state["verification"].items() if k != "at"}
                if snapshot != saved:
                    raise ValueError("Ручная проверка уже сохранена. Откройте актуальную попытку.")
                return state["verification"]
            snapshot["at"] = _now()
            db.execute("UPDATE attempts SET verification = ? WHERE id = ?", (_json(snapshot), attempt_id))
            self._event(db, attempt_id, "verified")
            return snapshot

    def hint(self, attempt_id, level):
        with self._connection(write=True) as db:
            state = self._state(db, attempt_id)
            task = attempt_task(state)
            if type(level) is not int or not 1 <= level <= len(task.hints):
                raise ValueError("Такого уровня подсказки нет.")
            rows = db.execute("SELECT detail FROM events WHERE attempt_id = ? AND kind = 'hint'", (attempt_id,))
            previous = {json.loads(row["detail"])["level"] for row in rows}
            if level > 1 and level - 1 not in previous:
                raise ValueError("Сначала откройте предыдущую подсказку.")
            if level not in previous:
                self._event(db, attempt_id, "hint", {"level": level, "frozen": state["frozen"] is not None})
            return task.hints[level - 1]

    def _authorize_record(self, db, state, role, digest, settings):
        task = attempt_task(state)
        if role == "preliminary":
            if not task.min_preliminary:
                raise ValueError("В этой задаче нет предварительной серии.")
        elif role != "control" or not _control_open(state):
            raise ValueError("Контроль доступен после фиксации самостоятельного ответа и обязательных замеров.")
        root = self._chain(db, state)[-1]
        rows = db.execute(
            """WITH RECURSIVE family(id) AS (
                   SELECT id FROM attempts WHERE id = ?
                   UNION ALL
                   SELECT child.id FROM attempts child JOIN family ON child.parent_id = family.id
               )
               SELECT videos.* FROM videos JOIN family ON videos.attempt_id = family.id
               WHERE digest = ?""",
            (root, digest),
        )
        for row in rows:
            same_attempt = row["attempt_id"] == state["id"]
            if row["role"] != role or (not same_attempt and role == "control"):
                raise ValueError("Эта запись уже использована. Для независимого контроля нужен новый опыт.")
            if same_attempt and row["settings"] == settings:
                return self._record(row)
            if not same_attempt:
                raise ValueError("Эта предварительная запись уже обработана в связанной попытке.")
        if role == "preliminary" and state["frozen"]:
            raise ValueError("Предварительная серия зафиксирована вместе с прогнозом.")
        if state["reflection"] is not None:
            raise ValueError("Попытка завершена. Для нового опыта откройте повторную попытку.")
        return None

    def add_video(self, attempt_id, role, name, data, source, options, facts):
        name = video_name(name, data)
        source = choice(source, ("recorded", "synthetic"), "Источник видео")
        digest = sha256(data).hexdigest()
        options = dict(options)
        with self._connection() as db:
            state = self._state(db, attempt_id)
        task = attempt_task(state)
        facts = _facts(facts, source, task)
        option_name = {"D07": "angle_deg", "D08": "mass2_kg", "D10": "diameter_m"}.get(task.id)
        if option_name and facts["setting_value"] is not None:
            if options.get(option_name) not in (None, facts["setting_value"]):
                raise ValueError("Фактическая настройка расходится с замером для обработки видео.")
            options[option_name] = facts["setting_value"]
        if task.model == "spring":
            mass = number(options.get("mass_kg"), "Полная подвешенная масса", positive=True)
            extension = number(facts.get("max_extension_m"), "Максимальное удлинение", optional=True, positive=True)
            _spring_limits(state["settings"], mass, extension,
                           number(options.get("mass_unc_kg"), "Неопределённость массы", optional=True))
            options.update(mass_kg=mass, spring_mass_kg=state["settings"]["spring_mass_kg"],
                           spring_mass_unc_kg=state["settings"]["spring_mass_unc_kg"])
        if task.rule == "bounce_height_target" and facts["drop_height_m"] is not None:
            extent = facts["drop_height_m"] + (facts["drop_height_unc_m"] or 0)
            if extent > state["settings"]["safe_drop_height_m"]:
                raise ValueError("Замер с учётом неопределённости превышает безопасную высоту сброса.")
        snapshot = _json({"options": options, "facts": facts, "source": source, "role": role})
        with self._connection() as db:
            state = self._state(db, attempt_id)
            existing = self._authorize_record(db, state, role, digest, snapshot)
            if existing is not None:
                return existing
        if role == "control" and source == "recorded":
            if facts["provenance"] == "own" and not facts["new_trial"]:
                raise ValueError("Подтвердите, что сняли контроль после фиксации исходного решения.")
            if facts["provenance"] == "provided" and not facts["blind_control"]:
                raise ValueError("Подтвердите, что замеры предоставленной записи были скрыты до фиксации.")
        if task.rule == "surface_loss" and facts["surface"] not in state["frozen"]["surfaces"]:
            raise ValueError("Укажите покрытие из зафиксированного плана.")
        if task.rule == "spring_series" and options["mass_kg"] not in state["frozen"]["masses_kg"]:
            raise ValueError("Выберите полную массу из зафиксированного плана.")
        report, plot, track = process_video(task, name, data, source, options)
        with self._connection(write=True) as db:
            state = self._state(db, attempt_id)
            existing = self._authorize_record(db, state, role, digest, snapshot)
            if existing is not None:
                return existing
            record_id = uuid4().hex
            db.execute(
                """INSERT INTO videos(id, attempt_id, role, name, source, digest, settings, at, result, plot, track)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (record_id, attempt_id, role, name, source, digest, snapshot, _now(), _json(report), plot, track),
            )
            self._event(db, attempt_id, "recorded", {"id": record_id, "role": role, "status": report["status"]})
            return self._record(db.execute("SELECT * FROM videos WHERE id = ?", (record_id,)).fetchone())

    def reflect(self, attempt_id, analysis, conclusion):
        snapshot = {"analysis": words(analysis, "Анализ расхождения"), "conclusion": words(conclusion, "Вывод")}
        with self._connection(write=True) as db:
            state = self._state(db, attempt_id)
            if not self._records(db, state, role="control"):
                raise ValueError("Добавьте контрольную запись. По непригодной записи также можно сделать вывод.")
            if state["reflection"] is not None:
                saved = {k: v for k, v in state["reflection"].items() if k != "at"}
                if snapshot != saved:
                    raise ValueError("Первоначальный вывод уже сохранён.")
                return state["reflection"]
            snapshot["at"] = _now()
            db.execute("UPDATE attempts SET reflection = ? WHERE id = ?", (_json(snapshot), attempt_id))
            self._event(db, attempt_id, "reflected")
            return snapshot

    def retry(self, attempt_id):
        state = self.get(attempt_id)
        return self.create(state["task_id"], state["alias"], state["settings"], parent_id=attempt_id)

    def delete(self, attempt_id):
        with self._connection(write=True) as db:
            self._state(db, attempt_id)
            db.execute("DELETE FROM attempts WHERE id = ?", (attempt_id,))
