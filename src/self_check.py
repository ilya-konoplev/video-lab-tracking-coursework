"""Пригодность, численное согласие, техническая цель и рассуждение."""
from itertools import combinations
from math import hypot, isclose, isfinite, pi, sqrt
from statistics import mean, stdev

from src.didactic_tasks import attempt_task
from src.didactic_series import line_fit, loss_budget, period_series, series_estimate

REVIEW = ("Объясните выбор модели, ограничения данных и следующий проверяемый шаг. "
          "Обоснование оценивают по записи рассуждения.")
PENDING = "Данных для численного заключения пока недостаточно."
NO_GOAL = "Достижение цели пока не определено."


def _finite(value):
    return type(value) in (int, float) and isfinite(value)


def _formatted(value, pattern=".4f"):
    return format(value, pattern).replace(".", ",").replace("-", "−")


def _quantity(record, task, key=None):
    report = record["result"]
    if (type(report.get("schema_version")) is not int or report["schema_version"] != 1
            or report.get("model") != task.model or report.get("source") != record["source"]):
        return None, "Не совпадают версия отчёта, модель или источник."
    status = report.get("status")
    diagnostics = report.get("diagnostics", {})
    events = diagnostics.get({"fall": "fall_events", "bounce": "first_bounce"}.get(task.model), {})
    partial = (status in ("needs_measurement", "unusable") and events.get("status") == "ok")
    if task.independent_check and status == "needs_measurement":
        partial = report.get("reason") == "Для g нужна длина от подвеса до центра груза."
    if status != "ok" and not partial:
        return None, events.get("reason") or report.get("reason") or "Анализатор отклонил запись."
    q = report.get("quantities", {}).get(key or task.quantity)
    if not q or q.get("unit") != task.unit or not _finite(q.get("value")) or q["value"] <= 0:
        return None, events.get("reason") or "Измерение нужной величины отсутствует или имеет неверные единицы."
    if task.model in ("fall", "bounce") and events.get("status") != "ok":
        return None, events.get("reason") or "Не подтверждены нужные события."
    return q, None


def _latest(records):
    """Пересчёт по тем же байтам заменяет оценку в серии, но сохраняется в истории."""
    return list({record["digest"]: record for record in records}.values())


def usable_preliminary(task, records):
    result = []
    for record in _latest(records):
        if record["role"] != "preliminary" or not record["facts"]["setup_verified"]:
            continue
        if task.rule == "adjustment":
            q, notes = _adjustment_observation(task, record, preliminary=True)
            if q and not notes:
                result.append(record)
            continue
        if task.rule == "spring_ratio":
            q, notes = _observation(task, record)
            if q and not notes and _finite(record["options"].get("mass_kg")):
                result.append(record)
            continue
        h, _ = _quantity(record, task)
        height, _ = _quantity(record, task, "drop_height_m")
        if h and height:
            result.append(record)
    return result


def _standard(q, required=()):
    if q is None:
        return None
    standard = q.get("standard_uncertainty")
    components = q.get("uncertainty_components")
    if (not _finite(standard) or standard < 0 or not components
            or any(key not in components for key in required)
            or any(not _finite(value) or value < 0 for value in components.values())):
        return None
    return standard


def _observation(task, record):
    if task.rule == "adjustment":
        return _adjustment_observation(task, record)
    q, reason = _quantity(record, task)
    facts = record["facts"]
    report = record["result"]
    notes = []
    if not q:
        notes.append(reason)
    if report.get("diagnostics", {}).get("media", {}).get("container_cfr") is not True:
        notes.append("Постоянство шага кадров в файле не подтверждено.")
    if not facts["timing_verified"]:
        notes.append("Физическая шкала времени не проверена.")
    if not facts["setup_verified"]:
        notes.append("Условия съёмки и проведения опыта не подтверждены.")
    if task.min_cycles:
        cycles = report.get("diagnostics", {}).get("cycles_observed")
        if not _finite(cycles) or cycles < task.min_cycles:
            notes.append(f"В треке требуется не менее {task.min_cycles} полных колебаний.")
    if task.independent_check:
        if facts.get("angle_deg") is None or facts["angle_deg"] > 5:
            notes.append("Начальное отклонение должно быть измерено и не превышать 5°.")
    if task.model == "spring" and facts.get("max_extension_m") is None:
        notes.append("Укажите фактическое максимальное удлинение пружины.")
    return q, notes


def _adjustment_observation(task, record, *, preliminary=False):
    report, facts, options = (record[key] for key in ("result", "facts", "options"))
    if report.get("schema_version") != 1 or report.get("model") != task.model or report.get("source") != record["source"]:
        return None, ["Не совпадают версия отчёта, модель или источник."]
    diagnostics = report.get("diagnostics", {})
    status = report.get("status")
    quantities = report.get("quantities", {})
    q = quantities.get(task.quantity)
    expected_unit = task.unit
    reason = report.get("reason")
    valid = status == "ok"
    if task.id in {"D06", "D07", "D08"}:
        observation = diagnostics.get("target_observation", {})
        reason = observation.get("reason") or reason
        valid = status != "error" and observation.get("status") == "ok"
    if preliminary and task.id == "D07":
        q, expected_unit, valid, reason = quantities.get("mu"), "1", status == "ok", report.get("reason")
    if preliminary and task.id == "D08":
        q, expected_unit = quantities.get("acceleration_m_s2"), "m/s²"
        valid, reason = status != "error", report.get("reason")
    if task.id == "D10":
        # Скорость проверена до расчёта Re и вязкости. Для исходной зависимости d² нужны обе проверки.
        valid = status != "error" and (not preliminary or status == "ok")

    notes = []
    if not valid or not q or q.get("unit") != expected_unit or not _finite(q.get("value")):
        q = None
        notes.append(reason or "Нужная наблюдаемая величина не подтверждена.")
    elif task.id == "D08" and preliminary:
        m1, m2 = options.get("mass1_kg"), options.get("mass2_kg")
        if q["value"] >= 0 or not all(map(_finite, (m1, m2))) or m1 >= m2:
            q = None
            notes.append("Для этой серии противовес должен опускаться, а отслеживаемый груз подниматься.")
    elif task.id == "D09":
        q, issue = _collision_target(report, q)
        if issue:
            notes.append(issue)
        if preliminary and any("значимо больше 1" in item for item in report.get("warnings", ())):
            notes.append("Предварительный коэффициент восстановления существенно выше единицы.")
    elif q["value"] < 0 or (q["value"] == 0 and expected_unit != "1"):
        q = None
        notes.append("Проверьте направление движения и знак измерения.")

    if diagnostics.get("media", {}).get("container_cfr") is not True:
        notes.append("Постоянство шага кадров в файле не подтверждено.")
    if not facts["timing_verified"]:
        notes.append("Физическая шкала времени не проверена.")
    if not facts["setup_verified"] or not facts.get("condition"):
        notes.append("Подтвердите условия опыта и укажите обозначение установки.")
    if facts.get("setting_value") is None:
        notes.append("Нужен независимый замер фактической настройки.")
    if task.id == "D10" and facts.get("temperature_c") is None:
        notes.append("Укажите измеренную температуру жидкости.")
    return q, notes


def _collision_target(report, q):
    diagnostics = report["diagnostics"]
    before = diagnostics.get("before", {})
    after = diagnostics.get("after", {})
    fit = before.get("ball2_fit_px", {})
    span = before.get("observed_span_s")
    order = diagnostics.get("initial_order")
    e = report["quantities"].get("restitution", {}).get("value")
    if (order not in (-1, 1) or not _finite(span) or span <= 0 or not _finite(e) or e < 0
            or not _finite(fit.get("velocity")) or not _finite(fit.get("velocity_unc"))):
        return None, "Не подтверждены центральный контакт и знаковые скорости в обоих окнах."
    if abs(fit["velocity"]) > max(3 * fit["velocity_unc"], 2 / span):
        return None, "До удара обнаружено движение второго шара."
    fps = report.get("time", {}).get("fps")
    contact = diagnostics.get("candidate_contact_s")
    left, right = before.get("last_valid_frame"), after.get("first_valid_frame")
    if (not all(map(_finite, (fps, contact, left, right))) or fps <= 0 or
            max(contact * fps - left, right - contact * fps) > 3.000001):
        return None, "Окна слишком далеки от контакта. Нужны детекции с обеих сторон в пределах трёх кадровых интервалов."
    after_fit = after.get("ball2_fit_px", {})
    after_span, fit_unc = after.get("observed_span_s"), after_fit.get("velocity_unc")
    scale = (report.get("calibration") or {}).get("scale_m_per_px")
    if not all(map(_finite, (scale, fit_unc, after_span))) or scale <= 0 or after_span <= 0:
        return None, "Не подтверждено разрешение скорости второго шара после контакта."
    resolution = scale * max(3 * fit_unc, 2 / after_span)
    if not _finite(resolution) or order * q["value"] <= resolution:
        return None, "Скорость второго шара в направлении удара не разрешена."
    return dict(q, value=order * q["value"]), None


def _interval(value, width, left, right):
    low, high = value - width, value + width
    # Закрытые границы с защитой от ошибки сложения двоичных дробей.
    same_low = isclose(low, left, rel_tol=1e-14, abs_tol=1e-15)
    same_high = isclose(high, right, rel_tol=1e-14, abs_tol=1e-15)
    if (low >= left or same_low) and (high <= right or same_high):
        return "inside"
    outside = ((high < left and not isclose(high, left, rel_tol=1e-14, abs_tol=1e-15)) or
               (low > right and not isclose(low, right, rel_tol=1e-14, abs_tol=1e-15)))
    return "outside" if outside else "border"


def _goal(state):
    return {
        "inside": "Интервал измерения целиком внутри допуска.",
        "outside": "Интервал измерения целиком за пределами допуска.",
        "border": "Интервал измерения захватывает границу допуска.",
    }[state]


def _total(q, facts):
    standard = _standard(q)
    extra = facts.get("extra_uncertainty")
    if standard is None or not _finite(extra) or not facts.get("uncertainty_basis"):
        return None
    return hypot(standard, extra)


def _design_fall(task, attempt, observations, result):
    details = result["details"]
    offsets = []
    decisions = []
    numerical = []
    tolerance = attempt["settings"].get("tolerance_s")
    coverage = attempt["settings"].get("coverage_factor")
    basis = attempt["settings"].get("coverage_basis")
    for record, q, notes in observations:
        if q is None:
            continue
        value = q["value"]
        delta = value - task.target
        offsets.append(delta)
        u = _total(q, record["facts"])
        item = {"record_id": record["id"], "observation": value, "difference": delta, "standard_uncertainty": u}
        if u is not None and not notes:
            if u > 0:
                numerical.append(abs(delta) <= u)
            if coverage and basis and tolerance:
                width = u * coverage
                state = _interval(value, width, task.target - tolerance, task.target + tolerance)
                decisions.append(state)
                item.update(expanded_uncertainty=width, interval_state=state)
        details["measurements"].append(item)
    if offsets:
        result["agreement"] = "Измеренное время минус 0,40 с по повторам: " + ", ".join(
            f"{_formatted(value, '+.4f')} с" for value in offsets) + "."
        if len(numerical) >= task.min_control:
            result["agreement"] += f" В пределах одной стандартной неопределённости: {sum(numerical)} из {len(numerical)}."
        else:
            result["agreement"] += " Для формального согласия нужен полный бюджет каждого повтора."
    if tolerance is None:
        result["goal"] = "Допуск для 0,40 с ещё требуется согласовать по натурным опытам."
    elif coverage and basis and len(decisions) >= task.min_control:
        counts = {key: decisions.count(key) for key in ("inside", "outside", "border")}
        details["within_tolerance"] = counts
        result["goal"] = (f"Оценка по заданному допуску ±{_formatted(tolerance, 'g')} с. "
                          f"Внутри {counts['inside']}, вне {counts['outside']}, "
                          f"пограничных {counts['border']}. Правило приёмки всей серии требует согласования.")
    elif tolerance:
        result["goal"] = "Заданный допуск можно проверить после трёх пригодных дублей и оценки охвата."
    return bool(len(numerical) >= task.min_control)


def _design_pendulum(task, attempt, observations, result):
    manual = attempt["verification"]
    selected = [(record, q) for record, q, notes in observations if q and not notes]
    values = [q["value"] for _, q in selected]
    details = result["details"]
    if values:
        measured = mean(values)
        details["series_mean"] = measured
        result["agreement"] = f"Средний период по пригодным роликам {_formatted(measured)} с."
        if manual:
            delta = measured - manual["value"]
            result["agreement"] += f" Разность с секундомером {_formatted(delta, '+.4f')} с."
    if len(values) < task.min_control or not manual:
        result["goal"] = "Для проверки допуска нужны три пригодные записи с одной настройкой маятника."
        return False
    lengths = [record["options"].get("length_m") for record, _ in selected
               if record["options"].get("length_m") is not None]
    if len(set(lengths)) > 1:
        result["goal"] = "В серии указаны разные длины. Проверьте, проводились ли повторы на одной настройке."
        return False
    sources = {record["source"] for record, _ in selected}
    if len(sources) > 1:
        result["goal"] = "Проверьте натурную и синтетическую серии в отдельных попытках."
        return False
    extra = manual.get("video_extra_uncertainty")
    if extra is None or any(_standard(q, ("fit", "fps")) is None for _, q in selected):
        result["goal"] = "Для допуска нужен бюджет времени, подгонки, выбора окна и условий колебаний."
        return False
    n = len(values)
    fit = hypot(*(q["uncertainty_components"]["fit"] for _, q in selected)) / n
    repeat = stdev(values) / n**.5
    fps = mean(q["uncertainty_components"]["fps"] for _, q in selected)
    # Повторяемость и условная подгонка могут отражать один шум.
    # Общая шкала времени и вклад условий сохраняются при усреднении.
    standard = hypot(max(repeat, fit), fps, extra)
    details["series_budget"] = {"repeat": repeat, "fit": fit, "fps_shared": fps,
                                "window_and_model": extra, "standard": standard}
    u_hand = manual.get("uncertainty")
    if manual["independent"] and u_hand is not None:
        combined = hypot(standard, u_hand)
        details.update(difference=delta, comparison_standard_uncertainty=combined)
        if combined > 0:
            result["agreement"] += (" Разность в пределах объединённой стандартной неопределённости."
                                    if abs(delta) <= combined else
                                    " Разность больше объединённой стандартной неопределённости.")
    else:
        result["agreement"] += " Для вердикта проверьте независимость хронометража и его неопределённость."
    coverage = attempt["settings"].get("coverage_factor")
    if not coverage or not attempt["settings"].get("coverage_basis"):
        result["goal"] = "Для допуска укажите обоснованный способ получения расширенной неопределённости."
        return True
    width = coverage * standard
    details["series_expanded_uncertainty"] = width
    if width > task.max_control_uncertainty and not isclose(width, task.max_control_uncertainty, rel_tol=1e-14):
        result["goal"] = "Разрешение проверки недостаточно. Полуширина интервала превышает 0,020 с."
        return False
    state = _interval(measured, width, task.target - task.tolerance, task.target + task.tolerance)
    result["goal"] = _goal(state) + f" Полуширина {_formatted(width)} с."
    return True


def _prediction(task, attempt, observations, result):
    prediction = attempt["frozen"]
    prelim = [record for record in attempt["records"] if record["id"] in prediction["preliminary_ids"]]
    result["goal"] = "Цель задания — проверить предварительно зафиксированный прогноз на отдельном сбросе."
    if len(prelim) < task.min_preliminary:
        result["agreement"] = "Не найдены записи зафиксированной предварительной серии."
        return False
    width = (prediction["high"] - prediction["low"]) / 2
    checks = []
    complete = []
    for record, q, notes in observations:
        if not q:
            continue
        facts = record["facts"]
        value = q["value"]
        residual = value - prediction["value"]
        item = {"record_id": record["id"], "difference": residual, "issues": list(notes)}
        condition = (facts.get("condition") == prelim[0]["facts"]["condition"] and
                     record["source"] == prelim[0]["source"])
        if not condition:
            item["issues"].append("Контроль и предварительная серия относятся к разным условиям или источникам.")
        if not (facts.get("provenance") == "own" and facts.get("new_trial")):
            item["provenance_note"] = "Приложение подтверждает порядок сохранения прогноза и загрузки."
        observed = prediction["prediction_kind"] == "observed"
        coverage = prediction.get("coverage_factor")
        actual_height, u_height = facts.get("drop_height_m"), facts.get("drop_height_unc_m")
        if actual_height is None or u_height is None:
            item["issues"].append("Для высоты контрольного сброса нужен независимый замер с неопределённостью.")
        elif abs(actual_height - prediction["drop_height_m"]) + (coverage or 1) * u_height > prediction["condition_delta_m"]:
            item["issues"].append("Контрольная высота с учётом неопределённости выходит за условия прогноза.")
        if width > prediction["max_half_width"]:
            item["issues"].append("Предиктивный интервал шире полезного диапазона.")
        if any(_observation(task, trial)[1] or _total(_quantity(trial, task)[0], trial["facts"]) is None
               for trial in prelim):
            item["issues"].append("Не подтверждены условия или бюджет предварительной серии.")
        u = _total(q, facts)
        if u is None:
            item["issues"].append("Не хватает бюджета высоты отскока, включая проверку нуля и перспективы.")
        required_dependence = "same_method" if observed else "independent"
        if prediction["dependence"] != required_dependence:
            item["issues"].append("Нужно обосновать общую шкалу и способ учёта измерительного шума.")
        if not observed and coverage is None:
            item["issues"].append("Для интервала истинной высоты задайте коэффициент охвата контроля.")
        summary = f"{record['name']} — разность с прогнозом {_formatted(residual, '+.4f')} м."
        if item["issues"]:
            summary += " " + " ".join(dict.fromkeys(item["issues"]))
        else:
            expanded = 0 if observed else coverage * u
            state = _interval(value, expanded, prediction["low"], prediction["high"])
            meaning = {
                "inside": "Наблюдение согласуется с указанным предиктивным интервалом.",
                "outside": "Наблюдение вне указанного предиктивного интервала.",
                "border": "Контрольный интервал захватывает границу прогноза.",
            }
            item.update(interval_state=state, observation_uncertainty=u,
                        additional_comparison_width=None if observed else expanded)
            summary += " " + meaning[state]
            complete.append(state)
        checks.append(summary)
        result["details"]["measurements"].append(item)
    if checks:
        result["agreement"] = "\n\n".join(checks)
    if complete:
        result["goal"] = ("Контроль прогноза проведён. Объясните, как разброс и условия съёмки "
                          "могли повлиять на результат.")
    return bool(complete)


def _coverage(attempt):
    settings = attempt["settings"]
    return settings.get("coverage_factor") if settings.get("coverage_basis") else None


def _matching_setup(records):
    groups = {(record["source"], record["facts"].get("condition")) for record in records}
    return len(groups) == 1 and bool(next(iter(groups))[1])


def _frozen_preliminary(attempt):
    ids = set(attempt["frozen"]["preliminary_ids"])
    return [record for record in attempt["records"] if record["id"] in ids]


def _bounded_offset(value, standard, target, tolerance, coverage):
    return (_finite(value) and value > 0 and _finite(standard)
            and _interval(value, (coverage or 1) * standard,
                          target - tolerance, target + tolerance) == "inside")


def _surface_loss(task, attempt, observations, result):
    plan = attempt["frozen"]
    groups = {name: [] for name in plan["surfaces"]}
    selected = []
    k = _coverage(attempt)
    details = result["details"]
    for record, q, notes in observations:
        if not q or notes:
            continue
        drop, reason = _quantity(record, task, "drop_height_m")
        if drop is None or not 0 < q["value"] < drop["value"]:
            notes.append(reason or "Высоты несовместимы с оценкой доли потерь.")
            continue
        facts = record["facts"]
        manual_height = facts.get("drop_height_m")
        u_video = _total(drop, facts)
        if manual_height is None:
            actual, u_h = drop["value"], u_video
        else:
            actual, u_h = manual_height, facts.get("drop_height_unc_m")
            if u_video is not None and u_h is not None:
                if abs(actual - drop["value"]) > (k or 1) * (u_h + u_video):
                    notes.append("Независимый замер и видеовысота сброса расходятся. Проверьте нуль и масштаб.")
                    continue
        if abs(actual - plan["drop_height_m"]) > plan["condition_delta_m"]:
            notes.append("Фактическая высота вне общей настройки сброса.")
            continue
        loss, u = loss_budget(drop, q, facts.get("extra_uncertainty"), facts.get("uncertainty_basis"))
        same_height = _bounded_offset(actual, u_h, plan["drop_height_m"], plan["condition_delta_m"], k)
        if not same_height:
            notes.append("Интервал высоты сброса не подтверждает сопоставимость покрытий.")
        groups[facts["surface"]].append((loss, u if same_height else None))
        selected.append(record)
        details["measurements"].append({"record_id": record["id"], "loss_fraction": loss,
                                        "loss_standard_uncertainty": u})
    rows = []
    for surface, values in groups.items():
        center, uncertainty = series_estimate(*zip(*values)) if values else (None, None)
        rows.append({"surface": surface, "repeat_count": len(values),
                     "mean_loss_fraction": center, "standard_uncertainty": uncertainty})
    details["series_rows"] = rows
    result["agreement"] = "Средняя доля потерь по покрытиям. " + " ".join(
        f"{row['surface']} — {_formatted(100 * row['mean_loss_fraction'], '.2f')} %."
        for row in rows if row["mean_loss_fraction"] is not None)
    if not _matching_setup(selected) or any(row["repeat_count"] < task.min_control for row in rows):
        result["goal"] = ("Для вывода нужны один мяч, один тип происхождения записей и "
                          f"не менее {task.min_control} отдельных пригодных сбросов на каждое покрытие.")
        return False
    minimum = plan["min_loss_difference"]
    if minimum is None or not k or any(row["standard_uncertainty"] is None for row in rows):
        result["goal"] = "Формальное различие требует полной оценки погрешностей, охвата и согласованной значимой разности."
        return False
    comparisons = []
    for left, right in combinations(rows, 2):
        difference = left["mean_loss_fraction"] - right["mean_loss_fraction"]
        width = k * (left["standard_uncertainty"] + right["standard_uncertainty"])
        state = _interval(difference, width, -minimum, minimum)
        if state == "outside":
            name = left["surface"] if difference > 0 else right["surface"]
            meaning = f"доля потерь выше на покрытии «{name}»"
        elif state == "inside":
            meaning = "различие меньше заданного масштаба"
        else:
            meaning = "различие на заданном масштабе не разрешено"
        comparisons.append({"surface_a": left["surface"], "surface_b": right["surface"],
                            "difference": difference, "expanded_uncertainty": width, "state": state,
                            "meaning": meaning})
    details["comparisons"] = comparisons
    result["goal"] = " ".join(f"{row['surface_a']} / {row['surface_b']} — {row['meaning']}."
                              for row in comparisons)
    return True


def _bounce_height_target(task, attempt, observations, result):
    plan = attempt["frozen"]
    prelim = _frozen_preliminary(attempt)
    if len(prelim) < task.min_preliminary:
        return False
    base_heights = [_quantity(record, task, "drop_height_m")[0] for record in prelim]
    k = _coverage(attempt)
    tolerance = attempt["settings"].get("height_tolerance_m")
    decisions, offsets = [], []
    for record, q, notes in observations:
        if not q:
            continue
        facts = record["facts"]
        delta = q["value"] - task.target
        offsets.append(delta)
        if not _matching_setup([record, *prelim]):
            notes.append("Контроль снят для другой пары мяч–покрытие или имеет другой источник.")
        if not _bounded_offset(facts.get("drop_height_m"), facts.get("drop_height_unc_m"),
                               plan["value"], plan["condition_delta_m"], k):
            notes.append("Независимый замер с неопределённостью должен подтвердить рассчитанную высоту сброса.")
        u = _total(q, facts)
        item = {"record_id": record["id"], "difference": delta, "standard_uncertainty": u}
        if not notes and u is not None and tolerance and k:
            width = k * u
            state = _interval(q["value"], width, task.target - tolerance, task.target + tolerance)
            decisions.append(state)
            item.update(interval_state=state, expanded_uncertainty=width)
        result["details"]["measurements"].append(item)
    if offsets:
        result["agreement"] = "Высота отскока минус 0,40 м по записям. " + ", ".join(
            f"{_formatted(delta, '+.4f')} м" for delta in offsets) + "."
    heights = [q["value"] for q in base_heights if q]
    if heights and not min(heights) <= plan["value"] <= max(heights):
        result["agreement"] += " Расчётная высота лежит за пределами предварительной серии."
    if any(_observation(task, record)[1] or _total(q, record["facts"]) is None
           for record, q in zip(prelim, base_heights)):
        result["agreement"] += " Бюджет предварительной серии ограничивает проверку обоснованности расчёта."
    if tolerance is None:
        result["goal"] = "Допуск к 0,40 м согласуют с преподавателем до опытов."
    elif len(decisions) < task.min_control:
        result["goal"] = "Проверка допуска требует трёх пригодных контролей и полной оценки неопределённости."
    else:
        counts = {key: decisions.count(key) for key in ("inside", "outside", "border")}
        result["details"]["within_tolerance"] = counts
        result["goal"] = (f"Оценка по допуску ±{_formatted(tolerance, 'g')} м. "
                          f"Внутри {counts['inside']}, вне {counts['outside']}, пограничных {counts['border']}.")
        return True
    return False


def _spring_ratio(task, attempt, observations, result):
    plan, settings = attempt["frozen"], attempt["settings"]
    prelim = _frozen_preliminary(attempt)
    baseline = [(record, q) for record in prelim for q, notes in [_observation(task, record)] if q and not notes]
    controls = []
    k = _coverage(attempt)
    for record, q, notes in observations:
        if not q:
            continue
        mass = record["options"]["mass_kg"]
        measure_u = record["options"].get("mass_unc_kg")
        if not _matching_setup([record, *prelim]):
            notes.append("Нужны та же пружина и тот же источник видео, что в базовой серии.")
        if abs(mass - plan["value"]) > plan["mass_tolerance_kg"]:
            notes.append("Измеренная масса вне расчётной настройки.")
        if not notes:
            controls.append((record, q, _bounded_offset(mass, measure_u, plan["value"],
                                                       plan["mass_tolerance_kg"], k)))
    if not baseline or not controls:
        result["goal"] = "Нужны пригодные базовые и контрольные записи с зафиксированной настройкой."
        return False
    initial, u1 = period_series(baseline)
    final, u2 = period_series([(record, q) for record, q, _ in controls])
    ratio = final / initial
    first_mass = plan["baseline_mass_kg"] + settings["spring_mass_kg"] / 3
    last_mass = mean(record["options"]["mass_kg"] for record, _, _ in controls) + settings["spring_mass_kg"] / 3
    predicted = sqrt(last_mass / first_mass)
    details = result["details"]
    details["series_rows"] = [{"phase": "Исходная", "repeat_count": len(baseline), "period_s": initial,
                               "standard_uncertainty": u1},
                              {"phase": "Контрольная", "repeat_count": len(controls), "period_s": final,
                               "standard_uncertainty": u2}]
    details.update(period_ratio=ratio, predicted_period_ratio=predicted)
    result["agreement"] = (f"Измеренное отношение периодов {_formatted(ratio)}. "
                           f"По фактическим массам модель даёт {_formatted(predicted)}.")
    target, tolerance = settings["period_factor"], settings.get("ratio_tolerance")
    if len(controls) < task.min_control or len(baseline) < task.min_preliminary:
        result["goal"] = "Нужно по три отдельных пригодных видео до и после изменения массы."
        return False
    if u1 is None or u2 is None:
        result["goal"] = "Не хватает оценки неопределённости периодов, шкалы времени или условий."
        return False
    # Верхняя оценка сохраняет вклад даже при неизвестной зависимости двух временных шкал.
    u_ratio = (u2 + ratio * u1) / initial
    u_m1 = [record["options"].get("mass_unc_kg") for record, _ in baseline]
    u_m2 = [record["options"].get("mass_unc_kg") for record, _, _ in controls]
    u_s = settings["spring_mass_unc_kg"]
    if u_s is not None and all(value is not None for value in [*u_m1, *u_m2]):
        u_prediction = predicted * (max(u_m1) / first_mass + max(u_m2) / last_mass +
                                    abs(1 / first_mass - 1 / last_mass) * u_s / 3) / 2
        details["ratio_difference_uncertainty_bound"] = u_ratio + u_prediction
        if abs(ratio - predicted) > u_ratio + u_prediction:
            result["agreement"] += " Разность больше верхней оценки стандартной неопределённости."
        else:
            result["agreement"] += " При консервативной оценке неопределённости разность не разрешена."
    if tolerance is None:
        result["goal"] = f"Целевое отношение {_formatted(target, 'g')}. Допуск согласуют до опыта."
    elif not k or not all(mass_matches for _, _, mass_matches in controls):
        result["goal"] = "Для проверки допуска нужны оценка охвата и подтверждённая настройка массы."
    elif initial <= k * u1 or final <= k * u2:
        result["goal"] = "Интервалы с такой неопределённостью не разрешают сравнение периодов."
    else:
        lower = (final - k * u2) / (initial + k * u1)
        upper = (final + k * u2) / (initial - k * u1)
        width = (upper - lower) / 2
        details.update(ratio_interval=[lower, upper], ratio_expanded_uncertainty=width)
        state = _interval((upper + lower) / 2, width, target - tolerance, target + tolerance)
        details["ratio_interval_state"] = state
        result["goal"] = _goal(state)
        return True
    return False


def _spring_series(task, attempt, observations, result):
    plan = attempt["frozen"]
    groups = {mass: [] for mass in plan["masses_kg"]}
    for record, q, notes in observations:
        if q and not notes:
            groups[record["options"]["mass_kg"]].append((record, q))
    rows = []
    selected = []
    reverse = plan.get("static_return_m", [])
    for index, (mass, position) in enumerate(zip(plan["masses_kg"], plan["static_readings_m"])):
        records = groups[mass]
        selected.extend(record for record, _ in records)
        T, u_T = period_series(records) if records else (None, None)
        u_m = [record["options"].get("mass_unc_kg") for record, _ in records]
        rows.append({"mass_kg": mass, "static_position_m": position,
                     "static_return_m": reverse[index] if reverse else None, "period_s": T,
                     "period_sq_s2": None if T is None else T**2,
                     "period_sq_standard_uncertainty": None if u_T is None else 2 * T * u_T,
                     "mass_standard_uncertainty": max(u_m) if u_m and None not in u_m else None,
                     "repeat_count": len(records)})
    result["details"]["series_rows"] = rows
    if not _matching_setup(selected) or any(row["repeat_count"] < task.min_control for row in rows):
        result["goal"] = ("Для проверки нужны одна пружина и по два пригодных дубля "
                          "на каждую из как минимум четырёх запланированных масс.")
        return False
    masses = plan["masses_kg"]
    positions = plan["static_readings_m"]
    position_unc = plan["static_position_unc_m"]
    k = _coverage(attempt)
    reversible = (bool(reverse) and position_unc is not None
                  and all(abs(forward - back) <= 2 * (k or 1) * position_unc
                          for forward, back in zip(positions, reverse)))
    if reversible:
        positions = [(forward + back) / 2 for forward, back in zip(positions, reverse)]
    u_m = [row["mass_standard_uncertainty"] for row in rows]
    dynamic = line_fit(masses, [row["period_sq_s2"] for row in rows], u_m,
                       [row["period_sq_standard_uncertainty"] for row in rows])
    if dynamic is None:
        result["goal"] = "Диапазон масс слишком мал для определения динамического наклона."
        return False
    static = line_fit(positions, [9.81 * mass for mass in masses],
                      [position_unc] * len(masses),
                      [None if u is None else 9.81 * u for u in u_m])
    details = result["details"]
    for row, residual in zip(rows, dynamic.residuals):
        row.update(fit_period_sq_s2=dynamic.intercept + dynamic.slope * row["mass_kg"], residual_s2=residual)
    details["slope"] = dynamic.slope
    details["slope_standard_uncertainty"] = dynamic.slope_uncertainty
    if dynamic.slope <= 0:
        result["goal"] = "Положительный динамический наклон не наблюдается. Проверьте режим и замеры."
        return False
    k_dyn = 4 * pi**2 / dynamic.slope
    details.update(dynamic_stiffness=k_dyn, intercept=dynamic.intercept,
                   effective_spring_mass=dynamic.intercept / dynamic.slope)
    result["agreement"] = f"Динамическая оценка жёсткости {_formatted(k_dyn, '.3f')} Н/м."
    if static is None or static.slope <= 0:
        result["agreement"] += " Статическая серия не даёт положительного наклона. Проверьте направление координаты."
    else:
        details["static_stiffness"] = static.slope
        result["agreement"] += f" Статическая оценка {_formatted(static.slope, '.3f')} Н/м."
        if not reversible:
            result["agreement"] += " Обратимость статического ряда пока не подтверждена."
    if dynamic.slope_uncertainty is None or dynamic.slope <= 3 * dynamic.slope_uncertainty:
        result["goal"] = "Наклон T²(m) пока не разрешён по выбранному критерию. Проверьте диапазон масс и бюджет."
        return False
    curvature_evidence = False
    if k:
        for row in rows:
            budget = row["period_sq_standard_uncertainty"] + abs(dynamic.slope) * row["mass_standard_uncertainty"]
            # Добавляем чувствительность наклона к шкале по всему диапазону опыта.
            width = k * (budget + abs(row["mass_kg"] - mean(masses)) * dynamic.slope_uncertainty)
            curvature_evidence |= abs(row["residual_s2"]) > width
    if curvature_evidence:
        result["goal"] = "Положительный наклон разрешён. Проверьте отклонения точек от линейной модели."
    else:
        result["goal"] = "Положительный наклон разрешён. Для оценки линейной модели изучите остатки и повторяемость."
    if static and static.slope > 0 and static.slope_uncertainty is not None and reversible and plan["dependence"] == "shared":
        u_k_dyn = k_dyn * dynamic.slope_uncertainty / dynamic.slope
        bound = u_k_dyn + static.slope_uncertainty
        details["stiffness_difference_uncertainty_bound"] = bound
        if abs(k_dyn - static.slope) > bound:
            result["agreement"] += " Разность превышает верхнюю оценку стандартной неопределённости."
        else:
            result["agreement"] += " Разность не разрешается при консервативном учёте общей шкалы массы."
    elif static and static.slope > 0:
        result["agreement"] += " Сравнение жёсткостей остаётся описательным до оценки общей шкалы и погрешностей."
    return True


def _adjustment(task, attempt, observations, result):
    settings, answer = attempt["settings"], attempt["frozen"]
    target = task.target if task.target is not None else settings.get("pilot_target")
    preliminary = _frozen_preliminary(attempt)
    baseline = preliminary[0] if preliminary else None
    coverage = _coverage(attempt)
    tolerance = settings.get("pilot_tolerance")
    setting_tolerance = answer.get("condition_delta")
    assessments = []
    measurements = result["details"]["measurements"]

    for record, q, notes in observations:
        facts, options = record["facts"], record["options"]
        measurable = q is not None and not notes
        if baseline and (record["source"], facts["condition"]) != (baseline["source"], baseline["facts"]["condition"]):
            notes.append("Контроль и исходная серия различаются источником записи или обозначением установки.")
        fixed = {"D08": ("mass1_kg",), "D09": ("mass1_kg", "mass2_kg"),
                 "D10": ("sphere_density_kg_m3", "fluid_density_kg_m3", "vessel_width_m")}
        if baseline and any(options.get(key) != baseline["options"].get(key) for key in fixed.get(task.id, ())):
            notes.append("Заявленные постоянные параметры установки отличаются от предварительной серии.")
        if not measurable or target is None:
            continue
        offset = q["value"] - target
        standard = _total(q, facts)
        width = coverage * standard if coverage is not None and standard is not None else None
        actual = facts.get("setting_value")
        setting_offset = actual - answer["value"] if actual is not None else None
        measurements.append(dict(record_id=record["id"], observation=q["value"], difference=offset,
                                 standard_uncertainty=standard, expanded_uncertainty=width,
                                 setting_difference=setting_offset))
        if task.id == "D10":
            if record["result"]["status"] != "ok":
                notes.append("Скорость измерена. Условия применения зависимости Стокса требуют проверки.")
            if baseline and any(facts["temperature_c"] != item["facts"]["temperature_c"] for item in preliminary):
                result["details"].setdefault("model_notes", []).append(
                    "Температуры в исходных и контрольных записях различаются. Сопоставьте их с разрешением термометра "
                    "и учтите возможное изменение вязкости.")
        if setting_tolerance is not None and setting_offset is not None and abs(setting_offset) > setting_tolerance:
            notes.append("Фактическая настройка выходит за границы зафиксированного допуска настройки.")
        if (not notes and baseline and width is not None and tolerance is not None
                and setting_offset is not None and setting_tolerance is not None):
            assessments.append(_interval(q["value"], width, target - tolerance, target + tolerance))

    if measurements:
        unit = {"s": "с", "m/s": "м/с"}[task.unit]
        offsets = " · ".join(f"{_formatted(row['difference'], '+.4g')} {unit}" for row in measurements)
        result["agreement"] = f"Отклонение от целевого значения по записям · {offsets}."
        result["goal"] = ("Показано численное отклонение. Для интервальной самопроверки нужны пробный допуск, "
                          "допуск настройки, обоснованный охват, пригодная серия и оценка неопределённости.")
    if assessments:
        counts = ", ".join(f"{label} — {assessments.count(key)}" for key, label in (
            ("inside", "внутри допуска"), ("outside", "вне допуска"), ("border", "на границе")))
        result["goal"] = f"Пробный критерий по отдельным записям ({counts}). Оценено {len(assessments)} из {len(observations)}."
    return len(assessments) == len(observations)


def _control_series(task, answer, observations):
    if task.rule == "surface_loss":
        counts = dict.fromkeys(answer["surfaces"], 0)
    elif task.rule == "spring_series":
        counts = dict.fromkeys(answer["masses_kg"], 0)
    else:
        counts = {None: 0}
    for record, quantity, issues in observations:
        if quantity is None or issues:
            continue
        group = None
        if task.rule == "surface_loss":
            group = record["facts"].get("surface")
        elif task.rule == "spring_series":
            group = record["options"].get("mass_kg")
        if group in counts:
            counts[group] += 1
    return counts


def check(attempt):
    """Применить правило зафиксированной редакции к доступным контрольным записям."""
    task = attempt_task(attempt)
    result = {"quality": "Контрольные записи пока отсутствуют.", "agreement": PENDING,
              "goal": NO_GOAL, "reasoning": REVIEW, "details": {
                  "criterion_revision": task.criterion_revision, "measurements": [], "records": []}}
    if attempt["frozen"] is None or (task.independent_check and not attempt["verification"]):
        return result
    controls = _latest(record for record in attempt["records"] if record["role"] == "control")
    if not controls:
        result["details"]["control_series"] = _control_series(task, attempt["frozen"], [])
        return result
    observations = []
    for record in controls:
        q, notes = _observation(task, record)
        observations.append((record, q, notes))
        result["details"]["records"].append({"id": record["id"], "name": record["name"],
                                             "source": record["source"], "issues": notes})
    rules = {"duration_series": _design_fall, "period_series": _design_pendulum,
             "prediction_interval": _prediction, "surface_loss": _surface_loss,
             "bounce_height_target": _bounce_height_target, "spring_ratio": _spring_ratio,
             "spring_series": _spring_series, "adjustment": _adjustment}
    usable = sum(bool(q and not notes) for _, q, notes in observations)
    complete = rules[task.rule](task, attempt, observations, result)
    if task.rule != "adjustment":
        usable = sum(bool(q and not notes) for _, q, notes in observations)
    result["details"]["control_series"] = _control_series(task, attempt["frozen"], observations)
    result["quality"] = f"Пригодных по съёмке и наблюдаемости: {usable} из {len(controls)}."
    if not complete:
        result["quality"] += " Количественная оценка ограничена данными и неопределённостью."
    if any(record["source"] == "synthetic" for record in attempt["records"]):
        result["quality"] += " В попытке есть синтетика. Итог относится к демонстрации."
    if attempt.get("reflection"):
        result["reasoning"] = "Объяснение и вывод сохранены. Их можно обсудить по учебной рубрике."
    return result
