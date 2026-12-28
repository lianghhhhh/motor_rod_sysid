"""讀user要改的兩個檔案 (都在專案根目錄):

    experiment.py   這次實驗: 名稱、幾台馬達、每台送什麼訊號幾回合
    my_signals.py   訊號: 內建訊號的參數、自訂訊號

只用標準函式庫 (Isaac 的 Python 也會 import 這裡)。有錯就把所有錯誤一次列出來並結束,
在開 Isaac、送出任何電壓之前就停下。
"""

import ast
import difflib
import importlib.util
import os
import re
import sys
import traceback

BUILTIN_NAMES = ("PRBS", "CHIRP", "MULTISINE", "RAMPS", "NOISE")
MAX_MOTORS = 8                  # 再多 Isaac 在 CPU 上可能跟不上即時
DEFAULT_AMPLITUDE = 0.3
MODEL_NAMES = ("linear", "nonlinear")
DEFAULT_MODEL = "linear"
DEFAULT_EPOCHS = {"linear": 300, "nonlinear": 800}
DEFAULT_LEARNING_RATE = {"linear": 1e-2, "nonlinear": 3e-3}
TOP_NAMES = ("EXPERIMENT", "NUM_MOTORS", "AMPLITUDE", "MODEL", "EPOCHS", "LEARNING_RATE", "MOTORS")
MOTOR_KEYS = ("train", "test", "amplitude")
EXAMPLE = '''範例:
    EXPERIMENT = "lab1"
    NUM_MOTORS = 2
    AMPLITUDE = 0.3
    MOTORS = {
        "motor1": {"train": {"PRBS": 20}, "test": {"MULTISINE": 2}},
        "motor2": {"train": {"CHIRP": 20}, "test": {"MULTISINE": 2}},
    }'''

# Python 的語法錯誤訊息 -> 中文提示
SYNTAX_TIPS = (
    ("was never closed", "括號沒有配對: 少了右括號 ) ] }"),
    ("unmatched", "多了一個右括號 ) ] }"),
    ("does not match opening parenthesis", "左右括號不是同一種, 例如 { 配到 )"),
    ("forgot a comma", "少了逗號"),
    ("unterminated string", "字串的引號沒有配對"),
    ("unexpected indent", "縮排不對: 最外層的變數 (EXPERIMENT = ...) 要從行首開始寫"),
    ("expected ':'", "字典裡每一項要寫成 \"名稱\": 值"),
    ("invalid syntax", "語法錯誤: 檢查這一行和上一行的括號、逗號、引號、冒號"),
)


def _exit(filename: str, errors) -> None:
    lines = "\n".join(f"  - {e}" for e in errors)
    sys.exit(f"\n{filename} 有 {len(errors)} 個錯誤, 改好再執行:\n{lines}\n")


def _hint(word, choices) -> str:
    """打錯字時建議最像的那個 (大小寫不同也找得到)。"""
    upper = {c.upper(): c for c in choices}
    if str(word).upper() in upper:
        return f" (是不是 {upper[str(word).upper()]}? 大小寫要一樣)"
    close = difflib.get_close_matches(str(word), list(choices), n=1, cutoff=0.6)
    return f" (是不是 {close[0]}?)" if close else ""


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


# ----------------------------------------------------------------------
# 執行user的 .py 檔 (語法錯誤、執行錯誤都轉成看得懂的訊息)
# ----------------------------------------------------------------------
def _show_line(lines, lineno, col=None) -> str:
    text = lines[lineno - 1] if 0 < lineno <= len(lines) else ""
    out = f"  {lineno:3d} | {text}\n"
    if col:
        out += f"      | {' ' * (col - 1)}^\n"
    return out


def _run(path: str, duplicate_tip: str):
    """執行 path, 回傳 module。有錯就印出第幾行、哪裡錯並結束。"""
    filename = os.path.basename(path)
    if not os.path.exists(path):
        sys.exit(f"\n找不到 {path}\n")
    with open(path, encoding="utf-8") as f:
        source = f.read()
    lines = source.splitlines()
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as e:
        tip = next((t for key, t in SYNTAX_TIPS if key in (e.msg or "")), "語法錯誤")
        sys.exit(f"\n{filename} 第 {e.lineno} 行有語法錯誤: {e.msg}\n"
                 + _show_line(lines, e.lineno or 0, e.offset)
                 + f"  提示: {tip}\n"
                 + "  (錯誤有時在上一行, 例如上一行少了逗號或括號)\n")

    errors = _duplicate_keys(tree, duplicate_tip)
    if errors:
        _exit(filename, errors)

    spec = importlib.util.spec_from_file_location(os.path.splitext(filename)[0], path)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as e:
        frames = [fr for fr in traceback.extract_tb(e.__traceback__) if fr.filename == path]
        where = _show_line(lines, frames[-1].lineno) if frames else ""
        tip = ""
        m = re.search(r"name '(\w+)' is not defined", str(e))
        if isinstance(e, NameError) and m:
            tip = f"  提示: {m.group(1)} 是名稱的話要加引號, 例如 \"{m.group(1)}\"\n"
        sys.exit(f"\n{filename} 執行時出錯: {type(e).__name__}: {e}\n" + where + tip)
    return module


def _duplicate_keys(tree, tip: str) -> list:
    """字典裡同一個名稱寫兩次 (Python 不會報錯, 後面的會默默蓋掉前面的)。"""
    errors = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            seen = {}
            for k in node.keys:
                if isinstance(k, ast.Constant):
                    if k.value in seen:
                        also = f" (第 {seen[k.value]} 行也有)" if seen[k.value] != k.lineno else ""
                        errors.append(f"第 {k.lineno} 行: {k.value!r} 在同一個 {{...}} 裡寫了兩次{also}, "
                                      f"後面的會蓋掉前面的。{tip}")
                    else:
                        seen[k.value] = k.lineno
    return errors


# ----------------------------------------------------------------------
# my_signals.py
# ----------------------------------------------------------------------
def load_signals(root: str) -> dict:
    """回傳 {"builtin": {名稱: (參數1, 參數2)}, "custom": {名稱: 函式}}。"""
    module = _run(os.path.join(root, "my_signals.py"), "名稱不能重複, 請換一個")
    errors = []
    builtin = getattr(module, "BUILTIN", None)
    custom = getattr(module, "CUSTOM", None)
    if not isinstance(builtin, dict):
        errors.append("要有 BUILTIN = {...} (內建訊號的參數)")
        builtin = {}
    if not isinstance(custom, dict):
        errors.append("要有 CUSTOM = {...} (自訂訊號, 沒有就寫 CUSTOM = {})")
        custom = {}
    for name, params in builtin.items():
        if name not in BUILTIN_NAMES:
            errors.append(f"BUILTIN 裡的 {name!r} 不是內建訊號{_hint(name, BUILTIN_NAMES)}; "
                          f"內建訊號只有 {', '.join(BUILTIN_NAMES)}, 新的訊號請寫在 CUSTOM")
        elif not (isinstance(params, (tuple, list)) and len(params) == 2 and all(map(_is_number, params))):
            errors.append(f"BUILTIN 的 {name} 要是兩個數字, 例如 (0.1, 3.0), 收到 {params!r}")
    for name in BUILTIN_NAMES:
        if name not in builtin:
            errors.append(f"BUILTIN 少了 {name} (內建訊號的參數不要刪, 不用的話留著就好)")
    for name, fn in custom.items():
        if not isinstance(name, str) or not name:
            errors.append(f"CUSTOM 的名稱要是字串, 收到 {name!r}")
        elif name.upper() in BUILTIN_NAMES:
            errors.append(f"自訂訊號不能叫 {name} (跟內建訊號同名), 請換個名字")
        if not callable(fn):
            errors.append(f"CUSTOM 的 {name!r} 要對到一個函式名稱 (不加括號), 收到 {fn!r}")
    if errors:
        _exit("my_signals.py", errors)
    return {"builtin": {k: tuple(v) for k, v in builtin.items()}, "custom": dict(custom)}


# ----------------------------------------------------------------------
# experiment.py
# ----------------------------------------------------------------------
def _signal_table(where: str, table, signal_names, errors) -> tuple:
    """{"PRBS": 20, ...} -> (("PRBS", 20), ...)。"""
    if not isinstance(table, dict):
        errors.append(f'{where} 要寫成 {{"訊號名稱": 回合數}}, 例如 {{"PRBS": 20}}, 收到 {table!r}')
        return ()
    if not table:
        errors.append(f"{where} 是空的, 至少要有一種訊號")
    items = []
    for name, count in table.items():
        if name not in signal_names:
            errors.append(f"{where} 的 {name!r} 不是內建訊號, 也不在 my_signals.py 的 CUSTOM 裡"
                          f"{_hint(name, signal_names)}。可以用: {', '.join(signal_names)}")
        if not _is_int(count) or count < 1:
            errors.append(f"{where} 的 {name} 回合數要是正整數, 收到 {count!r}")
        items.append((name, count))
    return tuple(items)


def _per_model(name: str, value, defaults: dict, ok, rule: str, errors) -> dict:
    """EPOCHS / LEARNING_RATE: {"linear": 值, "nonlinear": 值}; 只寫一個數字就兩種模型都用它, 沒寫的用預設值。"""
    if not isinstance(value, dict):
        value = {m: value for m in MODEL_NAMES}
        if not ok(value[MODEL_NAMES[0]]):
            errors.append(f"{name} {rule}, 收到 {value[MODEL_NAMES[0]]!r}")
        return value
    for m, v in value.items():
        if m not in MODEL_NAMES:
            errors.append(f'{name} 裡不認得 {m!r}{_hint(m, MODEL_NAMES)}; 只能有 "linear", "nonlinear"')
        elif not ok(v):
            errors.append(f'{name}["{m}"] {rule}, 收到 {v!r}')
    return {**defaults, **value}


def load_experiment(root: str, signal_names) -> dict:
    """讀並檢查 experiment.py, 回傳整理過的設定:

    {"experiment": str, "num_motors": int, "amplitude": float, "model": "linear" 或 "nonlinear",
     "epochs": int, "learning_rate": float (MODEL 那種模型的值),
     "motors": [{"motor": 1, "train": (("PRBS", 20),), "test": (...), "amplitude": float}, ...]}
    """
    module = _run(os.path.join(root, "experiment.py"), "同一種訊號要多收, 就把回合數加起來")
    names = {k: v for k, v in vars(module).items() if not k.startswith("_")}
    errors = []

    # 打錯的變數名稱 (例如 NUM_MOTOR); 自己定義的其他變數 (例如 N = 20) 不管
    for key in names:
        if key not in TOP_NAMES:
            hint = _hint(key, TOP_NAMES)
            if hint:
                errors.append(f"不認得 {key}{hint}")

    experiment = names.get("EXPERIMENT")
    if experiment is None:
        errors.append('少了 EXPERIMENT (實驗名稱, 例如 EXPERIMENT = "lab1")')
    elif not isinstance(experiment, str) or not re.fullmatch(r"[\w.-]+", experiment) or experiment.startswith("."):
        errors.append(f"EXPERIMENT 要是一個資料夾名稱 (英文、數字、中文、_ - .; 不能有空白或 /), 收到 {experiment!r}")

    n = names.get("NUM_MOTORS")
    if n is None:
        errors.append(f"少了 NUM_MOTORS (要一次跑幾台馬達, 1 ~ {MAX_MOTORS})")
    elif not _is_int(n) or not 1 <= n <= MAX_MOTORS:
        errors.append(f"NUM_MOTORS 要是 1 ~ {MAX_MOTORS} 的整數, 收到 {n!r}")
        n = None

    amplitude = names.get("AMPLITUDE", DEFAULT_AMPLITUDE)
    if not _is_number(amplitude) or amplitude <= 0:
        errors.append(f"AMPLITUDE (V) 要是大於 0 的數字, 收到 {amplitude!r}")

    model = names.get("MODEL", DEFAULT_MODEL)
    if model not in MODEL_NAMES:
        errors.append(f'MODEL 只能是 "linear" 或 "nonlinear", 收到 {model!r}{_hint(model, MODEL_NAMES)}')
        model = DEFAULT_MODEL
    epochs = _per_model("EPOCHS", names.get("EPOCHS", DEFAULT_EPOCHS), DEFAULT_EPOCHS,
                        lambda v: _is_int(v) and v >= 1, "要是正整數 (例如 300)", errors)
    learning_rate = _per_model("LEARNING_RATE", names.get("LEARNING_RATE", DEFAULT_LEARNING_RATE), DEFAULT_LEARNING_RATE,
                               lambda v: _is_number(v) and 0 < v <= 1, "要是 0 ~ 1 之間的數字 (例如 0.003)", errors)

    motors = names.get("MOTORS")
    specs = []
    if motors is None:
        errors.append("少了 MOTORS (每台馬達的訊號)")
    elif not isinstance(motors, dict):
        errors.append('MOTORS 要寫成 {"motor1": {...}, "motor2": {...}}')
    else:
        indexed = {}
        for key in motors:
            m = re.fullmatch(r"motor([1-9][0-9]*)", str(key))
            if m:
                indexed[int(m.group(1))] = key
            else:
                errors.append(f"MOTORS 裡的 {key!r} 名稱不對, 要寫成 \"motor1\", \"motor2\", ... (小寫, 從 1 開始)")
        if n is not None:
            missing = [f"motor{i}" for i in range(1, n + 1) if i not in indexed]
            extra = [indexed[i] for i in sorted(indexed) if i > n]
            if missing:
                errors.append(f"NUM_MOTORS 是 {n}, 但 MOTORS 裡沒有 {', '.join(missing)} "
                              f"(MOTORS 只寫了 {len(motors)} 台: 補上設定, 或把 NUM_MOTORS 改小)")
            if extra:
                errors.append(f"NUM_MOTORS 是 {n}, 但 MOTORS 裡多了 {', '.join(extra)} "
                              f"(刪掉多的, 或把 NUM_MOTORS 改成 {max(indexed)})")
        for i in sorted(indexed):
            key, spec = indexed[i], motors[indexed[i]]
            where = f'MOTORS["{key}"]'
            if not isinstance(spec, dict):
                errors.append(f'{where} 要寫成 {{"train": {{...}}, "test": {{...}}}}')
                continue
            for k in spec:
                if k not in MOTOR_KEYS:
                    errors.append(f"{where} 裡不認得 {k!r}{_hint(k, MOTOR_KEYS)}; 只能有 {', '.join(MOTOR_KEYS)}")
            for k in ("train", "test"):
                if k not in spec:
                    errors.append(f'{where} 少了 "{k}" ({"訓練" if k == "train" else "測試"}集的訊號與回合數)')
            amp = spec.get("amplitude", amplitude)
            if "amplitude" in spec and (not _is_number(amp) or amp <= 0):
                errors.append(f"{where} 的 amplitude (V) 要是大於 0 的數字, 收到 {amp!r}")
            tables = {k: _signal_table(f'{where}["{k}"]', spec[k], signal_names, errors) if k in spec else ()
                      for k in ("train", "test")}
            specs.append({"motor": i, "train": tables["train"], "test": tables["test"],
                          "amplitude": float(amp) if _is_number(amp) else DEFAULT_AMPLITUDE})

    if errors:
        if any(e.startswith("少了") for e in errors):
            errors.append(EXAMPLE)
        _exit("experiment.py", errors)
    return {"experiment": experiment, "num_motors": n, "amplitude": float(amplitude),
            "model": model, "epochs": epochs[model], "learning_rate": float(learning_rate[model]),
            "motors": specs}


def load(root: str) -> dict:
    """兩個檔案都讀進來並檢查。回傳 load_experiment 的結果, 再加上 "builtin" 與 "custom"。"""
    signals = load_signals(root)
    names = list(BUILTIN_NAMES) + list(signals["custom"])
    user = load_experiment(root, names)
    user.update(signals)
    return user
