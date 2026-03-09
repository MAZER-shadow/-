import math
import os
import numpy as np
import matplotlib.pyplot as plt


equations = [
    {
        "name": "2x^3 + 3.41x^2 - 23.74x + 2.95",
        "f": lambda x: 2 * x**3 + 3.41 * x**2 - 23.74 * x + 2.95,
        "df": lambda x: 6 * x**2 + 6.82 * x - 23.74,
    },
    {
        "name": "sin(x) - x/2",
        "f": lambda x: math.sin(x) - x / 2,
        "df": lambda x: math.cos(x) - 0.5,
    },
    {
        "name": "x^3 - x - 1",
        "f": lambda x: x**3 - x - 1,
        "df": lambda x: 3 * x**2 - 1,
    },
    {
        "name": "e^x - 3x",
        "f": lambda x: math.exp(x) - 3 * x,
        "df": lambda x: math.exp(x) - 3,
    },
    {
        "name": "x^2 - cos(x) - 1",
        "f": lambda x: x**2 - math.cos(x) - 1,
        "df": lambda x: 2 * x + math.sin(x),
    },
]

systems = [
    {
        "name": "sin(x) + 2y = 2\n     x + cos(y - 1) = 0.7",
        "f1": lambda x, y: math.sin(x) + 2 * y - 2,
        "f2": lambda x, y: x + math.cos(y - 1) - 0.7,
        "df1_dx": lambda x, y: math.cos(x),
        "df1_dy": lambda x, y: 2,
        "df2_dx": lambda x, y: 1,
        "df2_dy": lambda x, y: -math.sin(y - 1),
    },
    {
        "name": "sin(x + y) - 1.2x = 0.2\n     x^2 + 2y^2 = 1",
        "f1": lambda x, y: math.sin(x + y) - 1.2 * x - 0.2,
        "f2": lambda x, y: x**2 + 2 * y**2 - 1,
        "df1_dx": lambda x, y: math.cos(x + y) - 1.2,
        "df1_dy": lambda x, y: math.cos(x + y),
        "df2_dx": lambda x, y: 2 * x,
        "df2_dy": lambda x, y: 4 * y,
    },
]


# ==================== Методы решения нелинейных уравнений ====================


def bisection_method(f, a, b, eps, max_iter=10000):
    if f(a) * f(b) > 0:
        return None, None, "Функция не меняет знак на концах интервала"

    iterations = []
    for i in range(max_iter):
        x = (a + b) / 2
        fa, fb, fx = f(a), f(b), f(x)
        iterations.append({
            "n": i + 1, "a": a, "b": b, "x": x,
            "f(a)": fa, "f(b)": fb, "f(x)": fx, "|a-b|": abs(a - b),
        })
        if abs(a - b) < eps or abs(fx) < eps:
            return x, fx, iterations
        if fa * fx < 0:
            b = x
        else:
            a = x

    return x, f(x), iterations


def secant_method(f, a, b, eps, max_iter=10000):
    x_prev = a
    x_curr = b
    iterations = []

    for i in range(max_iter):
        f_prev = f(x_prev)
        f_curr = f(x_curr)
        if abs(f_curr - f_prev) < 1e-15:
            break

        x_next = x_curr - f_curr * (x_curr - x_prev) / (f_curr - f_prev)
        f_next = f(x_next)

        iterations.append({
            "n": i + 1, "x_{k-1}": x_prev, "x_k": x_curr,
            "x_{k+1}": x_next, "f(x_{k+1})": f_next,
            "|x_{k+1}-x_k|": abs(x_next - x_curr),
        })

        if abs(x_next - x_curr) < eps or abs(f_next) < eps:
            return x_next, f_next, iterations

        x_prev = x_curr
        x_curr = x_next

    return x_curr, f(x_curr), iterations


def simple_iteration_method(f, df, a, b, eps, max_iter=10000):
    n_pts = 1000

    xs = []
    for i in range(n_pts + 1):
        xs.append(a + (b - a) * i / n_pts)

    df_vals = []
    for x in xs:
        df_vals.append(df(x))

    df_max = max(df_vals)
    df_min = min(df_vals)

    if df_max * df_min <= 0:
        return None, None, (
            "Производная меняет знак на интервале - "
            "невозможно подобрать lambda для сходимости метода простой итерации"
        )

    lam = 2.0 / (df_max + df_min)

    phi = lambda x: x - lam * f(x)

    dphi_vals = []
    for x in xs:
        dphi_vals.append(abs(1 - lam * df(x)))

    q = max(dphi_vals)

    if q >= 1:
        return None, None, (
            f"Условие сходимости не выполнено: max|phi'(x)| = {q:.6f} >= 1"
        )

    print(f"  lambda = {lam:.6f}")
    print(f"  max|phi'(x)| = q = {q:.6f} < 1 — условие сходимости выполнено")

    x_curr = a if abs(f(a)) < abs(f(b)) else b

    iterations = []
    for i in range(max_iter):
        x_next = phi(x_curr)
        f_next = f(x_next)
        iterations.append({
            "n": i + 1, "x_k": x_curr, "x_{k+1}": x_next,
            "f(x_{k+1})": f_next,
            "|x_{k+1}-x_k|": abs(x_next - x_curr),
        })

        if abs(x_next - x_curr) < eps or abs(f_next) < eps:
            return x_next, f_next, iterations

        x_curr = x_next

    return x_curr, f(x_curr), iterations


def newton_system(system, x0, y0, eps, max_iter=10000):
    x, y = x0, y0
    iterations = []

    for i in range(max_iter):
        F1 = system["f1"](x, y)
        F2 = system["f2"](x, y)

        J11 = system["df1_dx"](x, y)
        J12 = system["df1_dy"](x, y)
        J21 = system["df2_dx"](x, y)
        J22 = system["df2_dy"](x, y)

        det = J11 * J22 - J12 * J21
        if abs(det) < 1e-15:
            return None, None, "Определитель якобиана обратился в ноль"

        dx = -(F1 * J22 - F2 * J12) / det
        dy = -(J11 * F2 - J21 * F1) / det

        x_new = x + dx
        y_new = y + dy

        iterations.append({
            "n": i + 1,
            "x": x, "y": y,
            "x_new": x_new, "y_new": y_new,
            "|dx|": abs(dx), "|dy|": abs(dy),
        })

        if max(abs(dx), abs(dy)) < eps:
            return x_new, y_new, iterations

        x, y = x_new, y_new

    return x, y, iterations

def count_sign_changes(f, a, b, n=1000):
    h = (b - a) / n
    changes = 0
    prev = f(a)
    for i in range(1, n + 1):
        cur = f(a + i * h)
        if prev * cur < 0:
            changes += 1
        if cur != 0:
            prev = cur
    return changes


def validate_interval(f, a, b):
    if a >= b:
        return False, "Левая граница должна быть меньше правой"
    n_roots = count_sign_changes(f, a, b)
    if n_roots == 0:
        return False, "На данном интервале корней не обнаружено"
    if n_roots > 1:
        return False, (
            f"На интервале обнаружено несколько корней ({n_roots}). "
            "Сузьте интервал"
        )
    return True, "Интервал корректен, обнаружен один корень"


def plot_equation(eq, a, b):
    margin = (b - a) * 0.3
    x_arr = np.linspace(a - margin, b + margin, 500)
    y_arr = np.array([eq["f"](x) for x in x_arr])

    plt.figure(figsize=(10, 6))
    plt.plot(x_arr, y_arr, "b-", linewidth=2, label=f"f(x) = {eq['name']}")
    plt.axhline(y=0, color="k", linewidth=0.5)
    plt.axvline(x=a, color="r", linestyle="--", alpha=0.6, label=f"a = {a}")
    plt.axvline(x=b, color="g", linestyle="--", alpha=0.6, label=f"b = {b}")
    plt.grid(True, alpha=0.3)
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.title(f"f(x) = {eq['name']}")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_system(system):
    xs = np.linspace(-5, 5, 400)
    ys = np.linspace(-5, 5, 400)
    X, Y = np.meshgrid(xs, ys)

    Z1 = np.vectorize(system["f1"])(X, Y)
    Z2 = np.vectorize(system["f2"])(X, Y)

    plt.figure(figsize=(10, 8))
    c1 = plt.contour(X, Y, Z1, levels=[0], colors="blue", linewidths=2)
    c2 = plt.contour(X, Y, Z2, levels=[0], colors="red", linewidths=2)
    plt.clabel(c1, fmt="f1=0")
    plt.clabel(c2, fmt="f2=0")
    plt.grid(True, alpha=0.3)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(f"Система:\n{system['name']}")
    plt.plot([], [], "b-", linewidth=2, label="Уравнение 1")
    plt.plot([], [], "r-", linewidth=2, label="Уравнение 2")
    plt.legend()
    plt.tight_layout()
    plt.show()


def print_iterations_table(iterations, method_name):
    print(f"  {method_name}")
    if isinstance(iterations, str):
        print(f"  {iterations}")
        return ""
    if not iterations:
        return ""

    headers = list(iterations[0].keys())
    col_w = []
    for h in headers:
        w = len(str(h))
        for row in iterations:
            v = row[h]
            s = str(v) if isinstance(v, int) else f"{v:.6f}"
            w = max(w, len(s))
        col_w.append(w + 1)

    hdr = " | ".join(f"{h:>{w}}" for h, w in zip(headers, col_w))
    sep = "-" * len(hdr)
    print(hdr)
    print(sep)
    table = hdr + "\n" + sep + "\n"

    for row in iterations:
        cells = []
        for h, w in zip(headers, col_w):
            v = row[h]
            cells.append(f"{v:>{w}}" if isinstance(v, int) else f"{v:>{w}.6f}")
        line = " | ".join(cells)
        print(line)
        table += line + "\n"

    return table


def print_system_table(iterations):
    print(f"\n{'=' * 90}")
    print(f"  Метод Ньютона для системы нелинейных уравнений")
    print(f"{'=' * 90}")
    if isinstance(iterations, str):
        print(f"  {iterations}")
        return ""

    hdr = (
        f"{'N':>4} | {'x':>12} | {'y':>12} | "
        f"{'x_new':>12} | {'y_new':>12} | {'|dx|':>12} | {'|dy|':>12}"
    )
    sep = "-" * len(hdr)
    print(hdr)
    print(sep)
    table = hdr + "\n" + sep + "\n"

    for r in iterations:
        line = (
            f"{r['n']:>4} | {r['x']:>12.6f} | {r['y']:>12.6f} | "
            f"{r['x_new']:>12.6f} | {r['y_new']:>12.6f} | "
            f"{r['|dx|']:>12.6f} | {r['|dy|']:>12.6f}"
        )
        print(line)
        table += line + "\n"

    return table


def read_from_file(filename):
    try:
        data = {}
        with open(filename, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if "=" in line:
                    key, val = line.split("=", 1)
                    data[key.strip()] = val.strip()
        return data
    except FileNotFoundError:
        print(f"  Файл '{filename}' не найден")
        return None
    except Exception as e:
        print(f"  Ошибка чтения файла: {e}")
        return None


def save_to_file(filename, text):
    if not filename:
        print("  Имя файла не может быть пустым")
        return False
    if os.path.exists(filename):
        print(f"  Файл '{filename}' уже существует")
        return False
    with open(filename, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(f"  Результаты сохранены в '{filename}'")
    return True


def input_float(prompt):
    while True:
        try:
            return float(input(prompt).replace(",", "."))
        except ValueError:
            print("  Ошибка: введите числовое значение")

def solve_equation():
    print("  Выбор уравнения")
    for i, eq in enumerate(equations):
        print(f"  {i + 1}. f(x) = {eq['name']}")

    while True:
        try:
            idx = int(input("\nНомер уравнения: ")) - 1
            if 0 <= idx < len(equations):
                break
            print("  Некорректный номер")
        except ValueError:
            print("  Введите целое число")

    eq = equations[idx]

    while True:
        print("\n  Ввод исходных данных:")
        print("  1. С клавиатуры")
        print("  2. Из файла")
        inp = input("  Выбор (1/2): ").strip()

        if inp not in ("1", "2"):
            print("  Некорректный выбор, введите 1 или 2")
            continue

        if inp == "2":
            fname = input("  Имя файла: ").strip()
            data = read_from_file(fname)
            if data is None:
                continue
            try:
                a = float(data["a"].replace(",", "."))
                b = float(data["b"].replace(",", "."))
                eps = float(data["eps"].replace(",", "."))
            except (KeyError, ValueError):
                print("  Файл должен содержать a, b, eps (формат: a = значение)")
                continue
        else:
            a = input_float("  Левая граница (a): ")
            b = input_float("  Правая граница (b): ")
            eps = input_float("  Точность (eps): ")

        if eps <= 0:
            print("  Точность должна быть положительной")
            continue

        ok, msg = validate_interval(eq["f"], a, b)
        print(f"\n  {msg}")
        if not ok:
            continue

        break

    plot_equation(eq, a, b)

    while True:
        print("\n  Методы:")
        print("  1. Метод половинного деления")
        print("  2. Метод секущих")
        print("  3. Метод простой итерации")
        m = input("  Номер метода: ").strip()

        if m == "1":
            root, froot, iters = bisection_method(eq["f"], a, b, eps)
            name = "Метод половинного деления"
        elif m == "2":
            root, froot, iters = secant_method(eq["f"], a, b, eps)
            name = "Метод секущих"
        elif m == "3":
            root, froot, iters = simple_iteration_method(eq["f"], eq["df"], a, b, eps)
            name = "Метод простой итерации"
        else:
            print("  Некорректный выбор")
            continue

        if root is None:
            if isinstance(iters, str):
                print(f"\n  {iters}")
            print("  Попробуйте другой метод или измените интервал.")
            continue

        break

    table_text = print_iterations_table(iters, name)

    print(f"\n  Результат:")
    print(f"  Корень:          x = {root:.6f}")
    print(f"  f(x):            f = {froot:.2e}")
    print(f"  Число итераций:  n = {len(iters)}")

    result = (
        f"Уравнение: f(x) = {eq['name']}\n"
        f"Метод: {name}\n"
        f"Интервал: [{a}, {b}], eps = {eps}\n\n"
        f"{table_text}\n"
        f"Корень: x = {root:.6f}\n"
        f"f(x) = {froot:.2e}\n"
        f"Число итераций: {len(iters)}\n"
    )

    print("\n  Сохранить в файл? (1 - нет, 2 - да)")
    if input("  ").strip() == "2":
        while True:
            fname = input("  Имя файла: ").strip()
            if save_to_file(fname, result):
                break

def solve_system():
    print("Уравнения")
    for i, s in enumerate(systems):
        print(f"\n  {i + 1}. {s['name']}")

    while True:
        try:
            idx = int(input("\nНомер системы: ")) - 1
            if 0 <= idx < len(systems):
                break
            print("  Некорректный номер")
        except ValueError:
            print("  Введите целое число")

    system = systems[idx]

    plot_system(system)

    while True:
        print("\n  Начальные приближения:")
        x0 = input_float("  x0 = ")
        y0 = input_float("  y0 = ")
        eps = input_float("  Точность (eps): ")

        if eps <= 0:
            print("  Точность должна быть положительной")
            continue

        x, y, iters = newton_system(system, x0, y0, eps)

        if x is None:
            if isinstance(iters, str):
                print(f"\n  {iters}")
            print("  Попробуйте другие начальные приближения.")
            continue

        break

    table_text = print_system_table(iters)

    f1_val = system["f1"](x, y)
    f2_val = system["f2"](x, y)
    last = iters[-1]

    print(f"\n  Результат:")
    print(f"  x = {x:.6f}")
    print(f"  y = {y:.6f}")
    print(f"  Число итераций: {len(iters)}")
    print(f"\n  Проверка (подстановка в систему):")
    print(f"  f1(x, y) = {f1_val:.2e}")
    print(f"  f2(x, y) = {f2_val:.2e}")
    print(f"\n  Вектор погрешностей:")
    print(f"  |dx| = {last['|dx|']:.2e}")
    print(f"  |dy| = {last['|dy|']:.2e}")

    result = (
        f"Система:\n{system['name']}\n"
        f"Метод Ньютона\n"
        f"x0 = {x0}, y0 = {y0}, eps = {eps}\n\n"
        f"{table_text}\n"
        f"Решение: x = {x:.6f}, y = {y:.6f}\n"
        f"Число итераций: {len(iters)}\n"
        f"f1(x,y) = {f1_val:.2e}\n"
        f"f2(x,y) = {f2_val:.2e}\n"
        f"|dx| = {last['|dx|']:.2e}\n"
        f"|dy| = {last['|dy|']:.2e}\n"
    )

    print("\n  Сохранить в файл? (1 - нет, 2 - да)")
    if input("  ").strip() == "2":
        while True:
            fname = input("  Имя файла: ").strip()
            if save_to_file(fname, result):
                break

def main():
    while True:
        print("Выбор:")
        print("  1. Решение нелинейного уравнения")
        print("  2. Решение системы нелинейных уравнений")
        print("  0. Выход")

        choice = input("\nВыберите: ").strip()

        if choice == "0":
            break
        elif choice == "1":
            solve_equation()
        elif choice == "2":
            solve_system()
        else:
            print("  Некорректный ввод")


if __name__ == "__main__":
    main()
