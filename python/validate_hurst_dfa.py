import numpy as np

from hurst_dfa import dfa, fractional_gaussian_noise

rng = np.random.default_rng(2028)
reps = 500

print(f"{'N':>5} {'True H':>6} {'Setting':>8} {'Bias':>8} "
      f"{'SD':>8} {'RMSE':>8} {'P05':>8} {'P95':>8}")

for n in (126, 252, 504):
    settings = {"default": None}
    if n > 126:
        settings["common"] = 31

    for true_h in (0.3, 0.5, 0.7):
        estimates = {name: np.empty(reps) for name in settings}

        for i in range(reps):
            series = fractional_gaussian_noise(n, true_h, rng)
            for name, max_window in settings.items():
                estimates[name][i] = dfa(series, max_window=max_window)[0]

        for name, values in estimates.items():
            errors = values - true_h
            p05, p95 = np.quantile(values, [0.05, 0.95])
            print(
                f"{n:5d} {true_h:6.1f} {name:>8} {errors.mean():+8.4f} "
                f"{values.std(ddof=1):8.4f} {np.sqrt(np.mean(errors**2)):8.4f} "
                f"{p05:8.4f} {p95:8.4f}"
            )