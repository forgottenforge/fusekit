"""
fusepoint 2.0 — hero examples

Every call returns a FuseResult that leads with the kernel's verdict. Read the
verdict before the score:

1. Server load       — a clean cliff: OK, regime I, one sigma_c with its band
2. ML learning rate  — the knee, with a current operating point
3. Pure noise        — negative control: the kernel refuses (NOT_RESOLVABLE)
4. Noisy curve       — the smoothing decision, shown by the convention sweep
5. Two steps         — regime II: two scales, no averaging
6. Exponential decay — a log dial, a declared profile, a conditional tau
7. Before / After    — the comparison card
8. Scan a table      — every column, one table
"""

import numpy as np
import pandas as pd

from fusepoint import analyze, compare, scan, scan_table
from fusepoint.card import render_scan_table

rng = np.random.default_rng(42)


def banner(title):
    print("\n" + "=" * 64)
    print("  " + title)
    print("=" * 64)


# 1. Server load ------------------------------------------------------------
banner("1. Server load — where does latency spike?")
rq = np.linspace(100, 10000, 100)
lat = 10 + 50 / (1 - np.clip(rq / 7500, 0, 0.98)) + rng.normal(0, 5, 100)
r1 = analyze(rq, lat, current_x=5000, x_name="Concurrent Requests",
             y_name="Response Time (ms)", label="Server Load Test")
print(r1.summary())
r1.save("example_server_load.png")
r1.save_sheet("example_server_load_sheet.png")
r1.to_json("example_server_load.json", include_sweep=True)

# 2. ML learning rate -------------------------------------------------------
banner("2. ML learning rate — where does training explode?")
lr = np.linspace(1e-4, 0.10, 120)
loss = 0.15 + 4.5 / (1 + np.exp(-200 * (lr - 0.04))) + rng.normal(0, 0.03, 120)
r2 = analyze(lr, loss, current_x=0.01, x_name="Learning Rate", y_name="Loss",
             label="ML Learning Rate")
print(r2.headline())
print("  recommendation:", r2.recommendation)
r2.save("example_ml_learning_rate.png")

# 3. Pure noise -------------------------------------------------------------
banner("3. Pure noise — the kernel must refuse")
r3 = analyze(np.linspace(0, 1, 80), rng.normal(5.0, 1.0, 80), label="Random Noise (Control)")
print(r3.headline())
print("  ", r3.verdict_reason[:120], "...")
r3.save("example_noise_control.png")

# 4. Noisy curve: the smoothing decision -----------------------------------
banner("4. Noisy curve — smoothing is a declared decision")
x = np.linspace(0, 10, 120)
y = 1 / (1 + np.exp(-2 * (x - 5))) + rng.normal(0, 0.02, 120)
r4a = analyze(x, y, label="Noisy logistic, kernel_sigma=0.6")
r4b = analyze(x, y, label="Noisy logistic, kernel_sigma=2.4", kernel_sigma=2.4)
print("  kernel_sigma 0.6 ->", r4a.headline())
print("  kernel_sigma 2.4 ->", r4b.headline())
print(r4a.sweep_table().to_string())
r4a.save_sheet("example_noisy_sheet.png")

# 5. Two steps --------------------------------------------------------------
banner("5. Two steps — regime II, two scales")
x5 = np.linspace(0.01, 1.0, 160)
y5 = 0.5 / (1 + np.exp(-(x5 - 0.25) * 40)) + 0.5 / (1 + np.exp(-(x5 - 0.7) * 40))
r5 = analyze(x5, y5, label="Two steps")
print(r5.headline(), "->", [round(v, 3) for v in r5.sigma_c])
r5.save("example_two_steps.png")

# 6. Exponential decay on a log dial ---------------------------------------
banner("6. Exponential decay — log dial, declared profile, conditional tau")
s = np.geomspace(0.1, 100, 200)
O = np.exp(-s / 5.0)
r6 = analyze(s, O, x_name="time", y_name="temperature difference",
             label="Coffee cooling, tau = 5", profile="exponential")
print(r6.headline(), "| dial:", r6.settings["dial"])
print("  tau (declared exponential profile):", round(r6.tau_profile["tau"], 4),
      "| residual", f"{r6.tau_profile['relative_residual']:.2g}", "| certified:", r6.tau_profile["certified"])
r6.save("example_decay.png")

# 7. Before / after ---------------------------------------------------------
banner("7. Before / after")
xp = np.linspace(0, 1, 100)
y_before = 1.0 / (1 + np.exp(-40 * (xp - 0.30))) + rng.normal(0, 0.01, 100)
y_after = 1.0 / (1 + np.exp(-40 * (xp - 0.80))) + rng.normal(0, 0.01, 100)
delta = compare(xp, y_before, xp, y_after, current_x=0.15, kernel_sigma=2.0,
                label_before="Before Fix", label_after="After Fix")
print(delta.summary())
delta.save("example_comparison.png")

# 8. Scan a table -----------------------------------------------------------
banner("8. Scan a table — one row per column")
df = pd.DataFrame({
    "concurrent_requests": rq,
    "response_time_ms": lat,
    "cpu_percent": 5 + 90 / (1 + np.exp(-0.002 * (rq - 6000))) + rng.normal(0, 2, 100),
    "memory_mb": 20 + 0.005 * rq + rng.normal(0, 3, 100),
})
results = scan(df)
print(scan_table(results).to_string(index=False))
fig = render_scan_table(results, title="FUSE scan — server metrics")
fig.savefig("example_scan_table.png", dpi=150, facecolor=fig.get_facecolor())

print("\nDone. PNG cards, a sheet and a JSON were written next to this script.")
