import csv
import math
import matplotlib.pyplot as plt
import numpy as np

# --- Plot 1: Strong Scaling & Amdahl's Law (matching Project 2 style) ---
rows = []
with open("results/timings.csv") as fh:
  for r in csv.DictReader(fh):
    rows.append({k: float(v) for k, v in r.items()})

cores = sorted(set(int(r["cores"]) for r in rows))
means, stds = [], []
for c in cores:
  vals = [r["total_time"] for r in rows if int(r["cores"]) == c]
  m = sum(vals) / len(vals)
  s = (
      math.sqrt(sum((x - m) ** 2 for x in vals) / (len(vals) - 1))
      if len(vals) > 1
      else 0.0
  )
  means.append(m)
  stds.append(s)

t1 = means[0]
speedups = [t1 / m for m in means]
speedup_stds = [sp * (s / m) for sp, s, m in zip(speedups, stds, means)]

c1_rows = [r for r in rows if int(r["cores"]) == 1]
f = sum(r["compute_time"] for r in c1_rows) / sum(
    r["total_time"] for r in c1_rows
)

p_smooth = np.linspace(1, max(cores), 300)
amdahl_smooth = 1.0 / ((1.0 - f) + f / p_smooth)

plt.figure(figsize=(8, 5.2), dpi=300)
plt.plot(
    p_smooth,
    p_smooth,
    "k--",
    linewidth=1.5,
    label="Ideal Linear Speedup ($S(p) = p$)",
)
plt.plot(
    p_smooth,
    amdahl_smooth,
    "r-.",
    linewidth=1.8,
    label=f"Amdahl's Law Prediction ($f = {f:.5f}$)",
)
plt.errorbar(
    cores,
    speedups,
    yerr=speedup_stds,
    fmt="o-",
    color="#00274C",
    ecolor="#FFCB05",
    elinewidth=2,
    capsize=4,
    linewidth=2,
    markersize=7,
    label="Measured Speedup (Great Lakes, Mean ± SD)",
)

total_sims = int(c1_rows[0]["total_sims"])
plt.xlabel("Number of CPU Cores ($p$)", fontsize=11)
plt.ylabel("Speedup $S(p) = T(1) / T(p)$", fontsize=11)
plt.title(
    f"Strong Scaling Performance: 2D Free-Fall & Drag (N = {total_sims:,})",
    fontsize=12,
    fontweight="bold",
)
plt.xticks(cores)
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(frameon=True, fontsize=9.5)
plt.tight_layout()
plt.savefig("results/speedup_plot.png")
plt.close()
print("Saved results/speedup_plot.png successfully!")

# --- Plot 2: 2D Physics Results (Range vs. Mass & 2D Drag Coupling) ---
sim_rows = []
with open("results/free_fall_2d_results.csv") as fh:
  for r in csv.DictReader(fh):
    sim_rows.append({k: float(v) for k, v in r.items()})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=300)

# Left panel: Horizontal Range vs. Mass at v0=100 m/s, angle=30 deg
for d in [0.01, 0.05, 0.1, 0.2]:
  subset = sorted(
      [
          r
          for r in sim_rows
          if r["drag_coef"] == d and r["v0"] == 100.0 and abs(r["angle_rad"] - 0.5236) < 0.01
      ],
      key=lambda x: x["mass"],
  )
  if subset:
    ax1.plot(
        [r["mass"] for r in subset],
        [r["range_x"] for r in subset],
        linewidth=2,
        label=f"drag = {d}",
    )

ax1.set_title(
    "Horizontal Range vs. Mass ($v_0=100$ m/s, $\\theta=30^\\circ$)",
    fontsize=11,
    fontweight="bold",
)
ax1.set_xlabel("Mass (kg)", fontsize=10)
ax1.set_ylabel("Horizontal Range (m)", fontsize=10)
ax1.grid(True, linestyle=":", alpha=0.6)
ax1.legend(frameon=True, fontsize=9)

# Right panel: Fall Time vs. Initial Horizontal Speed (angle=0 deg) demonstrating 2D drag coupling
unique_masses = sorted(set(r["mass"] for r in sim_rows))
sample_mass = unique_masses[len(unique_masses) // 4]
for d in [0.01, 0.05, 0.1, 0.2]:
  subset = sorted(
      [
          r
          for r in sim_rows
          if r["mass"] == sample_mass
          and r["drag_coef"] == d
          and abs(r["angle_rad"] - 0.0) < 0.01
      ],
      key=lambda x: x["v0"],
  )
  if subset:
    ax2.plot(
        [r["v0"] for r in subset],
        [r["fall_time"] for r in subset],
        marker="o",
        linewidth=2,
        label=f"drag = {d}",
    )

ax2.set_title(
    f"2D Drag Coupling: Fall Time vs. $v_0$ (m={sample_mass:.1f} kg,"
    " $\\theta=0^\\circ$)",
    fontsize=11,
    fontweight="bold",
)
ax2.set_xlabel("Initial Horizontal Speed $v_0$ (m/s)", fontsize=10)
ax2.set_ylabel("Time to Ground (s)", fontsize=10)
ax2.grid(True, linestyle=":", alpha=0.6)
ax2.legend(frameon=True, fontsize=9)

plt.tight_layout()
plt.savefig("results/physics_plot.png")
plt.close()
print("Saved results/physics_plot.png successfully!")