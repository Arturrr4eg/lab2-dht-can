"""Анализ результатов ЛР2: таблицы (results/summary.json, summary.csv) и графики (figures/)."""
import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RES, FIG = "results", "figures"
os.makedirs(FIG, exist_ok=True)

COL = {"can": "#257de0", "pingpong": "#f47230"}
NAME = {"can": "CAN (d=4)", "pingpong": "Ping-pong"}
EXPS = [("stable", "Эксп. 1: стабильная сеть"), ("churn", "Эксп. 2: churn"),
        ("churn_mass", "Эксп. 3: churn + отказ 4 %")]
ALGOS = ["can", "pingpong"]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 160, "lines.linewidth": 2,
})


def load(sc, algo, tag=None):
    name = f"{sc}_{algo}" + (f"_{tag}" if tag else "")
    d = dict(np.load(os.path.join(RES, name + ".npz")))
    d["meta"] = json.load(open(os.path.join(RES, name + ".json"), encoding="utf-8"))
    return d


def binned(t, v, t0, t1, w):
    edges = np.arange(t0, t1 + 1e-9, w)
    idx = np.digitize(t, edges) - 1
    out = np.full(len(edges) - 1, np.nan)
    for i in range(len(out)):
        m = idx == i
        if m.any():
            out[i] = v[m].mean()
    return edges[:-1] + w / 2, out


def recovery_time(d, w=10.0, horizon=60.0):
    """Время возврата к норме после массового отказа.
    (а) по запросам: окна по w с; норма = базовый уровень за 300 с до отказа − 2σ;
        восстановление — начало первого окна после минимума, где успешность ≥ нормы;
    (б) по доле «осиротевшего» пространства ключей (тики 1 с): первый момент, когда
        доля вернулась к уровню ≤ базовый + 2σ."""
    mt = d["meta"]["mass_t"]
    t, ok = d["q_t"], d["q_ok"].astype(float)
    cb, rb = binned(t, ok, mt - 300, mt, w)
    base, sd = np.nanmean(rb), np.nanstd(rb)
    thr = base - 2 * sd
    ca, ra = binned(t, ok, mt, mt + horizon, w)
    imin = int(np.nanargmin(ra[:3]))
    good = [i for i in range(imin, len(ra)) if ra[i] >= thr]
    rec = (good[0] * w) if good else horizon
    tt, orp = d["tk_t"], d["tk_orphan"]
    mb = (tt >= mt - 300) & (tt < mt)
    othr = orp[mb].mean() + 2 * orp[mb].std()
    ma = np.where((tt >= mt) & (orp <= othr))[0]
    orec = float(tt[ma[0]] - mt) if len(ma) else horizon
    return dict(baseline=base, thr=thr, dip=float(np.nanmin(ra)), recovery_s=rec,
                orphan_base=float(orp[mb].mean()), orphan_peak=float(orp[(tt >= mt) & (tt < mt + 5)].max()),
                orphan_recovery_s=orec,
                structural_s=(d["meta"]["mass_repair_done"] or mt) - mt)


def stats(d):
    ok = d["q_ok"]
    h, lat, msg = d["q_hops"][ok], d["q_lat"][ok] * 1000, d["q_msgs"][ok]
    tick = d["meta"]["cfg"]["tick"]
    per = d["tk_periodic"] / d["tk_alive"] / tick
    ev = d["tk_event"] / d["tk_alive"] / tick
    m = d["tk_t"] >= d["meta"]["cfg"]["t_warmup"]
    s = dict(
        n=int(len(ok)), success=float(ok.mean() * 100),
        hops_mean=float(h.mean()), hops_std=float(h.std()), hops_med=float(np.median(h)),
        hops_p95=float(np.percentile(h, 95)), hops_max=int(h.max()),
        lat_mean=float(lat.mean()), lat_std=float(lat.std()), lat_med=float(np.median(lat)),
        lat_p95=float(np.percentile(lat, 95)),
        msgs_mean=float(msg.mean()), msgs_std=float(msg.std()),
        msgs_all_mean=float(d["q_msgs"].mean()),
        state_mean=float(d["final_states"].mean()), state_std=float(d["final_states"].std()),
        state_max=int(d["final_states"].max()),
        maint_total=float((per + ev)[m].mean()), maint_periodic=float(per[m].mean()),
        maint_event=float(ev[m].mean()),
        alive_mean=float(d["tk_alive"][m].mean()),
    )
    r = d["repair"]
    if len(r):
        s["repair_mean"] = float(r[:, 1].mean())
        s["repair_std"] = float(r[:, 1].std())
        s["n_failures"] = int(len(r))
    why = d["q_why"][~ok]
    s["fail_reasons"] = {str(k): int((why == k).sum()) for k in np.unique(why)}
    return s


data = {sc: {a: load(sc, a) for a in ALGOS} for sc, _ in EXPS}
summary = {sc: {a: stats(data[sc][a]) for a in ALGOS} for sc, _ in EXPS}
for a in ALGOS:
    summary["churn_mass"][a].update(recovery_time(data["churn_mass"][a]))

# повторы эксперимента 3 (5 seed)
seeds = {a: [data["churn_mass"][a]] + [load("churn_mass", a, f"s{s}") for s in (101, 202, 303, 404)]
         for a in ALGOS}
rep = {}
for a in ALGOS:
    rr = [recovery_time(d) for d in seeds[a]]
    st = [stats(d) for d in seeds[a]]
    rep[a] = dict(
        recovery=[r["recovery_s"] for r in rr], orphan=[r["orphan_recovery_s"] for r in rr],
        structural=[r["structural_s"] for r in rr],
        dip=[r["dip"] * 100 for r in rr], baseline=[r["baseline"] * 100 for r in rr],
        success=[s["success"] for s in st], hops=[s["hops_mean"] for s in st],
        lat=[s["lat_mean"] for s in st], msgs=[s["msgs_mean"] for s in st],
        maint=[s["maint_total"] for s in st])
summary["seeds"] = rep

# CAN: зависимость от размерности
dims = {}
for dd in [2, 3, 4, 5, 6, 8]:
    d = data["stable"]["can"] if dd == 4 else load("stable", "can", f"d{dd}")
    s = stats(d)
    dims[dd] = dict(hops=s["hops_mean"], hops_std=s["hops_std"], state=s["state_mean"],
                    lat=s["lat_mean"], theory=dd / 4 * 1100 ** (1 / dd))
summary["dims"] = dims

with open(os.path.join(RES, "summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
with open(os.path.join(RES, "summary.csv"), "w", newline="", encoding="utf-8") as f:
    keys = [k for k in summary["churn"]["can"] if k != "fail_reasons"]
    w = csv.writer(f)
    w.writerow(["experiment", "algo"] + keys)
    for sc, _ in EXPS:
        for a in ALGOS:
            w.writerow([sc, a] + [summary[sc][a].get(k, "") for k in keys])


# ---------------------------------------------------------------- графики
def legend_handles(ax):
    ax.legend(loc="best")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)


# 1. Распределение числа хопов
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for ax, (sc, title) in zip(axs, EXPS):
    mx = max(int(data[sc][a]["q_hops"][data[sc][a]["q_ok"]].max()) for a in ALGOS)
    x = np.arange(0, mx + 1)
    for k, a in enumerate(ALGOS):
        h = data[sc][a]["q_hops"][data[sc][a]["q_ok"]]
        p = np.bincount(h, minlength=mx + 1)[: mx + 1] / len(h) * 100
        ax.bar(x + (k - 0.5) * 0.4, p, 0.38, color=COL[a], label=NAME[a])
    ax.set_title(title, color=INK)
    ax.set_xlabel("Число хопов")
    ax.set_xticks(x)
axs[0].set_ylabel("Доля успешных поисков, %")
axs[0].legend()
save(fig, "01_hops_hist.png")

# 2. Boxplot числа хопов и задержки
for key, fname, ylabel, scale in [("q_hops", "02_hops_box.png", "Число хопов", 1),
                                  ("q_lat", "03_latency_box.png", "Задержка поиска, мс", 1000)]:
    fig, ax = plt.subplots(figsize=(9, 4))
    pos, vals, cols = [], [], []
    for i, (sc, _) in enumerate(EXPS):
        for k, a in enumerate(ALGOS):
            d = data[sc][a]
            vals.append(d[key][d["q_ok"]] * scale)
            pos.append(i * 3 + k)
            cols.append(COL[a])
    bp = ax.boxplot(vals, positions=pos, widths=0.7, patch_artist=True, showfliers=False, whis=(5, 95),
                    showmeans=True, meanprops=dict(marker="o", markerfacecolor="white",
                                                   markeredgecolor=INK, markersize=6),
                    medianprops=dict(color=INK, linewidth=1.5))
    for b, c in zip(bp["boxes"], cols):
        b.set_facecolor(c)
        b.set_edgecolor(c)
    ax.set_xticks([0.5, 3.5, 6.5])
    ax.set_xticklabels([t for _, t in EXPS])
    ax.set_ylabel(ylabel)
    ax.legend([bp["boxes"][0], bp["boxes"][1]], [NAME[a] for a in ALGOS], loc="lower center",
              bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.set_xlabel("Ящик — квартили, линия — медиана, ○ — среднее, усы — 5-й и 95-й перцентили",
                  fontsize=9, color=INK2)
    bp_w = [w for w in bp["whiskers"]]
    save(fig, fname)

# 3. Сообщения на поиск (лог. шкала)
fig, ax = plt.subplots(figsize=(9, 4))
x = np.arange(3)
for k, a in enumerate(ALGOS):
    v = [summary[sc][a]["msgs_mean"] for sc, _ in EXPS]
    e = [summary[sc][a]["msgs_std"] for sc, _ in EXPS]
    ax.bar(x + (k - 0.5) * 0.38, v, 0.36, color=COL[a], label=NAME[a], yerr=e,
           error_kw=dict(ecolor=INK2, capsize=3, lw=1))
    for xi, vi in zip(x, v):
        ax.text(xi + (k - 0.5) * 0.38, vi * 1.6, f"{vi:.1f}" if vi < 100 else f"{vi:.0f}",
                ha="center", va="bottom", fontsize=9, color=INK)
ax.set_yscale("log")
ax.set_ylim(1, 3e4)
ax.set_xticks(x)
ax.set_xticklabels([t for _, t in EXPS])
ax.set_ylabel("Сообщений на успешный поиск (лог.)")
ax.legend(loc="upper right")
save(fig, "04_msgs_per_lookup.png")

# 4. Размер таблицы маршрутизации (эксп. 1)
fig, ax = plt.subplots(figsize=(8, 3.8))
mx = max(int(data["stable"][a]["final_states"].max()) for a in ALGOS)
x = np.arange(0, mx + 1)
for k, a in enumerate(ALGOS):
    s = data["stable"][a]["final_states"]
    p = np.bincount(s, minlength=mx + 1) / len(s) * 100
    ax.bar(x + (k - 0.5) * 0.4, p, 0.38, color=COL[a],
           label=f"{NAME[a]}: среднее {s.mean():.2f}")
ax.set_xlabel("Записей в таблице маршрутизации узла")
ax.set_ylabel("Доля узлов, %")
ax.legend()
save(fig, "05_state_size.png")

# 5. Временные ряды для эксп. 2 и 3: успешность, хопы, задержка, трафик
W = 20.0
for sc, title in EXPS:
    fig, axs = plt.subplots(2, 2, figsize=(12, 6.5), sharex=True)
    for a in ALGOS:
        d = data[sc][a]
        t0, t1 = d["meta"]["cfg"]["t_warmup"], d["meta"]["cfg"]["t_warmup"] + d["meta"]["cfg"]["t_measure"]
        ok = d["q_ok"]
        c, r = binned(d["q_t"], ok.astype(float) * 100, t0, t1, W)
        axs[0, 0].plot(c - t0, r, color=COL[a], label=NAME[a])
        c, r = binned(d["q_t"][ok], d["q_hops"][ok].astype(float), t0, t1, W)
        axs[0, 1].plot(c - t0, r, color=COL[a])
        c, r = binned(d["q_t"][ok], d["q_lat"][ok] * 1000, t0, t1, W)
        axs[1, 0].plot(c - t0, r, color=COL[a])
        c, r = binned(d["q_t"][ok], d["q_msgs"][ok].astype(float), t0, t1, W)
        axs[1, 1].plot(c - t0, r, color=COL[a])
    axs[0, 0].set_ylabel("Успешные поиски, %")
    axs[0, 1].set_ylabel("Среднее число хопов")
    axs[1, 0].set_ylabel("Средняя задержка, мс")
    axs[1, 1].set_ylabel("Сообщений на поиск (лог.)")
    axs[1, 1].set_yscale("log")
    axs[0, 0].legend(loc="lower left")
    for ax in axs.flat:
        if data[sc]["can"]["meta"]["mass_t"]:
            ax.axvline(data[sc]["can"]["meta"]["cfg"]["mass_fail_at"], color=INK2, ls="--", lw=1)
    for ax in axs[1]:
        ax.set_xlabel("Время моделирования, с (окна по 20 с)")
    fig.suptitle(title, color=INK)
    save(fig, f"06_timeseries_{sc}.png")

# 6. Стоимость поддержки во времени
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for ax, (sc, title) in zip(axs, EXPS):
    for a in ALGOS:
        d = data[sc][a]
        tick, t0 = d["meta"]["cfg"]["tick"], d["meta"]["cfg"]["t_warmup"]
        m = d["tk_t"] >= t0
        tot = (d["tk_periodic"] + d["tk_event"]) / d["tk_alive"] / tick
        # сглаживание скользящим средним по 10 тикам (10 с)
        k = 10
        sm = np.convolve(tot[m], np.ones(k) / k, mode="valid")
        ax.plot(d["tk_t"][m][k - 1:] - t0, sm, color=COL[a], label=NAME[a])
        if d["meta"]["mass_t"]:
            ax.axvline(d["meta"]["cfg"]["mass_fail_at"], color=INK2, ls="--", lw=1)
    ax.set_title(title, color=INK)
    ax.set_xlabel("Время, с")
    ax.set_ylim(0, 3.0)
axs[0].set_ylabel("Служебных сообщений / узел / с")
axs[0].legend(loc="lower right")
save(fig, "07_maintenance_time.png")

# 7. Стоимость поддержки: столбцы (периодическая + событийная)
fig, ax = plt.subplots(figsize=(9, 4))
x = np.arange(3)
for k, a in enumerate(ALGOS):
    per = [summary[sc][a]["maint_periodic"] for sc, _ in EXPS]
    ev = [summary[sc][a]["maint_event"] for sc, _ in EXPS]
    xx = x + (k - 0.5) * 0.38
    ax.bar(xx, per, 0.36, color=COL[a], label=f"{NAME[a]}: периодические")
    ax.bar(xx, ev, 0.36, bottom=np.array(per), color=COL[a], alpha=0.45, hatch="//",
           edgecolor="white", label=f"{NAME[a]}: вход/отказы")
    for xi, p_, e_ in zip(xx, per, ev):
        ax.text(xi, p_ + e_ + 0.03, f"{p_ + e_:.2f}", ha="center", va="bottom", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels([t for _, t in EXPS])
ax.set_ylabel("Служебных сообщений / узел / с")
ax.legend(ncol=2, fontsize=8, loc="upper left")
ax.set_ylim(0, max(summary[sc][a]["maint_total"] for sc, _ in EXPS for a in ALGOS) * 1.35)
save(fig, "08_maintenance_bar.png")

# 8. Восстановление после массового отказа (эксп. 3, крупно)
fig, axs = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
for a in ALGOS:
    d = data["churn_mass"][a]
    mt = d["meta"]["mass_t"]
    c, r = binned(d["q_t"], d["q_ok"].astype(float) * 100, mt - 120, mt + 120, 10.0)
    axs[0].plot(c - mt, r, color=COL[a], marker="o", ms=4, label=NAME[a])
    rt = summary["churn_mass"][a]
    axs[0].axhline(rt["thr"] * 100, color=COL[a], lw=1, ls=":")
m = (data["churn_mass"]["can"]["tk_t"] >= mt - 120) & (data["churn_mass"]["can"]["tk_t"] <= mt + 120)
for a in ALGOS:
    d = data["churn_mass"][a]
    axs[1].plot(d["tk_t"][m] - mt, d["tk_orphan"][m] * 100, color=COL[a], lw=1.5)
axs[1].set_ylabel("Ключи на отказавших\nузлах, %")
for ax in axs:
    ax.axvline(0, color=INK2, ls="--", lw=1)
axs[0].set_ylabel("Успешные поиски, % (окна 10 с)")
axs[0].legend(loc="lower right")
axs[0].set_title("Пунктир — порог «нормы» (базовый уровень − 2σ)", fontsize=9, color=INK2)
axs[1].set_xlabel("Время относительно массового отказа 4 % узлов, с")
save(fig, "09_recovery.png")

# 9. Время восстановления по 5 seed
fig, ax = plt.subplots(figsize=(9, 3.8))
for k, a in enumerate(ALGOS):
    for j, key in enumerate(["recovery", "orphan", "structural"]):
        v = np.array(rep[a][key])
        xx = j + (k - 0.5) * 0.38
        ax.bar(xx, v.mean(), 0.36, color=COL[a], yerr=v.std(), capsize=3,
               error_kw=dict(ecolor=INK2, lw=1), label=NAME[a] if j == 0 else None)
        ax.scatter(np.full(len(v), xx), v, color=INK, s=10, zorder=3)
        ax.text(xx, v.mean() + v.std() + 0.4, f"{v.mean():.1f}", ha="center", fontsize=9)
ax.set_xticks([0, 1, 2])
ax.set_xticklabels(["По успешности\nзапросов (окна 10 с)", "По доле недоступных\nключей (шаг 1 с)",
                    "Все отказы обнаружены\n(структурное)"])
ax.set_ylabel("Время восстановления, с")
ax.legend()
save(fig, "10_recovery_seeds.png")

# 10. Успешность поиска по экспериментам
fig, ax = plt.subplots(figsize=(8, 3.8))
x = np.arange(3)
for k, a in enumerate(ALGOS):
    v = [summary[sc][a]["success"] for sc, _ in EXPS]
    ax.bar(x + (k - 0.5) * 0.38, v, 0.36, color=COL[a], label=NAME[a])
    for xi, vi in zip(x, v):
        ax.text(xi + (k - 0.5) * 0.38, vi + 0.05, f"{vi:.2f}", ha="center", va="bottom", fontsize=9)
ax.set_ylim(95, 100.6)
ax.set_xticks(x)
ax.set_xticklabels([t for _, t in EXPS])
ax.set_ylabel("Успешные поиски, %")
ax.legend(loc="lower left")
save(fig, "11_success.png")

# 11. CAN: влияние размерности d
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
ds = sorted(dims)
axs[0].plot(ds, [dims[d]["hops"] for d in ds], color=COL["can"], marker="o", label="Симуляция")
axs[0].plot(ds, [dims[d]["theory"] for d in ds], color=INK2, ls="--", marker="s", ms=5,
            label="Теория (d/4)·n^(1/d)")
axs[0].set_xlabel("Размерность d")
axs[0].set_ylabel("Среднее число хопов")
axs[0].legend()
axs[1].plot(ds, [dims[d]["state"] for d in ds], color=COL["can"], marker="o", label="Симуляция")
axs[1].plot(ds, [2 * d for d in ds], color=INK2, ls="--", marker="s", ms=5, label="Теория 2d")
axs[1].set_xlabel("Размерность d")
axs[1].set_ylabel("Размер таблицы маршрутизации")
axs[1].legend()
save(fig, "12_can_dims.png")

# 12. Число живых узлов (эксп. 2-3)
fig, ax = plt.subplots(figsize=(9, 3.2))
for sc, title, ls in [("churn", "Эксп. 2", "-"), ("churn_mass", "Эксп. 3", "-")]:
    d = data[sc]["can"]
    t0 = d["meta"]["cfg"]["t_warmup"]
    m = d["tk_t"] >= t0
    ax.plot(d["tk_t"][m] - t0, d["tk_alive"][m], color=INK if sc == "churn" else COL["can"], lw=1.5,
            label=title)
ax.set_xlabel("Время, с")
ax.set_ylabel("Активных узлов")
ax.legend()
save(fig, "13_alive.png")

print(json.dumps({sc: {a: {k: (round(v, 3) if isinstance(v, float) else v)
                           for k, v in summary[sc][a].items()} for a in ALGOS} for sc, _ in EXPS},
                 ensure_ascii=False, indent=1))
print(json.dumps(rep, indent=1))
print(json.dumps(dims, indent=1))
