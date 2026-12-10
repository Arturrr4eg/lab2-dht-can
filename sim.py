"""
ЛР2. Распределённый поиск: дискретно-событийный симулятор CAN и базового
алгоритма ping-pong (Gnutella-подобный flooding с Ping/Pong).

Вариант 37: CAN, N = 1100 узлов, массовый отказ 4 % узлов, 19 200 запросов.

Запуск одного прогона:
    python sim.py --algo can --scenario churn_mass --out results
Все прогоны сразу: python run_all.py
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import os
import random
import time
from dataclasses import dataclass, asdict, field

import numpy as np

INF = float("inf")


# ----------------------------------------------------------------------------
# Конфигурация
# ----------------------------------------------------------------------------
@dataclass
class Config:
    n_nodes: int = 1100            # число узлов (вариант)
    n_queries: int = 19200         # число lookup-запросов на конфигурацию (вариант)
    mass_fail_frac: float = 0.04   # доля узлов, отказывающих одновременно (вариант)
    can_dims: int = 4              # размерность пространства CAN
    n_keys: int = 10000            # каталог ключей
    t_warmup: float = 60.0         # разогрев, с (запросы не генерируются)
    t_measure: float = 1200.0      # окно измерений, с (20 минут)
    mass_fail_at: float = 600.0    # момент массового отказа от начала окна измерений, с
    mean_lifetime: float = 450.0   # среднее время жизни узла при churn, с (7.5 мин)
    hb_period: float = 5.0         # период heartbeat / update / ping, с
    hb_misses: int = 2             # число пропущенных heartbeat до признания отказа
    rpc_timeout: float = 0.5       # тайм-аут ожидания ответа соседа (CAN), с
    lookup_timeout: float = 5.0    # общий тайм-аут поиска, с
    max_hops: int = 128
    lat_base: float = 0.010        # базовая задержка канала, с
    lat_scale: float = 0.120       # задержка на единицу евклидова расстояния, с
    pp_connect: int = 3            # ping-pong: число соединений при входе (средняя степень ~6)
    pp_min_degree: int = 5         # ping-pong: минимальная степень, ниже — переподключение
    pp_ttl: int = 7                # ping-pong: TTL запроса (как в Gnutella)
    tick: float = 1.0              # период сбора временных рядов, с


SCENARIOS = {
    "stable": dict(churn=False, mass=False),
    "churn": dict(churn=True, mass=False),
    "churn_mass": dict(churn=True, mass=True),
}


# ----------------------------------------------------------------------------
# Общая часть: узлы, задержки, трасса событий
# ----------------------------------------------------------------------------
class Underlay:
    """Модель задержек: узлы случайно размещены на плоскости [0,1]^2,
    задержка канала = lat_base + lat_scale * евклидово расстояние."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.xy: dict[int, tuple[float, float]] = {}

    def add(self, nid, xy):
        self.xy[nid] = xy

    def lat(self, a, b):
        xa, ya = self.xy[a]
        xb, yb = self.xy[b]
        return self.cfg.lat_base + self.cfg.lat_scale * math.hypot(xa - xb, ya - yb)


def build_trace(cfg: Config, scenario: str, seed: int):
    """Генерирует трассу, общую для обоих алгоритмов: моменты входа/отказа
    узлов, координаты, моменты и ключи запросов."""
    rng = random.Random(seed)
    sc = SCENARIOS[scenario]
    t_end = cfg.t_warmup + cfg.t_measure
    nodes = []  # (nid, xy, t_join, t_death)
    for nid in range(cfg.n_nodes):
        death = rng.expovariate(1.0 / cfg.mean_lifetime) if sc["churn"] else INF
        nodes.append((nid, (rng.random(), rng.random()), -1.0, death))
    nid = cfg.n_nodes
    if sc["churn"]:
        rate = cfg.n_nodes / cfg.mean_lifetime  # поток входов уравновешивает уходы
        t = rng.expovariate(rate)
        while t < t_end:
            nodes.append((nid, (rng.random(), rng.random()), t,
                          t + rng.expovariate(1.0 / cfg.mean_lifetime)))
            nid += 1
            t += rng.expovariate(rate)
    q_times = sorted(rng.uniform(cfg.t_warmup, t_end) for _ in range(cfg.n_queries))
    q_keys = [rng.randrange(cfg.n_keys) for _ in range(cfg.n_queries)]
    mass_t = cfg.t_warmup + cfg.mass_fail_at if sc["mass"] else None
    return nodes, q_times, q_keys, mass_t


# ----------------------------------------------------------------------------
# CAN
# ----------------------------------------------------------------------------
class Zone:
    __slots__ = ("lo", "hi", "depth", "parent", "children", "owner", "nbrs")

    def __init__(self, lo, hi, depth, parent):
        self.lo = lo
        self.hi = hi
        self.depth = depth
        self.parent = parent
        self.children = None
        self.owner = None
        self.nbrs: set[Zone] = set()

    def volume(self):
        v = 1.0
        for a, b in zip(self.lo, self.hi):
            v *= b - a
        return v

    def contains(self, p):
        for i, x in enumerate(p):
            if not (self.lo[i] <= x < self.hi[i]):
                return False
        return True


def zones_adjacent(a: Zone, b: Zone, d: int) -> bool:
    """Зоны-соседи в CAN: пересекаются по d-1 координатам и соприкасаются по одной
    (пространство — тор [0,1)^d)."""
    abut = 0
    for i in range(d):
        alo, ahi, blo, bhi = a.lo[i], a.hi[i], b.lo[i], b.hi[i]
        if alo < bhi and blo < ahi:
            continue
        if ahi == blo or bhi == alo or (ahi == 1.0 and blo == 0.0) or (bhi == 1.0 and alo == 0.0):
            abut += 1
            if abut > 1:
                return False
        else:
            return False
    return abut == 1


def tdist(a, b):
    x = abs(a - b)
    return x if x < 0.5 else 1.0 - x


def zone_dist2(z: Zone, p) -> float:
    """Квадрат расстояния на торе от точки p до ближайшей точки зоны z."""
    s = 0.0
    lo, hi = z.lo, z.hi
    for i, x in enumerate(p):
        if lo[i] <= x < hi[i]:
            continue
        a = tdist(x, lo[i])
        b = tdist(x, hi[i])
        m = a if a < b else b
        s += m * m
    return s


def center_dist2(z: Zone, p) -> float:
    s = 0.0
    for i, x in enumerate(p):
        m = tdist(x, (z.lo[i] + z.hi[i]) * 0.5)
        s += m * m
    return s


class CAN:
    name = "CAN"

    def __init__(self, cfg: Config, under: Underlay, alive: dict, rng: random.Random, key_rng_seed: int):
        self.cfg = cfg
        self.d = cfg.can_dims
        self.u = under
        self.alive = alive
        self.rng = rng
        krng = random.Random(key_rng_seed)
        # хеш ключа -> точка в d-мерном пространстве
        self.key_pt = [tuple(krng.random() for _ in range(self.d)) for _ in range(cfg.n_keys)]
        self.root = Zone([0.0] * self.d, [1.0] * self.d, 0, None)
        self.zones: dict[int, list[Zone]] = {}
        self.suspects: dict[int, set] = {}
        self.maint_msgs = 0  # событийные служебные сообщения (вход, takeover)

    # --- структура зон ---
    def find_leaf(self, p) -> Zone:
        z = self.root
        while z.children is not None:
            dim = z.depth % self.d
            mid = (z.lo[dim] + z.hi[dim]) * 0.5
            z = z.children[0] if p[dim] < mid else z.children[1]
        return z

    def _split(self, z: Zone, keep_owner, new_owner, p_new):
        d = self.d
        dim = z.depth % d
        mid = (z.lo[dim] + z.hi[dim]) * 0.5
        lo1, hi1 = list(z.lo), list(z.hi)
        lo2, hi2 = list(z.lo), list(z.hi)
        hi1[dim] = mid
        lo2[dim] = mid
        a = Zone(lo1, hi1, z.depth + 1, z)
        b = Zone(lo2, hi2, z.depth + 1, z)
        z.children = [a, b]
        z.owner = None
        new_z, old_z = (a, b) if p_new[dim] < mid else (b, a)
        new_z.owner, old_z.owner = new_owner, keep_owner
        a.nbrs.add(b)
        b.nbrs.add(a)
        for n in z.nbrs:
            n.nbrs.discard(z)
            for c in (a, b):
                if zones_adjacent(n, c, d):
                    n.nbrs.add(c)
                    c.nbrs.add(n)
        z.nbrs = set()
        zl = self.zones[keep_owner]
        zl[zl.index(z)] = old_z
        self.zones[new_owner] = [new_z]

    def _merge(self, parent: Zone, owner):
        a, b = parent.children
        nb = (a.nbrs | b.nbrs) - {a, b}
        for n in nb:
            n.nbrs.discard(a)
            n.nbrs.discard(b)
            n.nbrs.add(parent)
        parent.nbrs = nb
        parent.children = None
        parent.owner = owner
        for z in (a, b):
            if z.owner is not None and z in self.zones.get(z.owner, ()):
                self.zones[z.owner].remove(z)
        self.zones[owner].append(parent)

    def neighbor_nodes(self, nid):
        s = set()
        for z in self.zones[nid]:
            for n in z.nbrs:
                s.add(n.owner)
        s.discard(nid)
        return s

    def state_size(self, nid):
        return len(self.neighbor_nodes(nid))

    # --- маршрутизация (жадный поиск по соседним зонам) ---
    def route(self, src, p):
        cfg = self.cfg
        target = self.find_leaf(p)
        cur, hops, lat, msgs = src, 0, 0.0, 0
        visited = {src}
        while True:
            if target.owner == cur:
                return True, hops, lat, msgs, cur, ""
            if lat > cfg.lookup_timeout or hops >= cfg.max_hops:
                return False, hops, lat, msgs, cur, "timeout"
            sus = self.suspects[cur]
            cands = []
            for z in self.zones[cur]:
                for nz in z.nbrs:
                    o = nz.owner
                    if o == cur or o in visited or o in sus:
                        continue
                    cands.append((zone_dist2(nz, p), center_dist2(nz, p), o))
            cands.sort()
            moved = False
            tried = set()
            for _, _, o in cands:
                if o in tried:
                    continue
                tried.add(o)
                msgs += 1
                if self.alive.get(o, False):
                    lat += self.u.lat(cur, o)
                    hops += 1
                    cur = o
                    visited.add(o)
                    moved = True
                    break
                # сосед молчит: ждём тайм-аут RPC, помечаем подозрительным
                lat += cfg.rpc_timeout
                sus.add(o)
                if lat > cfg.lookup_timeout:
                    return False, hops, lat, msgs, cur, "timeout"
            if not moved:
                return False, hops, lat, msgs, cur, "deadend"

    def lookup(self, src, key):
        p = self.key_pt[key]
        ok, hops, lat, msgs, dst, why = self.route(src, p)
        if ok:
            if dst != src:
                lat += self.u.lat(dst, src)  # ответ напрямую источнику
                msgs += 1
            if lat > self.cfg.lookup_timeout:
                return False, hops, self.cfg.lookup_timeout, msgs, "timeout"
            return True, hops, lat, msgs, ""
        if not self.alive.get(self.find_leaf(p).owner, False):
            why = "owner_dead"  # зона ключа «осиротела»: отказ ещё не обнаружен
        return False, hops, min(lat, self.cfg.lookup_timeout), msgs, why

    # --- динамика ---
    def bootstrap(self, nid):
        self.root.owner = nid
        self.zones[nid] = [self.root]
        self.suspects[nid] = set()

    def join(self, nid, live_list):
        self.suspects[nid] = set()
        p = tuple(self.rng.random() for _ in range(self.d))
        boot = live_list[self.rng.randrange(len(live_list))]
        msgs = 2  # запрос к bootstrap-узлу и ответ
        _, _, _, m, _, _ = self.route(boot, p)
        msgs += m
        z = self.find_leaf(p)
        o = z.owner
        if not self.alive.get(o, False):
            # владелец зоны отказал и ещё не обнаружен — новый узел занимает зону
            self.zones[o].remove(z)
            z.owner = nid
            self.zones[nid] = [z]
        elif len(self.zones[o]) > 1:
            # владелец временно держит несколько зон — отдаёт одну целиком
            self.zones[o].remove(z)
            z.owner = nid
            self.zones[nid] = [z]
            msgs += 1
        else:
            self._split(z, o, nid, p)
            msgs += 1 + len(self.neighbor_nodes(o))
        msgs += len(self.neighbor_nodes(nid))  # новый узел оповещает соседей
        self.maint_msgs += msgs

    def detect_failure(self, nid):
        """Соседи обнаружили отказ (пропущено hb_misses update-сообщений) — takeover."""
        for z in list(self.zones.get(nid, [])):
            if z.owner != nid:
                continue
            live_nb = {n.owner for n in z.nbrs if self.alive.get(n.owner, False)}
            k = len(live_nb)
            self.maint_msgs += k * (k - 1)  # TAKEOVER-сообщения между соседями зоны
            par = z.parent
            sib = None
            if par is not None:
                sib = par.children[1] if par.children[0] is z else par.children[0]
            if sib is not None and sib.children is None and self.alive.get(sib.owner, False):
                self._merge(par, sib.owner)
            else:
                cand = [o for o in live_nb]
                if not cand:
                    cand = [o for o, a in self.alive.items() if a]
                newo = min(cand, key=lambda o: (sum(x.volume() for x in self.zones[o]), o))
                self.zones[nid].remove(z)
                z.owner = newo
                self.zones[newo].append(z)
            new_owner = (par.owner if (par is not None and par.children is None) else z.owner)
            self.maint_msgs += len(self.neighbor_nodes(new_owner))  # обновление у соседей
        self.zones.pop(nid, None)
        self.suspects.pop(nid, None)

    def orphan_frac(self, dead):
        """Доля пространства ключей, чьи зоны принадлежат отказавшим (ещё не обнаруженным) узлам."""
        return sum(z.volume() for n in dead for z in self.zones.get(n, ()) if z.owner == n)

    def periodic_rate(self, live_nodes):
        """Периодические update-сообщения: каждый узел шлёт каждому соседу раз в hb_period."""
        tot = 0
        states = []
        for n in live_nodes:
            s = self.state_size(n)
            states.append(s)
            tot += s
        return tot / self.cfg.hb_period, states


# ----------------------------------------------------------------------------
# Ping-pong (Gnutella-подобный неструктурированный оверлей)
# ----------------------------------------------------------------------------
class PingPong:
    name = "Ping-pong"

    def __init__(self, cfg: Config, under: Underlay, alive: dict, rng: random.Random, key_rng_seed: int):
        self.cfg = cfg
        self.u = under
        self.alive = alive
        self.rng = rng
        self.adj: dict[int, set] = {}
        self.holder: dict[int, int] = {}
        self.items: dict[int, list] = {}
        self.maint_msgs = 0
        self._key_seed = key_rng_seed

    def bootstrap(self, nid):
        self.adj[nid] = set()
        self.items[nid] = []

    def place_keys(self, live_list):
        krng = random.Random(self._key_seed)
        for k in range(self.cfg.n_keys):
            h = live_list[krng.randrange(len(live_list))]
            self.holder[k] = h
            self.items[h].append(k)

    def _connect(self, a, b):
        self.adj[a].add(b)
        self.adj[b].add(a)

    def join(self, nid, live_list):
        self.adj[nid] = set()
        self.items.setdefault(nid, [])
        msgs = 2  # host cache: ping/pong
        m = min(self.cfg.pp_connect, len(live_list))
        for v in self.rng.sample(live_list, m):
            self._connect(nid, v)
            msgs += 2  # CONNECT / OK
        self.maint_msgs += msgs

    def detect_failure(self, nid, live_list):
        for v in list(self.adj.get(nid, ())):
            self.adj[v].discard(nid)
            if self.alive.get(v, False) and len(self.adj[v]) < self.cfg.pp_min_degree:
                cand = [w for w in self.rng.sample(live_list, min(8, len(live_list)))
                        if w != v and w not in self.adj[v]]
                if cand:
                    self._connect(v, cand[0])
                    self.maint_msgs += 4  # host cache ping/pong + CONNECT/OK
        self.adj.pop(nid, None)
        # данные отказавшего узла повторно публикуются источниками на живых узлах
        for k in self.items.pop(nid, []):
            h = live_list[self.rng.randrange(len(live_list))]
            self.holder[k] = h
            self.items[h].append(k)

    def state_size(self, nid):
        return len(self.adj[nid])

    def lookup(self, src, key):
        cfg = self.cfg
        h = self.holder[key]
        alive = self.alive
        adj = self.adj
        lat = self.u.lat
        best = {src: 0.0}
        done = set()
        heap = [(0.0, src, cfg.pp_ttl, 0, -1)]
        msgs = 0
        found = None
        while heap:
            t, u, ttl, hp, par = heapq.heappop(heap)
            if u in done:
                continue
            done.add(u)
            if u == h and found is None:
                found = (t, hp)
            if ttl == 0:
                continue
            for v in adj[u]:
                if v == par:
                    continue
                msgs += 1  # копия запроса (включая дубликаты и посылки «мертвым» соседям)
                if v in done or not alive.get(v, False):
                    continue
                nt = t + lat(u, v)
                if nt < best.get(v, INF):
                    best[v] = nt
                    heapq.heappush(heap, (nt, v, ttl - 1, hp + 1, u))
        if found is None:
            why = "holder_dead" if not alive.get(h, False) else "ttl"
            return False, 0, cfg.lookup_timeout, msgs, why
        t, hp = found
        msgs += hp  # QueryHit (pong) по обратному пути
        rtt = 2 * t
        if rtt > cfg.lookup_timeout:
            return False, hp, cfg.lookup_timeout, msgs, "timeout"
        return True, hp, rtt, msgs, ""

    def orphan_frac(self, dead):
        """Доля ключей, хранящихся на отказавших (ещё не обнаруженных) узлах."""
        return sum(len(self.items.get(n, ())) for n in dead) / self.cfg.n_keys

    def periodic_rate(self, live_nodes):
        """Ping каждому соседу раз в hb_period + Pong от живых соседей."""
        tot = 0.0
        states = []
        for n in live_nodes:
            nb = self.adj[n]
            states.append(len(nb))
            tot += len(nb)  # ping
            tot += sum(1 for v in nb if self.alive.get(v, False))  # pong (в ответ на ping соседей)
        return tot / self.cfg.hb_period, states


# ----------------------------------------------------------------------------
# Прогон
# ----------------------------------------------------------------------------
def run(algo: str, scenario: str, seed: int = 37, cfg: Config | None = None, out: str | None = None,
        tag: str | None = None, verbose: bool = True):
    cfg = cfg or Config()
    t0 = time.time()
    nodes, q_times, q_keys, mass_t = build_trace(cfg, scenario, seed)
    under = Underlay(cfg)
    alive: dict[int, bool] = {}
    rt_rng = random.Random(seed * 7919 + 1)       # общий для алгоритмов поток случайностей среды
    algo_rng = random.Random(seed * 7919 + 2)     # собственные случайности алгоритма
    impl = (CAN if algo == "can" else PingPong)(cfg, under, alive, algo_rng, seed * 7919 + 3)

    live_list: list[int] = []
    pos: dict[int, int] = {}

    def add_live(n):
        pos[n] = len(live_list)
        live_list.append(n)
        alive[n] = True

    def rm_live(n):
        i = pos.pop(n)
        last = live_list.pop()
        if i < len(live_list):
            live_list[i] = last
            pos[last] = i
        alive[n] = False

    # --- построение исходной сети последовательными входами ---
    initial = [nd for nd in nodes if nd[2] < 0]
    for k, (nid, xy, _, _) in enumerate(initial):
        under.add(nid, xy)
        if k == 0:
            impl.bootstrap(nid)
        else:
            impl.join(nid, live_list)
        add_live(nid)
    if algo == "pingpong":
        impl.place_keys(live_list)
    impl.maint_msgs = 0

    # --- очередь событий ---
    ev = []
    seq = 0

    def push(t, kind, data):
        nonlocal seq
        heapq.heappush(ev, (t, seq, kind, data))
        seq += 1

    for nid, xy, tj, td in nodes:
        if tj >= 0:
            push(tj, "join", (nid, xy))
        if td < INF:
            push(td, "fail", nid)
    for i, t in enumerate(q_times):
        push(t, "lookup", i)
    if mass_t is not None:
        push(mass_t, "mass", None)
    t_end = cfg.t_warmup + cfg.t_measure
    t = 0.0
    while t <= t_end:
        push(t, "tick", None)
        t += cfg.tick

    # --- журналы ---
    n_q = cfg.n_queries
    L = dict(t=np.zeros(n_q), ok=np.zeros(n_q, bool), hops=np.zeros(n_q, np.int32),
             lat=np.zeros(n_q), msgs=np.zeros(n_q, np.int64), why=[""] * n_q)
    ticks = dict(t=[], alive=[], state_mean=[], periodic=[], event=[], dead_pending=[], orphan=[])
    fail_times: dict[int, float] = {}
    repair_times = []          # время от отказа до восстановления (обнаружение + takeover)
    mass_victims = set()
    mass_repair_done = None
    pending_dead = set()
    last_event_msgs = 0
    final_states = None

    def fail_node(n, t):
        if not alive.get(n, False):
            return
        rm_live(n)
        fail_times[n] = t
        pending_dead.add(n)
        delay = (cfg.hb_misses - rt_rng.random()) * cfg.hb_period
        push(t + delay, "detect", n)

    while ev:
        t, _, kind, data = heapq.heappop(ev)
        if t > t_end:
            break
        if kind == "lookup":
            src = live_list[rt_rng.randrange(len(live_list))]
            ok, hops, lat, msgs, why = impl.lookup(src, q_keys[data])
            L["t"][data] = t
            L["ok"][data] = ok
            L["hops"][data] = hops
            L["lat"][data] = lat
            L["msgs"][data] = msgs
            L["why"][data] = why
        elif kind == "join":
            nid, xy = data
            under.add(nid, xy)
            impl.join(nid, live_list)
            add_live(nid)
        elif kind == "fail":
            fail_node(data, t)
        elif kind == "mass":
            k = int(round(cfg.mass_fail_frac * len(live_list)))
            victims = rt_rng.sample(sorted(live_list), k)
            mass_victims.update(victims)
            for v in victims:
                fail_node(v, t)
        elif kind == "detect":
            if algo == "can":
                impl.detect_failure(data)
            else:
                impl.detect_failure(data, live_list)
            pending_dead.discard(data)
            repair_times.append((fail_times[data], t - fail_times[data], data in mass_victims))
            if mass_victims and data in mass_victims and not (mass_victims & pending_dead):
                mass_repair_done = t
        elif kind == "tick":
            rate, states = impl.periodic_rate(live_list)
            ticks["t"].append(t)
            ticks["alive"].append(len(live_list))
            ticks["state_mean"].append(float(np.mean(states)))
            ticks["periodic"].append(rate * cfg.tick)  # сообщений за интервал
            ticks["event"].append(impl.maint_msgs - last_event_msgs)
            ticks["dead_pending"].append(len(pending_dead))
            ticks["orphan"].append(impl.orphan_frac(pending_dead))
            last_event_msgs = impl.maint_msgs
            final_states = states

    meta = dict(algo=impl.name, algo_key=algo, scenario=scenario, seed=seed, cfg=asdict(cfg),
                mass_t=mass_t, mass_victims=len(mass_victims), mass_repair_done=mass_repair_done,
                n_nodes_total=len(nodes), wall_s=time.time() - t0)
    if verbose:
        ok = L["ok"]
        print(f"[{impl.name:9s} {scenario:10s}{(' '+tag) if tag else ''}] succ={ok.mean()*100:6.2f}% "
              f"hops={L['hops'][ok].mean():5.2f} lat={L['lat'][ok].mean()*1000:6.1f}ms "
              f"msgs={L['msgs'][ok].mean():8.1f} state={np.mean(final_states):5.2f} "
              f"wall={meta['wall_s']:.0f}s", flush=True)
    if out:
        os.makedirs(out, exist_ok=True)
        name = f"{scenario}_{algo}" + (f"_{tag}" if tag else "")
        rt = np.array(repair_times, dtype=float) if repair_times else np.zeros((0, 3))
        np.savez_compressed(os.path.join(out, name + ".npz"),
                            q_t=L["t"], q_ok=L["ok"], q_hops=L["hops"], q_lat=L["lat"],
                            q_msgs=L["msgs"], q_why=np.array(L["why"]),
                            tk_t=np.array(ticks["t"]), tk_alive=np.array(ticks["alive"]),
                            tk_state=np.array(ticks["state_mean"]),
                            tk_periodic=np.array(ticks["periodic"]),
                            tk_event=np.array(ticks["event"]),
                            tk_dead=np.array(ticks["dead_pending"]),
                            tk_orphan=np.array(ticks["orphan"]),
                            final_states=np.array(final_states),
                            repair=rt)
        with open(os.path.join(out, name + ".json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
    return L, ticks, meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["can", "pingpong"], required=True)
    ap.add_argument("--scenario", choices=list(SCENARIOS), required=True)
    ap.add_argument("--seed", type=int, default=37)
    ap.add_argument("--dims", type=int, default=4)
    ap.add_argument("--queries", type=int, default=19200)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    run(a.algo, a.scenario, a.seed, Config(can_dims=a.dims, n_queries=a.queries), a.out)
