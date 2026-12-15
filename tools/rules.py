"""締切前オッズで「どの買い方なら勝てるか」を、事前に決めた候補だけで判定する。

候補は 2026-12-15、締切前オッズの全舟券データ（replay）を1件も見る前にここへ書いた。
あとから候補を足したり条件を動かしたりしたら、その時点より前のデータは判定に使えない。
  （それまでに見ていたのは、券種×期待値の閾値4段階＝20通りの集計だけ。SUMMARY.md）

使い方: python3 tools/rules.py

データ: data/replay/<日付>_races・_odds.parquet（過去ページから計算し直した全舟券。live.py replay）と
        records/live/full/（2026-12-16 以降、毎日の記録で全レースの確率・全オッズを残す）

判定は3段:
  0. 市場に勝っているか（候補の数に左右されない、1回だけの検定）
     締切5分前オッズから出した確率（市場）と、モデルを混ぜた確率で、実際の着順の対数損失を比べる。
     混ぜる比率は前半で決め、後半で比べる。混ぜても市場より良くならないなら、どの買い方も偶然でしか勝てない
  1. 選ぶ … 前半で、下の候補それぞれの回収率と95%区間を出し、下限が最も高い1つを選ぶ
  2. 確かめる … 選んだ1つだけを後半で確かめる。後半の95%区間の下限が100%を超えたら「候補」、
     さらに 2026-12-16 以降の新しい記録でも超えたら「賭ける根拠あり」
"""
import pathlib, sqlite3, sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from backtest import Book  # noqa: E402
import strategies as S  # noqa: E402

LAM3 = 0.45

ROOT = HERE.parent / "data"
REC = HERE.parent / "records" / "live"
FORWARD_FROM = "20261216"

# ---------- 事前に決めた候補（2026-12-15。変えない） ----------
BTS = ("tan", "fuku", "nirenpuku", "nirentan", "sanrentan")
LOW_CAP = {"tan": 5, "fuku": 3, "nirenpuku": 10, "nirentan": 20, "sanrentan": 50}  # 「低オッズ」の上限
RULES = {
    "EV1.2": lambda d, bt: d.ev >= 1.2,
    "EV1.5": lambda d, bt: d.ev >= 1.5,
    "EV1.2_低オッズ": lambda d, bt: (d.ev >= 1.2) & (d.odds <= LOW_CAP[bt]),
    "EV1.2_高オッズ": lambda d, bt: (d.ev >= 1.2) & (d.odds > LOW_CAP[bt]),
    "EV1.2_各レース最大1点": lambda d, bt: (d.ev >= 1.2) & (d.ev == d.groupby("race_id").ev.transform("max")),
    "EV1.2_堅いレース": lambda d, bt: (d.ev >= 1.2) & (d.pm_top >= 0.6),
}
# 5券種 × 6条件 = 30通り。期待値は「前半で決めた混ぜ方」の確率 × 締切5分前オッズ
JP = {"tan": "単勝", "fuku": "複勝", "nirenpuku": "2連複", "nirentan": "2連単", "sanrentan": "3連単"}


def load():
    """レースごとのモデル確率（1着 p1・2着 P2・3着 P3）と、全舟券の締切5分前オッズ。
    2026-12-15 までは過去ページから計算し直したもの（replay）、2026-12-16 以降は毎日の記録。"""
    def cat(fs):
        return pd.concat([pd.read_parquet(f) for f in fs]) if fs else pd.DataFrame(columns=["race_id"])
    pr = pd.concat([cat(sorted((ROOT / "replay").glob("*_races.parquet"))),
                    cat(sorted((REC / "full").glob("*_races_*.parquet")))])
    od = pd.concat([cat(sorted((ROOT / "replay").glob("*_odds.parquet"))),
                    cat(sorted((REC / "full").glob("*_odds_*.parquet")))])
    pr = pr.drop_duplicates("race_id", keep="last").sort_values("race_id").reset_index(drop=True)
    od = od.drop_duplicates(["race_id", "bet_type", "combo"], keep="last")
    return pr, od


def market_win(pr, od):
    """市場の1着確率。3連単（売上が最大で、締切5分前でも全組に票が入っている）の 1/オッズ を
    1着ごとに足して正規化する。単勝は締切5分前だと票が入っていない艇（オッズ0.0）が多く、市場の代わりにならない。
    （2026-12-15、結果を見た後に気づいて直した。候補30通りは変えていない）"""
    s = od[od.bet_type == "sanrentan"]
    inv = (1 / s.odds).groupby([s.race_id, s.combo.str[0].astype(int)]).sum().unstack(fill_value=0)
    q = inv.reindex(index=pr.race_id, columns=range(1, 7), fill_value=0).fillna(0).to_numpy()
    return q / np.maximum(q.sum(1, keepdims=True), 1e-12)


def win_probs(pr, od, w):
    """1着の確率 = モデル^a × 市場^b（レース内で正規化）。"""
    p1 = np.stack(pr.p1.to_numpy())
    q = market_win(pr, od)
    z = w[0] * np.log(np.clip(p1, 1e-6, 1)) + w[1] * np.log(np.clip(q, 1e-6, 1))
    pm = np.exp(z - z.max(1, keepdims=True))
    return pm / pm.sum(1, keepdims=True), p1


def all_bets(pr, od, w):
    """混ぜ方 w で全券種の確率を作り、オッズと払戻を付ける。2・3着はモデルの条件付き確率のまま。"""
    pm, p1 = win_probs(pr, od, w)
    P2 = np.stack(pr.P2.to_numpy()).reshape(-1, 6, 6)
    P3 = np.stack(pr.P3.to_numpy()).reshape(-1, 6, 6, 6)
    T = S.trifecta(pm, P2, LAM3, P3)
    out = []
    for bt, (names, P) in S.combos(T, pm, P2).items():
        if bt in BTS:
            out.append(pd.DataFrame({"race_id": np.repeat(pr.race_id.to_numpy(), len(names)),
                                     "bet_type": bt, "combo": np.tile(names, len(pr)), "p": P.ravel()}))
    d = pd.concat(out).merge(od, on=["race_id", "bet_type", "combo"])
    d = d[d.odds > 0]
    d["ev"] = d.p * d.odds
    d["pm_top"] = d.race_id.map(dict(zip(pr.race_id, p1.max(1))))
    d["day"] = d.race_id.str[:8]
    return d


def nll(pr, od, w, winner):
    pm, _ = win_probs(pr, od, w)
    k = pr.race_id.map(winner).to_numpy().astype(int) - 1
    return pd.Series(-np.log(np.clip(pm[np.arange(len(pr)), k], 1e-9, 1)), index=pr.race_id.to_numpy())


def boot(by, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(by), (n, len(by)))
    inv, back = by.inv.to_numpy(), by.back.to_numpy()
    r = back[idx].sum(1) / np.maximum(inv[idx].sum(1), 1) * 100
    return np.percentile(r, 2.5), np.percentile(r, 97.5)


def roi(d, days):
    if not days:
        return 0, np.nan, np.nan, np.nan, np.nan
    by = d.groupby("day").agg(inv=("back", "size"), back=("back", "sum")).reindex(days, fill_value=0)
    by["inv"] *= 100
    if by.inv.sum() == 0:
        return 0, np.nan, np.nan, np.nan, np.nan
    lo, hi = boot(by)
    wo = (d.back.sum() - d.back.max()) / (len(d) * 100) * 100
    return len(d), by.back.sum() / by.inv.sum() * 100, lo, hi, wo


def main():
    pr, od = load()
    con = sqlite3.connect(ROOT / "boatrace.sqlite")
    pr["day"] = pr.race_id.str[:8]
    book = Book(con, pr.day.min(), pr.day.max())
    winner = {r: l for r, l in con.execute("SELECT race_id, lane FROM results WHERE rank=1 AND race_id >= ?",
                                           (pr.day.min(),))}
    pr = pr[pr.race_id.isin(book.races) & pr.race_id.isin(winner)].reset_index(drop=True)
    od = od[od.race_id.isin(pr.race_id)]
    days = sorted(pr.day.unique())
    past = [d for d in days if d < FORWARD_FROM]
    fwd = [d for d in days if d >= FORWARD_FROM]
    half = past[len(past) // 2]
    sel, chk = [d for d in past if d < half], [d for d in past if d >= half]
    print(f"全舟券データ {days[0]}〜{days[-1]}（{len(days)}日・{len(pr)}レース）")
    print(f"  前半（選ぶ）{sel[0]}〜{sel[-1]} {len(sel)}日 / 後半（確かめる）{chk[0]}〜{chk[-1]} {len(chk)}日"
          f" / 新しい記録 {len(fwd)}日\n")

    # 0. 市場に勝っているか
    ps = pr[pr.day.isin(sel)]
    w = minimize(lambda w: nll(ps, od, w, winner).mean(), x0=[0.5, 0.5], method="Nelder-Mead").x
    print(f"■ 0. 締切5分前の市場（3連単から）より正確か（1着の確率）  前半で決めた混ぜ方: モデル^{w[0]:.2f} × 市場^{w[1]:.2f}"
          f"（これまで使っていたのは ^0.68 × ^0.38）")
    for name, ds in (("前半", sel), ("後半", chk), ("新しい記録", fwd)):
        pc = pr[pr.day.isin(ds)]
        if pc.empty:
            continue
        m, q, mo = nll(pc, od, w, winner), nll(pc, od, (0, 1), winner), nll(pc, od, (1, 0), winner)
        diff = (q - m).groupby(pc.day.to_numpy()).agg(["sum", "size"])
        idx = np.random.default_rng(1).integers(0, len(diff), (4000, len(diff)))
        bd = diff["sum"].to_numpy()[idx].sum(1) / diff["size"].to_numpy()[idx].sum(1)
        print(f"  {name}: 対数損失 市場 {q.mean():.4f} / モデルだけ {mo.mean():.4f} / 混ぜたもの {m.mean():.4f}"
              f"  市場との差 {q.mean() - m.mean():+.4f}（95%区間 {np.percentile(bd, 2.5):+.4f}〜{np.percentile(bd, 97.5):+.4f}）")
    print("  差がプラスで区間が0をまたがなければ、締切5分前の市場より正確\n")

    a = all_bets(pr, od, w)
    a["back"] = [book.settle(r, bt, c, 100) for r, bt, c in zip(a.race_id, a.bet_type, a.combo)]
    rows = []
    for bt in BTS:
        d = a[a.bet_type == bt]
        for rn, f in RULES.items():
            s = d[f(d, bt)]
            rows.append((bt, rn, *roi(s[s.day.isin(sel)], sel), *roi(s[s.day.isin(chk)], chk),
                         *roi(s[s.day.isin(fwd)], fwd)))
    cols = ["bt", "条件"] + [f"{p}{c}" for p in ("前", "後", "新") for c in ("点数", "回収率", "下限", "上限", "最大除く")]
    t = pd.DataFrame(rows, columns=cols)
    print(f"■ 1・2. 事前に決めた{len(t)}通り（回収率%と95%区間。1点100円）")
    for r in t.itertuples(index=False):
        print(f"  {JP[r.bt]:<4} {r.条件:<13} 前半 {r.前回収率:6.1f}（{r.前下限:4.0f}〜{r.前上限:4.0f}）{int(r.前点数):6d}点"
              f" | 後半 {r.後回収率:6.1f}（{r.後下限:4.0f}〜{r.後上限:4.0f}）最大除く {r.後最大除く:5.1f}"
              + (f" | 新 {r.新回収率:6.1f}（{r.新下限:4.0f}〜{r.新上限:4.0f}）" if fwd else ""))
    best = t.sort_values("前下限", ascending=False).iloc[0]
    print(f"\n前半で選ばれた1つ: {JP[best.bt]} {best.条件}（前半 {best.前回収率:.1f}%、下限 {best.前下限:.0f}%）")
    print(f"  後半: {best.後回収率:.1f}%（{best.後下限:.0f}〜{best.後上限:.0f}%）、最大払戻を除くと {best.後最大除く:.1f}%")
    print("  判定:", "後半でも下限が100%超え → 新しい記録で確かめる候補" if best.後下限 > 100
          else "後半の下限が100%以下 → 賭ける根拠にならない")
    t.to_csv(ROOT / "rules_result.csv", index=False)


if __name__ == "__main__":
    main()
