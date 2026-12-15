"""「場・条件・選手の組み合わせで、モデルが特に強い場面」があるかを、事前に決めた場面だけで判定する。

場面と買い方は 2026-12-15、場面ごとの結果を1件も見る前にここへ書いた（rules.py の30通りの結果は見た後）。

使い方: python3 tools/segments.py

判定（rules.py と同じ手順）:
  0. 場面ごとに、1着の予想が市場（3連単から作る）よりどれだけ正確か（対数損失の差）
  1. 前半で、場面 × 買い方 の中から回収率の95%区間の下限が最も高い1つを選ぶ
  2. 後半で、その1つだけを確かめる。下限が100%を超えたら、新しい記録（2026-12-16〜）で確かめる候補
"""
import pathlib, sqlite3, sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rules as R  # noqa: E402
from backtest import Book  # noqa: E402

ROOT = HERE.parent / "data"


# ---------- 事前に決めた場面（2026-12-15。変えない） ----------
def race_info(con, rids):
    """場面分けに使う、締切前に分かるレースの情報。"""
    f = pd.read_parquet(ROOT / "features_live.parquet", columns=["race_id", "lane", "venue", "rno", "race_class_c", "grade_n"])
    f = f[f.race_id.isin(set(rids))]
    g = f.groupby("race_id")
    info = pd.DataFrame({
        "venue": g.venue.first().astype(int),
        "rno": g.rno.first().astype(int),
        "cls": g.race_class_c.first().astype(str),
        "a1_lane1": g.apply(lambda x: (x[x.lane == 1].grade_n == 4).any()),
        "a1_out": g.apply(lambda x: (x[x.lane >= 4].grade_n == 4).any()),
    })
    # 場ごとの1コース1着率（2023-07〜2025-06、学習期間）。下位6場＝インが弱い、上位6場＝インが強い
    inr = pd.read_sql("SELECT r.venue, AVG(CASE WHEN x.rank = 1 THEN 1.0 ELSE 0 END) AS w FROM results x "
                      "JOIN races r USING(race_id) WHERE x.course = 1 AND r.date BETWEEN '20230701' AND '20250630' "
                      "GROUP BY r.venue", con).set_index("venue").w.sort_values()
    info["in_weak"] = info.venue.isin(inr.index[:6])
    info["in_strong"] = info.venue.isin(inr.index[-6:])
    return info


SEGMENTS = {
    "インが弱い場（下位6場）": lambda i, r: i.in_weak,
    "インが強い場（上位6場）": lambda i, r: i.in_strong,
    "1号艇がA1": lambda i, r: i.a1_lane1,
    "1号艇がA1でない": lambda i, r: ~i.a1_lane1,
    "4〜6号艇にA1がいる": lambda i, r: i.a1_out,
    "モデル本命が強い（60%以上）": lambda i, r: r.pm_top >= 0.6,
    "混戦（モデル本命40%未満）": lambda i, r: r.pm_top < 0.4,
    "モデルと市場で本命が違う": lambda i, r: r.fav_m != r.fav_q,
    "1〜6R": lambda i, r: i.rno <= 6,
    "7〜12R": lambda i, r: i.rno >= 7,
    "予選・一般": lambda i, r: i.cls.isin(["予選", "一般", "一般戦"]),
    "勝ち上がり・選抜（準優・優勝・特選・選抜・ドリーム）": lambda i, r: ~i.cls.isin(["予選", "一般", "一般戦"]),
}
BETS = {   # 券種 × 条件（rules.py の定義を使う）
    ("nirenpuku", "EV1.2"), ("nirenpuku", "EV1.2_低オッズ"),
    ("nirentan", "EV1.2"), ("nirentan", "EV1.2_低オッズ"),
    ("sanrentan", "EV1.2"), ("sanrentan", "EV1.2_低オッズ"),
}
# 12場面 × 6買い方 = 72通り


def main():
    pr, od = R.load()
    con = sqlite3.connect(ROOT / "boatrace.sqlite")
    pr["day"] = pr.race_id.str[:8]
    book = Book(con, pr.day.min(), pr.day.max())
    winner = {r: l for r, l in con.execute("SELECT race_id, lane FROM results WHERE rank=1 AND race_id >= ?", (pr.day.min(),))}
    pr = pr[pr.race_id.isin(book.races) & pr.race_id.isin(winner)].reset_index(drop=True)
    od = od[od.race_id.isin(pr.race_id)]
    days = sorted(pr.day.unique())
    past = [d for d in days if d < R.FORWARD_FROM]
    half = past[len(past) // 2]
    sel, chk = [d for d in past if d < half], [d for d in past if d >= half]

    ps = pr[pr.day.isin(sel)]
    w = minimize(lambda w: R.nll(ps, od, w, winner).mean(), x0=[0.5, 0.5], method="Nelder-Mead").x
    info = race_info(con, pr.race_id).reindex(pr.race_id)
    pm, p1 = R.win_probs(pr, od, w)
    q = R.market_win(pr, od)
    rr = pd.DataFrame({"pm_top": p1.max(1), "fav_m": p1.argmax(1), "fav_q": q.argmax(1)}, index=pr.race_id)
    gap = (R.nll(pr, od, (0, 1), winner) - R.nll(pr, od, w, winner))   # 市場 − 混ぜたもの（大きいほどモデルが有利）

    a = R.all_bets(pr, od, w)
    a["back"] = [book.settle(r, bt, c, 100) for r, bt, c in zip(a.race_id, a.bet_type, a.combo)]

    print(f"{days[0]}〜{days[-1]}  前半 {len(sel)}日 / 後半 {len(chk)}日。混ぜ方 モデル^{w[0]:.2f} × 市場^{w[1]:.2f}\n")
    print("■ 0. 場面ごとの、市場より正確な度合い（対数損失の差。プラスほどモデルが有利。全体は約+0.027）")
    rows = []
    for sn, f in SEGMENTS.items():
        m = f(info, rr).fillna(False).to_numpy()
        rids = set(pr.race_id[m])
        gs = gap[m]
        d = gs.groupby(gs.index.str[:8]).agg(["sum", "size"])
        idx = np.random.default_rng(1).integers(0, len(d), (4000, len(d)))
        b = d["sum"].to_numpy()[idx].sum(1) / d["size"].to_numpy()[idx].sum(1)
        print(f"  {sn:<28} {m.sum():5d}レース  {gs.mean():+.4f}（{np.percentile(b, 2.5):+.4f}〜{np.percentile(b, 97.5):+.4f}）")
        s = a[a.race_id.isin(rids)]
        for bt, rn in sorted(BETS):
            d2 = s[s.bet_type == bt]
            d2 = d2[R.RULES[rn](d2, bt)]
            rows.append((sn, bt, rn, *R.roi(d2[d2.day.isin(sel)], sel), *R.roi(d2[d2.day.isin(chk)], chk)))
    cols = ["場面", "bt", "条件"] + [f"{p}{c}" for p in ("前", "後") for c in ("点数", "回収率", "下限", "上限", "最大除く")]
    t = pd.DataFrame(rows, columns=cols)
    t.to_csv(ROOT / "segments_result.csv", index=False)
    print(f"\n■ 1・2. {len(t)}通り のうち、前半の下限が高い上位10（後半も併記）")
    for r in t.sort_values("前下限", ascending=False).head(10).itertuples(index=False):
        print(f"  {r.場面:<20} {R.JP[r.bt]:<4} {r.条件:<11} 前半 {r.前回収率:6.1f}（{r.前下限:4.0f}〜{r.前上限:4.0f}）{int(r.前点数):5d}点"
              f" | 後半 {r.後回収率:6.1f}（{r.後下限:4.0f}〜{r.後上限:4.0f}）最大除く {r.後最大除く:5.1f}")
    best = t.sort_values("前下限", ascending=False).iloc[0]
    print(f"\n前半で選ばれた1つ: {best.場面} × {R.JP[best.bt]} {best.条件}")
    print(f"  後半: {best.後回収率:.1f}%（{best.後下限:.0f}〜{best.後上限:.0f}%）、最大払戻を除くと {best.後最大除く:.1f}%")
    print("  判定:", "後半でも下限が100%超え → 新しい記録で確かめる候補" if best.後下限 > 100
          else "後半の下限が100%以下 → 賭ける根拠にならない")
    n_ok = (t.後下限 > 100).sum()
    print(f"  参考: 後半だけで下限が100%を超えたもの {n_ok}/{len(t)}（72通りなら偶然でも2〜3個は出うる）")


if __name__ == "__main__":
    main()
