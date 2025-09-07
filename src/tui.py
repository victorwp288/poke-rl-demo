import sys
import time


class SimpleTUI:
    """
    Lightweight terminal UI that renders a live progress panel using ANSI codes.
    No external deps; safe for most terminals.
    """

    def __init__(self, refresh_sec: float = 0.25):
        self.last = 0.0
        self.refresh = refresh_sec

    def _clear(self):
        sys.stdout.write("\033[2J\033[H")  # clear screen + home

    def update(self, *, title: str, battles_done: int, battles_total: int,
               win_rate: float, epsilon: float, spb: float, eta_sec: float,
               params: dict | None = None,
               workers: list[dict] | None = None,
               max_workers_display: int = 8,
               series: dict | None = None,
               stats: dict | None = None):
        now = time.time()
        if now - self.last < self.refresh:
            return
        self.last = now

        bar_len = 40
        progress = min(1.0, battles_done / max(1, battles_total))
        filled = int(bar_len * progress)
        bar = '█' * filled + '─' * (bar_len - filled)
        eta_min = eta_sec / 60 if eta_sec else 0.0

        # Simple Pokéball ASCII header
        header = (
            "   ⠿⣷⣶⣶⣶⣶⣶⣶⣶⣶⣶⣶⣶⣶⣦⣤\n"
            " ⣀⣀⣤⣤⣭⣿⣿⣿⣿⣿ POKÉ-AI TRAINING ⣿⣿⣿⣿⣿⣭⣤⣤⣀⣀\n"
            "   ⠿⠛⠛⠛⠛⠛⠛⠛⠛⠛⠛⠛⠛⠛⠛\n"
        )

        self._clear()
        print(header)
        print(f"✨ {title}")
        print(f"📊 Progress: [{bar}] {progress*100:5.1f}%  ({battles_done}/{battles_total})")
        print(f"🏆 Win Rate: {win_rate:.3f}    🧠 Epsilon: {epsilon:.4f}")
        print(f"⏱  Speed: {spb:.2f}s/b    ⌛ ETA: {eta_min:.1f}m")
        # tiny helper for safe number formatting
        def fmt_num(v, fmt):
            try:
                if isinstance(v, (int, float)):
                    return format(v, fmt)
            except Exception:
                pass
            return "?"

        if stats:
            mem = stats.get('memory', '?')
            step = stats.get('steps', '?')
            risk = stats.get('risk', None)
            q = stats.get('quantiles', {}) if isinstance(stats.get('quantiles', {}), dict) else {}
            print(f"🗂  Memory: {mem}   🔁 Train steps: {step}")
            if risk:
                print(f"🧪 Overfit risk: {risk}")
            if q:
                rq = q.get('reward') or {}
                lq = q.get('loss') or {}
                if rq:
                    print(
                        "   • Reward q25="
                        f"{fmt_num(rq.get('p25'), '+.1f')} "
                        "q50=" f"{fmt_num(rq.get('p50'), '+.1f')} "
                        "q75=" f"{fmt_num(rq.get('p75'), '+.1f')}"
                    )
                if lq:
                    print(
                        "   • Loss   q25="
                        f"{fmt_num(lq.get('p25'), '.4f')} "
                        "q50=" f"{fmt_num(lq.get('p50'), '.4f')} "
                        "q75=" f"{fmt_num(lq.get('p75'), '.4f')}"
                    )
        if series:
            print("\n📈 Live Curves (last 60):")
            def spark(values, width=48):
                if not values:
                    return ''
                blocks = '▁▂▃▄▅▆▇█'
                n = len(values)
                if n > width:
                    # downsample
                    step = n / width
                    vals = [values[int(i*step)] for i in range(width)]
                else:
                    vals = values[:]
                vmin = min(vals)
                vmax = max(vals)
                rng = (vmax - vmin) or 1e-9
                out = ''
                for v in vals[-width:]:
                    idx = int((v - vmin) / rng * (len(blocks)-1))
                    out += blocks[idx]
                return out
            rewards = series.get('rewards') or []
            losses = series.get('losses') or []
            wins = series.get('win_rates') or []
            evals = series.get('eval_win_rates') or []
            if rewards:
                avg_r = sum(rewards)/len(rewards)
                print(f"  💰 Reward:  {spark(rewards)}  avg={avg_r:+.1f}")
            if losses:
                avg_l = sum(losses)/len(losses)
                print(f"  📉 Loss:    {spark(losses)}  avg={avg_l:.4f}")
            if wins:
                avg_w = sum(wins)/len(wins)
                print(f"  🏆 WinRate: {spark(wins)}  avg={avg_w:.3f}")
            if evals:
                avg_e = sum(evals)/len(evals)
                print(f"  🧪 EvalWR:  {spark(evals)}  avg={avg_e:.3f}")
        if params:
            print("\n⚙️  Parameters:")
            for k, v in params.items():
                print(f"   • {k}: {v}")
        if workers:
            print("\n🧵 Workers:")
            for w in workers[:max_workers_display]:
                line = (f"   #{w.get('id','?'):>2} | ep {w.get('episode',0):>3} | turn {w.get('turn',0):>3} | "
                        f"{w.get('last_action','?'):>12} | P:{w.get('player_alive','?')}/6 vs O:{w.get('opp_alive','?')}/6 | "
                        f"{w.get('status','run')}{' '+w.get('result','') if w.get('result') else ''}")
                print(line)
        # Divergence alert (train vs eval)
        if stats and isinstance(stats.get('divergence', None), dict):
            div = stats['divergence']
            if div.get('alert'):
                diff = div.get('diff', 0.0)
                thr = div.get('threshold', 0.1)
                tr = div.get('train_avg', 0.0)
                ev = div.get('eval_avg', 0.0)
                print(f"\n🚨 Divergence alert: train {tr:.3f} vs eval {ev:.3f} (Δ={diff:.3f} > {thr:.2f})")
        sys.stdout.flush()
