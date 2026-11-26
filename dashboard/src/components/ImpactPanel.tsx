import type { Advisory, StateIndex } from "../impact/coPilot";

const tone = (c: string) => c.replace(/\s/g, "-").toLowerCase();

export function ImpactPanel({ prime, multi, advisories, hasShock }: { prime: StateIndex[]; multi: StateIndex[]; advisories: Advisory[]; hasShock: boolean }) {
  const m = new Map(multi.map((x) => [x.state, x]));
  const rows = [...prime].filter((p) => p.cat !== "Dry season" || p.heatDays || (m.get(p.state)?.heatDays ?? 0))
    .sort((a, b) => (a.pct ?? 0) - (b.pct ?? 0));
  return (
    <section className="panel impact">
      <h3>Kharif Monsoon Stress Co-pilot</h3>
      <p className="hint">State rainfall departure from normal over the 10-day window (IMD bands) and heat-stress days, recomputed from every live rollout.</p>
      <div className="advisories">
        {!hasShock && <p className="muted">Add a shock to see how the alternate universe changes each state's outlook.</p>}
        {hasShock && advisories.length === 0 && <p className="muted">No state's outlook worsens in this branch.</p>}
        {advisories.map((a) => (
          <article key={a.state} className={`adv adv--${a.kind}`}><b>{a.kind === "heat" ? "🌡" : a.kind === "drier" ? "☀" : "☔"} {a.state}</b><p>{a.text}</p></article>
        ))}
      </div>
      <div className="states-wrap"><table className="states">
        <thead><tr><th>State</th><th>Prime</th><th>Multiverse</th><th title="heat-stress days, Prime → Multiverse">Heat</th></tr></thead>
        <tbody>
          {rows.map((p) => {
            const q = m.get(p.state);
            return (
              <tr key={p.state}>
                <td>{p.state}</td>
                <td><span className={`cat cat--${tone(p.cat)}`}>{p.pct === null ? "—" : `${p.pct > 0 ? "+" : ""}${p.pct.toFixed(0)} %`}</span></td>
                <td><span className={`cat cat--${tone(q?.cat ?? "")}`}>{q?.pct == null ? "—" : `${q.pct > 0 ? "+" : ""}${q.pct.toFixed(0)} %`}</span></td>
                <td className="num">{p.heatDays}{q && q.heatDays !== p.heatDays ? ` → ${q.heatDays}` : ""}</td>
              </tr>
            );
          })}
        </tbody>
      </table></div>
    </section>
  );
}
