// Two-step subject selector: a radio choice between the cross-subject Average
// and a Single subject; the subject dropdown only appears in "Single" mode.
// The last single subject picked is remembered, so toggling back to Single
// lands on it again instead of resetting to the first subject.
import { useEffect, useId, useState } from "react";

export function SubjectPicker({
  title = "Subject",
  value,
  avgValue,
  avgLabel = "Average",
  subjects,
  onChange,
  avgAvailable = true,
}: {
  title?: string;
  /** Current selection: ``avgValue`` for the average, else a subject id. */
  value: string;
  /** Sentinel value that means "average over subjects". */
  avgValue: string;
  avgLabel?: string;
  /** Real subject ids (without the average sentinel). */
  subjects: string[];
  onChange: (value: string) => void;
  /** False when the current selection has no average result to show. */
  avgAvailable?: boolean;
}) {
  const name = useId();
  const isAvg = value === avgValue;
  const [lastSubject, setLastSubject] = useState<string | null>(isAvg ? null : value);

  useEffect(() => {
    if (!isAvg) setLastSubject(value);
  }, [isAvg, value]);

  function pickSingle() {
    if (!subjects.length) return;
    const target = lastSubject && subjects.includes(lastSubject) ? lastSubject : subjects[0];
    onChange(target);
  }

  return (
    <div className="subject-picker">
      <span className="subject-picker-title">{title}</span>
      <div className="subject-picker-row">
        <label className="radio">
          <input
            type="radio"
            name={name}
            checked={isAvg}
            disabled={!avgAvailable}
            onChange={() => onChange(avgValue)}
          />
          {avgLabel}
        </label>
        <label className="radio">
          <input
            type="radio"
            name={name}
            checked={!isAvg}
            disabled={!subjects.length}
            onChange={pickSingle}
          />
          Single subject
        </label>
        {!isAvg && (
          <select value={value} onChange={(e) => onChange(e.target.value)}>
            {subjects.map((s) => (
              <option key={s} value={s}>{s}</option>
            ))}
          </select>
        )}
      </div>
    </div>
  );
}
