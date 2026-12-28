import type { CSSProperties } from 'react';
import { X } from 'lucide-react';
import type { PatternCell, PatternFilter, PatternLane, PatternModel } from './patternGrid';
import { classifyPatternOutlier, patternPosition } from './patternGrid';
import './patternGrid.css';

type PatternGridProps = {
  model: PatternModel;
  currentEventId: string | null;
  position: number;
  filter: PatternFilter | null;
  onFilter: (filter: PatternFilter | null) => void;
};

const LANES: readonly { lane: PatternLane; label: string; color: string }[] = [
  { lane: 'kick', label: 'Kick', color: '#ff858b' },
  { lane: 'snare', label: 'Snare', color: '#c6a2ff' },
  { lane: 'hi_hat', label: 'Hi-hat', color: '#f0c96e' },
];

function keyFor(lane: PatternLane, step: number): string {
  return lane + ':' + step;
}

function laneName(lane: PatternLane): string {
  return LANES.find((item) => item.lane === lane)?.label ?? lane;
}

function rateText(cell: PatternCell): string {
  return Math.round(cell.rate * 100) + '%';
}

function describeCell(cell: PatternCell, presentInCurrentBar: boolean, deviation: 'missing' | 'uncommon' | null): string {
  const parts = [
    laneName(cell.lane),
    'sixteenth step ' + (cell.step + 1),
    cell.eventCount + ' detected hits across ' + cell.hitBarCount + ' of ' + cell.eligibleBarCount + ' eligible bars',
    rateText(cell) + ' of eligible bars',
  ];
  if (cell.rare) parts.push('rare step');
  if (deviation === 'missing') parts.push('common step missing in this bar');
  if (deviation === 'uncommon') parts.push('uncommon step present in this bar');
  if (presentInCurrentBar && deviation == null) parts.push('present in the current bar');
  return parts.join('; ') + '.';
}

export function PatternGrid({ model, currentEventId, position, filter, onFilter }: PatternGridProps) {
  const current = patternPosition(model, position);
  const currentHit = currentEventId ? model.hits.get(currentEventId) : undefined;
  const currentBar = currentHit?.bar ?? current?.bar;
  const currentBarCells = currentBar == null ? undefined : model.barCells.get(currentBar);
  const boardStyle = { '--pattern-steps': model.steps } as CSSProperties;
  const progressStyle = { width: current ? Math.round(current.phase * 1000) / 10 + '%' : '0%' };

  return (
    <section className="pattern-grid-card" aria-labelledby="pattern-grid-title">
      <header className="pattern-grid-heading">
        <div>
          <h2 id="pattern-grid-title">Pattern grid</h2>
        </div>
        <div className="pattern-grid-heading-actions">
          {model.available && <span className="pattern-meter">{model.meter}/4</span>}
          {filter && <button className="pattern-filter-clear" type="button" onClick={() => onFilter(null)}>
            Step {filter.step + 1}<X size={13} /><span className="visually-hidden">Clear rhythm filter</span>
          </button>}
        </div>
      </header>

      {!model.available ? (
        <p className="pattern-unavailable">{model.description}</p>
      ) : (
        <>
          <div className="pattern-grid-meta">
            <span title={model.description}>{model.description}</span>
            <span>{model.barCount} bars</span>
          </div>
          <div className="pattern-grid-scroll" data-swipe-shortcuts="off">
            <div className="pattern-board" role="grid" aria-label="Drum rhythm by sixteenth step" style={boardStyle}>
              <div className="pattern-row pattern-ruler-row" role="row">
                <span className="pattern-lane-label pattern-ruler-label" role="rowheader">Lane</span>
                {Array.from({ length: model.steps }, (_, step) => (
                  <span className="pattern-step-number" role="columnheader" key={step}
                    aria-label={'Sixteenth step ' + (step + 1)}>{step + 1}</span>
                ))}
              </div>
              {LANES.map(({ lane, label, color }) => (
                <div className="pattern-row" role="row" key={lane} aria-label={label + ' lane'}>
                  <span className="pattern-lane-label" role="rowheader" style={{ '--lane-color': color } as CSSProperties}>
                    <i aria-hidden="true" />{label}
                  </span>
                  {Array.from({ length: model.steps }, (_, step) => {
                    const cell = model.cells.get(keyFor(lane, step));
                    if (!cell) return <span className="pattern-cell pattern-cell--empty" role="gridcell" key={step} />;
                    const key = keyFor(lane, step);
                    const presentInCurrentBar = currentBarCells?.has(key) ?? false;
                    const outlier = classifyPatternOutlier(cell, presentInCurrentBar);
                    const isCurrentHit = currentHit?.lane === lane && currentHit.step === step;
                    const isFiltered = filter?.lane === lane && filter.step === step;
                    const active = current?.step === step;
                    const className = [
                      'pattern-cell',
                      cell.hitBarCount > 0 ? 'has-hits' : '',
                      cell.common ? 'is-common' : '',
                      outlier.rare ? 'is-rare' : '',
                      outlier.deviation === 'missing' ? 'deviation-missing' : '',
                      outlier.deviation === 'uncommon' ? 'deviation-uncommon' : '',
                      active ? 'is-active-step' : '',
                      isCurrentHit ? 'is-current-hit' : '',
                      isFiltered ? 'is-filtered' : '',
                    ].filter(Boolean).join(' ');
                    const ariaLabel = describeCell(cell, presentInCurrentBar, outlier.deviation);
                    const deviationMark = outlier.deviation === 'missing' ? '−' : outlier.deviation === 'uncommon' ? '+' : '';
                    return (
                      <button type="button" role="gridcell" key={step}
                        className={className}
                        style={{ '--lane-color': color, '--pattern-fill': Math.round(cell.rate * 100) + '%' } as CSSProperties}
                        data-lane={lane} data-step={step}
                        disabled={cell.hitBarCount === 0}
                        aria-label={ariaLabel} aria-pressed={isFiltered}
                        aria-current={active ? 'step' : undefined} title={ariaLabel + ' Select to filter review.'}
                        onClick={() => onFilter(isFiltered ? null : { lane, step })}>
                        <span className="pattern-cell-fill" aria-hidden="true" />
                        <span className="pattern-cell-count" aria-hidden="true">{cell.eventCount > 0 ? cell.eventCount : ''}</span>
                        {(cell.rare || deviationMark) && <span className="pattern-cell-flags" aria-hidden="true">
                          {cell.rare && <i>·</i>}{deviationMark && <b>{deviationMark}</b>}
                        </span>}
                        {isCurrentHit && <span className="visually-hidden">Current detected hit</span>}
                      </button>
                    );
                  })}
                </div>
              ))}
            </div>
          </div>
          <div className="pattern-grid-footer">
            <div className="pattern-grid-legend" aria-label="Pattern grid legend">
              <span><i className="pattern-legend-dot" />Common</span>
              <span><i className="pattern-legend-rare">·</i>Rare</span>
              <span><b>−</b>Missing</span>
              <span><b>+</b>Uncommon</span>
            </div>
            <div className="pattern-progress" aria-label={current
              ? 'Playback is ' + Math.round(current.phase * 100) + ' percent through the current reference bar'
              : 'Playback bar position unavailable'}>
              <span aria-hidden="true"><i style={progressStyle} /></span>
            </div>
          </div>
        </>
      )}
    </section>
  );
}
