import assert from 'node:assert/strict';
import nodeTest from 'node:test';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import {
  editorialLayout, keyboardGeometry, layoutRhythmGems, liveBeatState, measureBeats, projectWaterfall,
  chordInk, renderStageCanvasFrame, roomExposure, scoreClock, scoreMotion, stageSubtitle, waterfallKeyChannel,
} from '../src/stageCanvasRenderer.ts';
import {
  applyStageStyle,
  buildGrooveBars,
  buildLoopPreview,
  grooveAt,
  buildStageAtmosphere,
  buildStageScene,
  contourNotes,
  dominantSteps,
  detectStageStyleId,
  evaluateStageFrame,
  findBestHighlightWindow,
  findBestChorusLoop,
  getDeconstructionStage,
  getDeconstructionStages,
  planDeconstruction,
} from '../src/stageScene.ts';
import { STAGE_STYLE_PROFILES } from '../src/stageScene.ts';
import type { StageStemStats } from '../src/stageScene.ts';
import type { AnalysisResult, EventItem } from '../src/types.ts';

// Run the same fixtures with Vitest globals and the project's built-in Node runner.
const test = (globalThis as typeof globalThis & { test?: typeof nodeTest }).test ?? nodeTest;

function hexLuminance(hex: string): number {
  const [r, g, b] = [1, 3, 5].map(offset => {
    const channel = parseInt(hex.slice(offset, offset + 2), 16) / 255;
    return channel <= 0.04045 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function hexSaturation(hex: string): number {
  const channels = [1, 3, 5].map(offset => parseInt(hex.slice(offset, offset + 2), 16) / 255);
  const high = Math.max(...channels);
  const low = Math.min(...channels);
  const lightness = (high + low) / 2;
  return high === low ? 0 : (high - low) / (1 - Math.abs(2 * lightness - 1));
}

test('atmosphere palettes stay dark, restrained, and readable across extreme artwork', () => {
  const style = STAGE_STYLE_PROFILES.golden;
  const samples = [
    [255, 255, 255, 255], [0, 0, 0, 255], [255, 0, 0, 255],
    [0, 255, 0, 255], [0, 0, 255, 255], [255, 0, 255, 255],
    [255, 255, 0, 255], [0, 255, 255, 255],
  ];
  const backdrop = hexLuminance('#383438');
  for (const sample of samples) {
    const palette = buildStageAtmosphere(new Uint8ClampedArray(sample), 1600, 1600, true, 'auto', style);
    for (const color of [palette.base, palette.primary, palette.secondary]) assert.match(color, /^#[0-9a-f]{6}$/);
    assert.ok(hexLuminance(palette.base) < backdrop, `base must remain dark for ${sample}`);
    for (const accent of [palette.primary, palette.secondary]) {
      assert.ok((hexLuminance(accent) + 0.05) / (backdrop + 0.05) >= 7, `contrast for ${sample}: ${accent}`);
      assert.ok(hexSaturation(accent) <= 0.37, `saturation for ${sample}: ${accent}`);
    }
  }
  const red = buildStageAtmosphere(new Uint8ClampedArray([255, 0, 0, 255]), 500, 500, true, 'auto', style);
  const blue = buildStageAtmosphere(new Uint8ClampedArray([0, 0, 255, 255]), 500, 500, true, 'auto', style);
  assert.notEqual(red.primary, blue.primary, 'the palette should retain the artwork hue');
});

test('atmosphere vinyl selection respects artwork shape, provenance, and overrides', () => {
  const style = STAGE_STYLE_PROFILES.aurora;
  const pixels = new Uint8ClampedArray([50, 90, 150, 255]);
  const art = (width: number, height: number, embedded: boolean, mode: 'auto' | 'on' | 'off') =>
    buildStageAtmosphere(pixels, width, height, embedded, mode, style);
  assert.equal(art(1000, 1000, false, 'auto').vinyl, true);
  assert.equal(art(1600, 900, false, 'auto').vinyl, false);
  assert.equal(art(900, 1600, false, 'auto').vinyl, false);
  assert.equal(art(1600, 900, true, 'auto').vinyl, true);
  assert.equal(art(1600, 900, false, 'on').vinyl, true);
  assert.equal(art(1000, 1000, true, 'off').vinyl, false);
  assert.equal(art(1600, 900, false, 'auto').aspect, 1600 / 900);
  assert.equal(buildStageAtmosphere(null, 0, 0, false, 'auto', style).vinyl, false);
  assert.equal(buildStageAtmosphere(null, 0, 0, false, 'on', style).vinyl, true);
  assert.equal(art(0, 900, true, 'auto').vinyl, false);
});

test('style fallback and artwork palettes survive scene style changes and loop previews', () => {
  const scene = buildStageScene(makeSyntheticSong(), undefined, 100, 'golden');
  assert.deepEqual(scene.atmosphere, buildStageAtmosphere(null, 0, 0, false, 'off', STAGE_STYLE_PROFILES.golden));
  const changed = applyStageStyle(scene, 'cyber');
  assert.deepEqual(changed.atmosphere, buildStageAtmosphere(null, 0, 0, false, 'off', STAGE_STYLE_PROFILES.cyber));
  assert.notEqual(changed.atmosphere.base, scene.atmosphere.base);
  const artwork = buildStageAtmosphere(new Uint8ClampedArray([230, 40, 10, 255]), 800, 800, true, 'auto', scene.style);
  const withArtwork = { ...scene, atmosphere: artwork };
  assert.deepEqual(applyStageStyle(withArtwork, 'cyber').atmosphere, artwork);
  assert.deepEqual(buildLoopPreview(withArtwork, 1, 4, 2).atmosphere, artwork);
});

test('room exposure adapts scrim and vinyl brightness across dark, medium and bright covers', () => {
  const dark = roomExposure(0.12, true, true);
  const medium = roomExposure(0.48, true, true);
  const bright = roomExposure(0.82, true, true);
  const photo = roomExposure(0.48, true, false);
  const empty = roomExposure(0.5, false, false);

  assert.ok(dark.scrimAlpha < medium.scrimAlpha && medium.scrimAlpha < bright.scrimAlpha);
  assert.ok(dark.vinylAlpha > medium.vinylAlpha && medium.vinylAlpha > bright.vinylAlpha);
  assert.ok(dark.vinylAlpha >= 0.32 && dark.vinylAlpha <= 0.40 && bright.vinylAlpha >= 0.22);
  assert.equal(dark.labelDim, 0);
  assert.ok(dark.labelGain > 1 && bright.labelGain === 1);
  assert.ok(bright.labelDim > 0.14 && bright.labelDim <= 0.26);
  assert.ok(photo.scrimAlpha < medium.scrimAlpha);
  assert.ok(empty.scrimAlpha > 0.45 && empty.scrimAlpha < 0.78);
});

test('measure beats snap to measured beat anchors and drive the live beat pulse accurately', () => {
  const rubato = measureBeats({ start: 2, end: 4 }, [2, 2.54, 3.02, 3.47, 4], 4);
  assert.deepEqual(rubato, [2, 2.54, 3.02, 3.47]);
  assert.deepEqual(measureBeats({ start: 0, end: 1.5 }, [], 3), [0, 0.5, 1]);

  const scene = buildStageScene(makeSyntheticSong());
  assert.deepEqual(liveBeatState(scene, 2.0), { beat: 1, phase: 0 });
  assert.equal(liveBeatState(scene, 2.5).beat, 2);
  assert.equal(liveBeatState(scene, 3.0).beat, 3);
  assert.equal(liveBeatState(scene, 3.5).beat, 4);
  assert.ok(Math.abs(liveBeatState(scene, 2.25).phase - 0.5) < 1e-6);
});

test('waterfall key channels never overlap horizontally across all 61 keys and polyphony stays capped', () => {
  const layout = editorialLayout(['harmony', 'bass'], 1920, 1080);
  const keys = keyboardGeometry(layout.keyLeft, layout.keyRight);
  const unit = keys[0].width;
  const channels = keys.map(key => waterfallKeyChannel(key, unit));
  for (let i = 0; i < channels.length - 1; i += 1) {
    assert.ok(
      channels[i].left + channels[i].width < channels[i + 1].left,
      `key ${keys[i].midi} overlaps key ${keys[i + 1].midi}`,
    );
  }
  const song = makeSyntheticSong();
  const dense = [60, 64, 67, 71, 74, 61].map((midi, i) => ({
    instrument: 'other' as const, midi, startTime: 2 + i * 0.08, endTime: 3.4 + i * 0.08, energy: 0.9 - i * 0.05,
  }));
  const scene = buildStageScene(song, undefined, 100, 'auto', [], dense, [], undefined, { other: stem(0.95) });
  for (let t = 2; t <= 3.6; t += 0.05) {
    const active = scene.score.notes.filter(n => n.lane === 'harmony' && n.startTime <= t && n.endTime > t);
    assert.ok(active.length <= 3, `expected <= 3 simultaneous solo voices at t=${t}, got ${active.length}`);
    for (let i = 0; i < active.length; i += 1) {
      for (let j = i + 1; j < active.length; j += 1) {
        assert.ok(Math.abs(active[i].midi - active[j].midi) > 1, 'adjacent semitones must not overlap continuously');
      }
    }
  }
});

test('multi-instrument expanded waterfall separates piano, violin, and cello with progressive Act 1 layers', () => {
  const song = makeSyntheticSong();
  const multiInstruments = [
    { id: 'piano' as const, label: 'Piano', audioStem: 'piano', relRms: 0.42, noteCount: 120 },
    { id: 'violin' as const, label: 'Violin', audioStem: 'other', relRms: 0.78, noteCount: 180 },
    { id: 'cello' as const, label: 'Cello', audioStem: 'other', relRms: 0.78, noteCount: 90 },
  ];
  const bars = [
    // Piano chords across beats
    { instrument: 'other' as const, instrumentTag: 'piano' as const, audioStem: 'piano', midi: 59, startTime: 2.0, endTime: 18.0, energy: 0.85 },
    { instrument: 'other' as const, instrumentTag: 'piano' as const, audioStem: 'piano', midi: 62, startTime: 2.0, endTime: 18.0, energy: 0.82 },
    // Violin melody on top + overlapping D4 with piano to verify clean same-key handoff
    { instrument: 'other' as const, instrumentTag: 'violin' as const, audioStem: 'other', midi: 74, startTime: 2.2, endTime: 18.0, energy: 0.90 },
    { instrument: 'other' as const, instrumentTag: 'violin' as const, audioStem: 'other', midi: 62, startTime: 4.0, endTime: 5.2, energy: 0.75 },
    // Cello bass line (>= 6 notes so cello replaces monophonic bass cleanly)
    ...Array.from({ length: 8 }, (_, k) => ({
      instrument: 'other' as const,
      instrumentTag: 'cello' as const,
      audioStem: 'other',
      midi: k % 2 === 0 ? 43 : 45,
      startTime: 2.0 + k * 2.0,
      endTime: 3.6 + k * 2.0,
      energy: 0.80,
    })),
  ];
  const scene = buildStageScene(
    song, undefined, 100, 'auto', [], bars, [], undefined,
    { other: stem(0.9), bass: stem(0.25) }, multiInstruments,
  );
  assert.equal(scene.detectedInstruments.length, 3);
  const plan = planDeconstruction(scene, 2);
  assert.equal(plan.stages.length, 2);
  assert.equal(plan.stages[0].deconstructBanner, '1/2 · Piano');
  assert.deepEqual(plan.stages[0].activeAudioStems, ['piano']);
  assert.equal(plan.stages[1].deconstructBanner, '2/2 · Full Mix');
  assert.ok(plan.stages[1].activeAudioStems?.includes('other'));

  // Stage 1 projects only Piano notes; Stage 2 projects Piano + Violin + Cello.
  const layout = editorialLayout(scene.activeLanes, 1920, 1080);
  const keys = keyboardGeometry(layout.keyLeft, layout.keyRight);
  const stage1Notes = projectWaterfall(scene, 4.1, layout, keys, () => true, t => t - 4.1, plan.stages[0].activeAudioStems);
  assert.ok(stage1Notes.length > 0 && stage1Notes.every(item => item.note.instrumentTag === 'piano'));
  const stage2Notes = projectWaterfall(scene, 4.1, layout, keys, () => true, t => t - 4.1, plan.stages[1].activeAudioStems);
  const tags = new Set(stage2Notes.map(item => item.note.instrumentTag));
  assert.ok(tags.has('piano') && tags.has('violin') && tags.has('cello'));

  // Verify no two notes overlap on the same key across Piano / Violin / Cello.
  const d4Notes = scene.score.notes.filter(n => n.midi === 62);
  for (let i = 0; i < d4Notes.length; i += 1) {
    for (let j = i + 1; j < d4Notes.length; j += 1) {
      assert.ok(
        Math.min(d4Notes[i].endTime, d4Notes[j].endTime) <= Math.max(d4Notes[i].startTime, d4Notes[j].startTime),
        'same-key multi-instrument notes must hand off without splitting the key',
      );
    }
  }

  // Top-right legend renders Piano, Violin, and Cello icons cleanly in the header.
  const headerTexts: string[] = [];
  const gradient = { addColorStop() {} };
  const ctx = new Proxy({
    globalAlpha: 1,
    measureText: (s: string) => ({ width: s.length * 16 }),
    createLinearGradient: () => gradient,
    createRadialGradient: () => gradient,
    fillText: (s: string, _x: number, y: number) => { if (y < 100) headerTexts.push(s); },
  }, {
    get(target: Record<string, unknown>, prop: string) {
      return prop in target ? target[prop] : () => {};
    },
  }) as unknown as CanvasRenderingContext2D;
  renderStageCanvasFrame(ctx, scene, 4.1, 1920, 1080, { mode: 'rhythmgame', activeAudioStems: plan.stages[1].activeAudioStems });
  assert.ok(headerTexts.includes('Piano') && headerTexts.includes('Violin') && headerTexts.includes('Cello'));
});

test('editorial score reserves the chapter, lyric, chord and note rows for every lane combination', () => {
  const keys = ['vocals', 'harmony', 'bass', 'drums'] as const;
  for (const width of [640, 1280, 1920, 3840]) {
    const height = width * 9 / 16;
    for (let bits = 1; bits < 16; bits++) {
      const lanes = keys.filter((_, i) => bits & (1 << i));
      const layout = editorialLayout(lanes, width, height);
      const { rows, receptorX, right, u, chordY, lyricY, keyTop, keyBottom, waterfallTop, expanded } = layout;
      const selected = rows.filter(y => y > 0);
      assert.equal(expanded, !lanes.includes('drums') && !lanes.includes('vocals'));
      assert.ok(keyBottom < height && keyTop < keyBottom && waterfallTop < keyTop);
      assert.ok(receptorX > 368 * u && right + 33 * u <= width);
      if (expanded) {
        assert.equal(selected.length, 0);
        assert.ok(chordY - 26 * u > 94 * u && chordY + 29 * u < waterfallTop);
        assert.ok(keyTop - waterfallTop > 700 * u);
        continue;
      }
      assert.equal(selected.length, lanes.length);
      assert.ok(selected[0] - 50 * u > 94 * u && selected.at(-1)! + 55 * u < waterfallTop);
      assert.ok(keyTop - waterfallTop >= 145 * u && keyBottom - keyTop >= 85 * u);
      for (let i = 1; i < selected.length; i++) assert.ok(selected[i] - selected[i - 1] > 130 * u);
      if (rows[0]) assert.ok(lyricY - 26 * u > 95 * u && lyricY + 31 * u < rows[0] - layout.staffHeight / 2);
      if (rows[1]) {
        assert.ok(chordY - 26 * u > 96 * u);
        assert.ok(rows[1] - chordY > 65 * u);
        if (rows[0]) assert.ok(chordY - rows[0] > 75 * u);
      }
    }
  }
});

test('fast words and chord changes never print over one another or cross the label column', () => {
  const scene = buildStageScene(makeSyntheticSong(), undefined, 100, 'auto', [], [],
    ['In', 'the', 'evening', 'light', 'again'].map((text, i) =>
      ({ text, startTime: 16 + i * 0.29, endTime: 16.29 + i * 0.29 })),
    { key: null, chords: ['C', 'Dm', 'G', 'C'].map((symbol, i) =>
      ({ symbol, roman: 'VII', quality: 'major', isBorrowed: false, confidence: 0.99,
        startTime: 16 + i * 0.35, endTime: 16.35 + i * 0.35 })) });
  const layout = editorialLayout(scene.activeLanes, 1920, 1080);
  const edges = new Map<number, number>();
  const gradient = { addColorStop() {} };
  const measureText = (s: string) => ({ width: s.length * 40 });
  const ctx = new Proxy({
    globalAlpha: 1, measureText, createLinearGradient: () => gradient, createRadialGradient: () => gradient,
    fillText: (s: string, x: number, y: number, width: number) => {
      if (y < 110 || y > layout.bottom || x < layout.receptorX) return;
      const row = y < layout.chordY - 50 ? 0 : 1;
      assert.ok(x >= (edges.get(row) ?? layout.receptorX), 'no shared ink within a row');
      const end = x + Math.min(measureText(s).width, width);
      assert.ok(end <= layout.right);
      edges.set(row, end);
    },
  }, { get: (target, prop) => Reflect.get(target, prop) ?? (() => undefined) }) as unknown as CanvasRenderingContext2D;
  for (let i = 0; i < 81; i++) {
    edges.clear();
    renderStageCanvasFrame(ctx, scene, 16 + i / 60);
    if (!i) assert.equal(edges.size, 2);
  }
});

test('measured pitches produce legato integer steps and preserve real rests', () => {
  const midi = Array.from({ length: 200 }, (_, i) => i < 65 ? 60 + 0.22 * Math.sin(i) :
    i < 75 ? 72 : i < 95 ? 60 : i < 150 ? 64 : 62);
  const voiced = midi.map((_, i) => !(i >= 113 && i < 118) && !(i >= 150 && i < 172));
  const source = { role: 'lead' as const, instrument: 'vocals' as const, midi, energy: midi.map(() => 0.9), voiced };
  const steps = contourNotes(source, 2);
  assert.deepEqual(steps.map(n => [n.midi, n.startTime, n.endTime]), [[60, 0, 0.95], [64, 0.95, 1.5], [62, 1.72, 2]]);
  assert.deepEqual(contourNotes({ ...source, voiced: voiced.map(() => false) }, 2), []);
  const scene = buildStageScene(makeSyntheticSong(), undefined, 100, 'auto', [], []);
  assert.equal(scene.score.notes.length, 0, 'do not invent pitches from envelope amplitude');
});

test('a common chord needs a confirmed change of tonic to earn a pivot accent', () => {
  const progression = ['C', 'Am', 'D', 'G', 'Em', 'D', 'G'].map((symbol, i) => ({
    startTime: i, endTime: i + 1, symbol, roman: ['I', 'vi', 'II', 'V', 'iii', 'II', 'V'][i],
    quality: symbol.endsWith('m') ? 'minor' : 'major', isBorrowed: symbol === 'D', confidence: 0.9,
  }));
  const make = (count: number) => buildStageScene(makeSyntheticSong(), undefined, 100, 'auto', [], [], [],
    { key: { tonic: 'C', mode: 'major', label: 'C Maj' }, chords: progression.slice(0, count) });
  assert.ok(!make(4).chords.some(c => c.isPivot));
  const scene = make(7);
  assert.deepEqual(scene.chords.filter(c => c.isPivot).map(c => c.symbol), ['Am']);
  assert.equal(scene.key?.label, 'C Maj');
  assert.ok(scene.chords[2].isBorrowed);
  assert.ok(!('isPivot' in progression[1]));
});

test('a strummed chord stays in one register through brief release gaps and octave reinforcement', () => {
  const chord = { startTime: 0, endTime: 1.4, symbol: 'Am', roman: 'vi', quality: 'minor',
    confidence: 0.91, isBorrowed: false };
  const notes = [[0, 0.49, 69, 0.8], [0.04, 0.59, 64, 0.72], [0.29, 0.57, 72, 0.74],
    [0.54, 1.12, 57, 0.73], [0.62, 1.06, 64, 0.77], [1.105, 1.40, 69, 0.73]]
    .map(([startTime, endTime, midi, energy]) => ({ lane: 'harmony' as const, startTime, endTime, midi, energy, accent: false }));
  const original = structuredClone(notes);
  const line = dominantSteps(notes, [chord]);
  assert.deepEqual(line.map(n => [n.startTime, n.endTime, n.midi]), [[0, 1.4, 69]]);
  assert.deepEqual(notes, original);
});

test('splitting a held chord into adjacent analysis windows does not reset its register', () => {
  const chord = { startTime: 0, endTime: 1.2, symbol: 'Am', roman: 'vi', quality: 'minor',
    confidence: 0.91, isBorrowed: false };
  const windows = [{ ...chord, endTime: 0.35 }, { ...chord, startTime: 0.35 }];
  const root = { lane: 'harmony' as const, startTime: 0, endTime: 0.49, midi: 69, energy: 0.8, accent: false };
  const notes = [root, { ...root, startTime: 0.04, endTime: 0.89, midi: 64, energy: 0.65 },
    { ...root, startTime: 0.54, endTime: 1.2, midi: 57 }];
  assert.deepEqual(dominantSteps(notes, windows), dominantSteps(notes, [chord]));
  assert.equal(windows[0].endTime, 0.35, 'staff selection must not rewrite the chord rail');
});

test('a solo keeps triplets and short uneven attacks, and a loud new onset cuts through a sustain', () => {
  const attacks = [0, 0.113, 0.287, 0.401, 0.613];
  const solo = attacks.slice(0, -1).map((startTime, i) => ({ lane: 'harmony' as const,
    midi: [60, 64, 67, 72][i], startTime, endTime: attacks[i + 1], energy: 0.75, accent: false }));
  assert.deepEqual(dominantSteps(solo), solo);
  const melody = dominantSteps([{ ...solo[0], energy: 0.48, endTime: 1.4 }, { ...solo[1], energy: 0.98 }]);
  assert.deepEqual(melody.map(n => [n.midi, n.startTime]), [[60, 0], [64, 0.113], [60, 0.287]]);
});

test('a normal band frame contains no permanent top-center or top-right controls', () => {
  const scene = buildStageScene(makeSyntheticSong());
  const header: string[] = [];
  let matrixCells = 0;
  const gradient = { addColorStop() {} };
  const ctx = new Proxy({
    globalAlpha: 1, measureText: (s: string) => ({ width: s.length * 21 }),
    createLinearGradient: () => gradient, createRadialGradient: () => gradient,
    fillText: (s: string, x: number, y: number) => { if (y < 100 && x > 350) header.push(s); },
    fillRect: (x: number, y: number, w: number, h: number) => {
      if (x > 1450 && y > 0 && y < 98 && w > 10 && w < 32 && h > 10 && h < 32) matrixCells++;
    },
  }, { get: (target, prop) => Reflect.get(target, prop) ?? (() => undefined) }) as unknown as CanvasRenderingContext2D;
  renderStageCanvasFrame(ctx, scene, 19);
  assert.deepEqual(header, []);
  renderStageCanvasFrame(ctx, scene, 16.6);
  assert.deepEqual(header, ['Chorus Drop']);
  assert.equal(matrixCells, 0);
});

test('the staff follows dominant pitches while polyphonic key attacks remain available', () => {
  const note = { lane: 'harmony' as const, midi: 60, energy: 0.72, startTime: 0, endTime: 1, accent: false };
  const chord = [note, { ...note, midi: 64, energy: 0.54 }, { ...note, startTime: 0.47, endTime: 0.5, midi: 84, energy: 1 },
    { ...note, startTime: 1, endTime: 1.44, midi: 67 }];
  assert.deepEqual(dominantSteps(chord).map(n => n.midi), [60, 67]);
  const scene = buildStageScene(makeSyntheticSong(), undefined, 100, 'auto', [],
    chord.map(n => ({ ...n, instrument: 'other' as const })));
  assert.equal(scene.score.notes.filter(n => n.startTime === 0).length, 2);
  assert.deepEqual(scene.score.voices.harmony.steps.map(n => n.midi), [60, 67]);
  assert.ok(scene.score.notes.every(n => n.endTime - n.startTime >= 0.075));
  assert.ok(scene.score.notes[0].accent, 'a measured onset at the downbeat carries an accent');
  const loop = buildLoopPreview(scene, 0.12, 1.38, 1);
  assert.equal(loop.score.notes.length, scene.score.notes.length * 2);
  assert.equal(loop.score.voices.harmony.steps[0].startTime, 0.12);
  assert.ok(Math.abs(loop.score.voices.harmony.steps.at(-1)!.endTime - 2.64) < 1e-8);
});

test('keyboard spans C2 to C7 with separate accidentals and exact attack and release boundaries', () => {
  const scene = buildStageScene(makeSyntheticSong(), undefined, 100, 'auto', [],
    [36, 37, 96].map((midi, i) => ({ instrument: 'other' as const, midi, energy: 0.82, startTime: 1 + i, endTime: 1.5 + i })));
  const layout = editorialLayout(scene.activeLanes, 1920, 1080);
  const keys = keyboardGeometry(layout.keyLeft, layout.keyRight);
  assert.deepEqual([keys[0].midi, keys[60].midi, keys.filter(k => k.black).length], [36, 96, 25]);
  assert.ok(keys.every((key, i) => i === 0 || key.center > keys[i - 1].center));
  assert.equal(keys[1].center, (keys[0].center + keys[2].center) / 2);
  assert.equal(keys[1].black, true);
  assert.ok(keys[60].center + keys[60].width / 2 <= layout.keyRight + 1e-6);
  const project = (t: number, enabled = true) =>
    projectWaterfall(scene, t, layout, keys, () => enabled, time => scoreClock(time, 2) - scoreClock(t, 2));
  assert.equal(project(1, false).length, 0);
  for (const [i, midi] of [36, 37, 96].entries()) {
    const t = 1 + i;
    const at = project(t)[0];
    assert.equal(at.key.midi, midi);
    assert.ok(at.held);
    assert.equal(at.bottom, layout.keyTop);
    const before = project(t - 1 / 60)[0];
    assert.ok(before.bottom < layout.keyTop && before.top >= layout.waterfallTop && !before.held);
    assert.ok(!project(t + 0.5).some(n => n.key.midi === midi));
  }
});

test('the horizontal clock ramps smoothly from two bars to 1.4 while the keyboard retains its rush', () => {
  const step = 1 / 60;
  const speed = (t: number) => (scoreClock(t + step, 12) - scoreClock(t, 12)) / step;
  assert.ok(Math.abs(speed(9) - 1) < 1e-8);
  assert.ok(Math.abs(speed(13) - 2 / 1.4) < 1e-8);
  for (let i = 600; i < 810; i++) {
    const t = i * step;
    assert.ok(speed(t) > 0 && Math.abs(speed(t) - speed(t - step)) < 0.007);
    assert.ok(scoreClock(16, 12) - scoreClock(t + step, 12) < scoreClock(16, 12) - scoreClock(t, 12));
  }
});

test('two-bar framing uses measured beats at ballad and fast rock tempos, including Act 1 full mix', () => {
  for (const bpm of [79, 81, 143]) {
    const song = makeSyntheticSong();
    const beat = 60 / bpm;
    song.bpm = 100; // A stale metadata estimate must not replace a measured pulse.
    song.beats = Array.from({ length: 43 }, (_, i) => i * beat);
    song.downbeats = song.beats.filter((_, i) => i % 4 === 0);
    const scene = buildStageScene(song);
    assert.ok(Math.abs(scene.barSeconds - 4 * beat) < 1e-8);
    const layout = editorialLayout(scene.activeLanes, 1920, 1080);
    const fraction = (layout.receptorX - layout.left) / (layout.right - layout.left);
    assert.ok(Math.abs(fraction - 0.175) < 1e-8);
    const normal = scoreMotion(scene, evaluateStageFrame(scene, 4), { showcaseDrop: 16 });
    const mix = scoreMotion(scene, evaluateStageFrame(scene, 20), { ...getDeconstructionStage(3), deconstructFullMix: true });
    const chorus = scoreMotion(scene, evaluateStageFrame(scene, 20), { showcaseDrop: 16 });
    for (const [motion, time] of [[normal, 4], [mix, 20]] as const) {
      assert.equal(motion.horizontal(time), 0);
      assert.ok(Math.abs(motion.horizontal(time - 0.35 * scene.barSeconds) + fraction) < 1e-8);
      assert.ok(Math.abs(motion.horizontal(time + 1.65 * scene.barSeconds) - (1 - fraction)) < 1e-8);
    }
    assert.ok(Math.abs(chorus.horizontal(20 + 1.4 * scene.barSeconds) - 1) < 1e-8);
    assert.ok(Math.abs(chorus.distance(21) - 2.3) < 1e-8);
  }
});

test('measure framing survives missing drum stems and loops beginning between downbeats', () => {
  const song = makeSyntheticSong();
  song.downbeats = song.beats.filter((_, i) => i % 2 === 0);
  const scene = buildStageScene(song, undefined, 100, 'auto', [], [], [], undefined,
    { other: stem(0.90), bass: stem(0.20) });
  assert.deepEqual(scene.grooves, []);
  assert.deepEqual(scene.measures.slice(0, 3), [
    { start: 0, end: 2, even: false }, { start: 2, end: 4, even: true }, { start: 4, end: 6, even: false },
  ]);
  const preview = buildLoopPreview(scene, 1, 5, 1);
  assert.equal(preview.barSeconds, scene.barSeconds);
  const visible = preview.measures.filter(m => m.end > 1 && m.start < 9);
  assert.deepEqual(visible.map(m => m.start), [0, 2, 4, 6, 8]);
  assert.ok(visible.every((m, i) => !i || m.even !== visible[i - 1].even));
});

test('measure boundaries span the band or waterfall and meet the cursor or keys at beat one', () => {
  for (const expanded of [false, true]) {
    const scene = buildStageScene(makeSyntheticSong(), undefined, 100, 'auto', [], [], [], undefined,
      expanded ? { other: stem(0.88), bass: stem(0.3) } : undefined);
    const layout = editorialLayout(scene.activeLanes, 1920, 1080);
    const rects: number[][] = [];
    const gradient = { addColorStop() {} };
    const ctx = new Proxy({
      globalAlpha: 1, measureText: (s: string) => ({ width: s.length * 20 }),
      createLinearGradient: () => gradient, createRadialGradient: () => gradient,
      fillRect: (...args: number[]) => { rects.push(args); },
    }, { get: (target, prop) => Reflect.get(target, prop) ?? (() => undefined) }) as unknown as CanvasRenderingContext2D;
    renderStageCanvasFrame(ctx, scene, 2, 1920, 1080, { showcaseDrop: 16 });
    if (expanded) {
      const width = layout.keyRight - layout.keyLeft;
      assert.ok(rects.some(([x, y, w, h]) => x === layout.keyLeft && w === width && h === 1.25 && y + h / 2 === layout.keyTop));
      assert.ok(rects.some(([x, y, w, h]) => x === layout.keyLeft && w === width && h > 100
        && y > layout.waterfallTop && Math.abs(y + h - layout.keyTop) < 1e-6));
    } else {
      const height = layout.bottom - layout.top;
      assert.ok(rects.some(([x, y, w, h]) => y === layout.top && h === height && w === 1.25 && x + w / 2 === layout.receptorX));
      assert.ok(rects.some(([x, y, w, h]) => y === layout.top && h === height && x === layout.receptorX && w > 100));
    }
  }
});

test('intertitles fade briefly at an entry or producer cue, then leave the header empty', () => {
  const scene = buildStageScene(makeSyntheticSong());
  const layer = (age: number) => stageSubtitle(scene, 16.5, { ...getDeconstructionStage(2), deconstructElapsed: age });
  assert.equal(layer(0), null);
  assert.ok(layer(0.1)!.alpha < layer(0.4)!.alpha);
  assert.deepEqual(layer(1), { text: '+ Guitar', alpha: 1 });
  assert.ok(layer(2.1)!.alpha < 1);
  assert.equal(layer(2.25), null, 'no source cue leaks into the quiet part of Act 1');
  for (const label of ['Chorus Drop', 'Drum Fill', 'Bass In', 'Bass Out', 'Borrowed Chord'] as const) {
    scene.arrangementCues = [{ time: 12, label }];
    assert.equal(stageSubtitle(scene, 11.99), null);
    assert.deepEqual(stageSubtitle(scene, 13), { text: label, alpha: 1 });
    assert.equal(stageSubtitle(scene, 13, { handoffVisibility: 0 }), null);
    assert.equal(stageSubtitle(scene, 14.26), null);
  }
  scene.arrangementCues = [{ time: 12, label: 'Drum Fill' }, { time: 13.2, label: 'Chorus Drop' }];
  assert.ok(stageSubtitle(scene, 13.15)!.alpha < 0.1);
  assert.equal(stageSubtitle(scene, 13.5)?.text, 'Chorus Drop');
});

test('only the sounding chord is bright and underlined at the exact onset', () => {
  const chord = { startTime: 3.27, endTime: 4.58, symbol: 'E', roman: 'III', quality: 'major',
    confidence: 0.91, isBorrowed: false };
  for (const c of [chord, { ...chord, isBorrowed: true }, { ...chord, isPivot: true }]) {
    assert.deepEqual(chordInk(c, 3.269), { color: '#D6C9B8', alpha: 0.52, underline: null });
    const sounding = chordInk(c, 3.27)!;
    assert.equal(sounding.alpha, 1);
    assert.equal(sounding.color, c === chord ? '#FFF6E5' : '#FFB39F');
    assert.ok(sounding.underline);
    assert.deepEqual(chordInk(c, 4.579), sounding);
    assert.equal(chordInk(c, 4.58), null);
  }
});

test('pure instrumentals get the tall waterfall, with only the currently audible layers lit', () => {
  const stats = { other: stem(0.96), bass: stem(0.22) };
  const bass = { role: 'bass' as const, instrument: 'bass' as const, midi: new Array(3200).fill(33),
    energy: new Array(3200).fill(0.85) };
  const scene = buildStageScene(makeSyntheticSong(), undefined, 100, 'auto', [bass],
    [{ instrument: 'other', midi: 66, startTime: 2, endTime: 3, energy: 0.85 }], [], undefined, stats);
  const layout = editorialLayout(scene.activeLanes, 1920, 1080);
  assert.ok(layout.expanded && layout.keyTop === 895 && layout.keyBottom === 1020);
  const keys = keyboardGeometry(layout.keyLeft, layout.keyRight);
  const falling = projectWaterfall(scene, 2, layout, keys, lane => lane === 'bass', t => t - 2);
  assert.deepEqual(falling.map(n => [n.note.lane, n.note.midi, n.key.midi]), [['bass', 33, 45]]);
  assert.equal(stageSubtitle(scene, 2, { ...getDeconstructionStages(scene)[0], deconstructElapsed: 1 })?.text, 'Bass');
  assert.equal(editorialLayout(['vocals', 'bass'], 1920, 1080).expanded, false);
  assert.equal(editorialLayout(['harmony', 'drums'], 1920, 1080).expanded, false);
});

function makeSyntheticSong(): AnalysisResult {
  const duration = 32;
  const bpm = 120; // 0.5s per beat, 2.0s per 4/4 bar -> 16 bars
  const beats = Array.from({ length: 64 }, (_, i) => i * 0.5);
  const downbeats = beats.filter((_, i) => i % 4 === 0);

  // Bars 1-6 (0..12s): quiet verse (low amplitude, sparse drums, no bass)
  // Bars 7-8 (12..16s): drum-fill build-up (dense snare fill)
  // Bars 9-14 (16..28s): explosive chorus (high amplitude across all stems + driving drums)
  // Bars 15-16 (28..32s): outro
  const bins = 320;
  const waveform = Array.from({ length: bins }, (_, i) => {
    const t = (i / bins) * duration;
    if (t < 12) return 0.22;
    if (t < 16) return 0.42 + 0.2 * ((t - 12) / 4);
    if (t < 28) return 0.94;
    return 0.3;
  });

  const vocals = waveform.map((v, i) => ((i / bins) * duration >= 4 ? v * 0.85 : 0.02));
  const drums = waveform.map((v, i) => ((i / bins) * duration >= 12 ? Math.min(1, v * 0.95) : 0.28));
  const bass = waveform.map((v, i) => ((i / bins) * duration >= 16 ? 0.9 : 0.01));
  const other = waveform.map((v, i) => ((i / bins) * duration >= 16 ? 0.88 : 0.15));

  const events: EventItem[] = [];
  let id = 1;
  for (let i = 0; i < beats.length; i += 1) {
    const t = beats[i];
    if (t < 12) {
      if (i % 2 === 0) {
        events.push({
          id: `e${id++}`,
          timestamp: t,
          duration: 0.05,
          instrument: 'drums',
          event_type: i % 4 === 0 ? 'kick' : 'snare',
          beat_position: null,
          confidence: 0.9,
          confidence_kind: 'model',
          verified: false,
          source: 'model',
          original: null,
          method: 'cnn',
        });
      }
    } else if (t < 16) {
      // Dense 16th-note drum fill build-up!
      for (let sub = 0; sub < 4; sub += 1) {
        events.push({
          id: `e${id++}`,
          timestamp: t + sub * 0.125,
          duration: 0.04,
          instrument: 'drums',
          event_type: sub === 0 ? 'kick' : 'snare',
          beat_position: null,
          confidence: 0.92,
          confidence_kind: 'model',
          verified: false,
          source: 'model',
          original: null,
          method: 'cnn',
        });
      }
    } else if (t < 28) {
      events.push({
        id: `e${id++}`,
        timestamp: t,
        duration: 0.05,
        instrument: 'drums',
        event_type: i % 2 === 0 ? 'kick' : 'snare',
        beat_position: null,
        confidence: 0.95,
        confidence_kind: 'model',
        verified: true,
        source: 'human',
        original: null,
        method: 'cnn',
      });
      events.push({
        id: `e${id++}`,
        timestamp: t + 0.25,
        duration: 0.03,
        instrument: 'drums',
        event_type: 'hi_hat',
        beat_position: null,
        confidence: 0.88,
        confidence_kind: 'model',
        verified: false,
        source: 'model',
        original: null,
        method: 'cnn',
      });
    }
  }

  return {
    schema_version: 1,
    id: '0123456789abcdef0123456789abcdef',
    filename: 'Chorus_Drop_Fixture.flac',
    duration,
    sample_rate: 44100,
    revision: 1,
    bpm,
    beats,
    downbeats,
    time_signature: '4/4',
    grid: { beats_per_bar: 4, first_downbeat_index: 0, source: 'human' },
    tracks: [
      { instrument: 'vocals', available: true, audio_url: null, method: 'htdemucs', peaks: vocals },
      { instrument: 'drums', available: true, audio_url: null, method: 'htdemucs', peaks: drums },
      { instrument: 'bass', available: true, audio_url: null, method: 'htdemucs', peaks: bass },
      { instrument: 'other', available: true, audio_url: null, method: 'htdemucs', peaks: other },
    ],
    events,
    warnings: [],
    provenance: {},
    waveform,
  };
}

test('buildStageScene classifies calm verse, buildup drum fill, and chorus drop', () => {
  const scene = buildStageScene(makeSyntheticSong());
  assert.equal(scene.bars.length, 16);

  const verseBar = scene.bars[2]; // 4..6s
  const buildupBar = scene.bars[7]; // 14..16s right before chorus
  const chorusBar = scene.bars[8]; // 16..18s chorus drop!

  assert.equal(verseBar.section, 'calm');
  assert.equal(buildupBar.section, 'buildup');
  assert.equal(chorusBar.section, 'chorus');
  assert.equal(chorusBar.isDropBar, true);
  assert.ok(scene.dropTimes.includes(16), 'expected drop timestamp at 16.0s');
  assert.ok(
    scene.stemEntries.some((entry) => entry.instrument === 'bass' && entry.time === 16),
    'expected Bass entry cue at chorus drop',
  );
});

test('evaluateStageFrame accelerates scroll speed in chorus and fires drop shockwave', () => {
  const scene = buildStageScene(makeSyntheticSong());
  const calmFrame = evaluateStageFrame(scene, 5.0);
  const buildupFrame = evaluateStageFrame(scene, 15.6);
  const dropFrame = evaluateStageFrame(scene, 16.02);
  const chorusMidFrame = evaluateStageFrame(scene, 20.0);

  assert.ok(
    chorusMidFrame.pixelsPerSecondFactor > calmFrame.pixelsPerSecondFactor * 1.85,
    `expected chorus speed factor (${chorusMidFrame.pixelsPerSecondFactor}) > 1.85x calm (${calmFrame.pixelsPerSecondFactor})`,
  );
  assert.ok(buildupFrame.buildupCharge > 0.7, 'expected buildup charge near end of fill');
  assert.ok(dropFrame.dropShockwave > 0.9, 'expected strong shockwave right after chorus drop');
  assert.ok(dropFrame.kickImpulse > 0.85, 'expected kick impulse on chorus downbeat');
});

test('findBestHighlightWindow centers around the strongest buildup-to-chorus drop', () => {
  const scene = buildStageScene(makeSyntheticSong());
  const clip = findBestHighlightWindow(scene, 16);
  assert.equal(clip.dropTime, 16);
  assert.ok(clip.start < 12 && clip.end > 20, `expected clip [${clip.start}, ${clip.end}] to span buildup and chorus`);
});


test('detectStageStyleId adapts style profile across ballad, EDM, rock, and pop genres', () => {
  const balladStyle = detectStageStyleId({
    bpm: 78,
    duration: 180,
    stemMeans: { vocals: 0.55, piano: 0.48, bass: 0.14, drums: 0.06 },
    drumHitCount: 90,
    kickCount: 40,
    dynamicSpan: 0.35,
  });
  assert.equal(balladStyle, 'golden');

  const edmStyle = detectStageStyleId({
    bpm: 128,
    duration: 180,
    stemMeans: { vocals: 0.22, bass: 0.62, drums: 0.54, other: 0.32 },
    drumHitCount: 540,
    kickCount: 310,
    dynamicSpan: 0.48,
  });
  assert.equal(edmStyle, 'cyber');

  const rockStyle = detectStageStyleId({
    bpm: 144,
    duration: 190,
    stemMeans: { vocals: 0.46, drums: 0.44, bass: 0.38, other: 0.49 },
    drumHitCount: 920,
    kickCount: 280,
    dynamicSpan: 0.58,
  });
  assert.equal(rockStyle, 'anthem');

  const popStyle = detectStageStyleId({
    bpm: 108,
    duration: 200,
    stemMeans: { vocals: 0.52, drums: 0.28, bass: 0.29, other: 0.36 },
    drumHitCount: 360,
    kickCount: 150,
    dynamicSpan: 0.36,
  });
  assert.equal(popStyle, 'aurora');
});

test('applyStageStyle updates palette, punch damping, and smoothed envelopes', () => {
  const base = buildStageScene(makeSyntheticSong(), undefined, 100, 'cyber');
  assert.equal(base.style.id, 'cyber');

  const gentler = applyStageStyle(base, 'golden');
  assert.equal(gentler.style.id, 'golden');
  assert.ok(gentler.style.punchGain < base.style.punchGain, 'golden ballad should damp camera punch compared to cyber');
  assert.ok(gentler.style.curveSmoothing > base.style.curveSmoothing, 'golden ballad should smooth curves more than cyber');
  assert.notEqual(gentler.tracks[0]?.color, base.tracks[0]?.color);
});

test('buildStageScene segments melody contours into phrases, bridges consonant gaps, and steps bass notes', () => {
  const song = makeSyntheticSong();
  const hz = 100;
  const n = song.duration * hz;
  const vocalMidi = new Array<number>(n).fill(0);
  const vocalEnergy = new Array<number>(n).fill(0);
  const vocalVoiced = new Array<number>(n).fill(0);

  // Phrase 1: 1.00s..2.20s with a 50ms consonant gap at 1.50..1.55s (should bridge into ONE phrase!)
  // Pause: 2.20s..2.80s (600ms rest -> must split!)
  // Phrase 2: 2.80s..4.00s soaring higher in pitch
  for (let i = 100; i < 220; i += 1) {
    if (i >= 150 && i < 155) continue;
    vocalMidi[i] = 58 + (i - 100) * 0.03;
    vocalEnergy[i] = 0.65;
    vocalVoiced[i] = 1;
  }
  for (let i = 280; i < 400; i += 1) {
    vocalMidi[i] = 66;
    vocalEnergy[i] = 0.85;
    vocalVoiced[i] = 1;
  }

  // Bass: 5.00s..6.00s at MIDI 34, then steps cleanly to MIDI 39 at 6.00s..7.00s (must split into 2 stepping capsules!)
  const bassMidi = new Array<number>(n).fill(0);
  const bassEnergy = new Array<number>(n).fill(0);
  const bassVoiced = new Array<number>(n).fill(0);
  for (let i = 500; i < 700; i += 1) {
    bassMidi[i] = i < 600 ? 34 : 39;
    bassEnergy[i] = 0.75;
    bassVoiced[i] = 1;
  }

  const scene = buildStageScene(song, undefined, hz, 'auto', [
    { instrument: 'vocals', role: 'lead', midi: vocalMidi, energy: vocalEnergy, voiced: vocalVoiced },
    { instrument: 'bass', role: 'bass', midi: bassMidi, energy: bassEnergy, voiced: bassVoiced },
  ]);

  const leadPhrases = scene.melodyPhrases.filter((p) => p.role === 'lead');
  const bassPhrases = scene.melodyPhrases.filter((p) => p.role === 'bass');

  assert.equal(leadPhrases.length, 2, 'brief 50ms consonant gap should bridge while 600ms rest splits');
  assert.ok(leadPhrases[1].meanMidi > leadPhrases[0].meanMidi + 4, 'second vocal phrase should sit higher in pitch');
  assert.equal(bassPhrases.length, 2, '5-semitone bass root step should articulate into two distinct bass note capsules');
  assert.ok(scene.pitchRange.minMidi < 35 && scene.pitchRange.maxMidi > 65);
});

test('buildStageScene produces integer-MIDI piano bricks and non-overlapping rhythm-game lane notes', () => {
  const song = makeSyntheticSong();
  const scene = buildStageScene(song);

  assert.ok(scene.pianoBricks.length > 0, 'expected quantized piano bricks');
  for (const brick of scene.pianoBricks) {
    assert.equal(brick.midi, Math.round(brick.midi), 'every piano brick must snap to an exact integer MIDI key');
    assert.ok(brick.endTime > brick.startTime, 'every piano brick must have positive duration');
  }
  assert.equal(scene.keyboardRange.minMidi % 12, 0, 'keyboard bottom should align to a C key');
  assert.equal(scene.keyboardRange.maxMidi % 12, 0, 'keyboard top should align to a C key');

  assert.ok(scene.rhythmNotes.length > 0, 'expected rhythm-game notes');
  for (const laneIdx of [0, 1, 2, 3]) {
    const laneNotes = scene.rhythmNotes.filter((n) => n.laneIndex === laneIdx);
    for (let i = 0; i < laneNotes.length - 1; i += 1) {
      assert.ok(
        laneNotes[i].endTime <= laneNotes[i + 1].startTime + 1e-6,
        `expected non-overlapping notes in lane ${laneIdx}`,
      );
    }
  }
});

test('buildStageScene groups ultra-rapid lyric words and guarantees non-overlapping word windows', () => {
  const song = makeSyntheticSong();
  const scene = buildStageScene(song, undefined, 100, 'auto', undefined, undefined, [
    { text: 'keep', startTime: 16.0, endTime: 16.15 },
    { text: 'you', startTime: 16.16, endTime: 16.32 },
    { text: 'dirty', startTime: 16.5, endTime: 16.95 },
    { text: 'secret,', startTime: 16.9, endTime: 17.6 },
  ]);

  assert.equal(scene.lyricWords.length, 3, 'rapid <0.24s function words should merge into one mobile-readable token');
  assert.equal(scene.lyricWords[0].text, 'keep you');
  assert.equal(scene.lyricWords[2].text, 'secret');
  for (let i = 0; i < scene.lyricWords.length - 1; i += 1) {
    assert.ok(scene.lyricWords[i].endTime <= scene.lyricWords[i + 1].startTime);
  }
});

test('buildStageScene integrates key, Roman numerals and high-confidence borrowed chords', () => {
  const scene = buildStageScene(makeSyntheticSong(), undefined, 100, 'auto', undefined, undefined, undefined, {
    key: { tonic: 'Bb', mode: 'major', label: 'Bb Maj' },
    chords: [
      { startTime: 21, endTime: 22, symbol: 'Ab', roman: 'bVII', quality: 'major', isBorrowed: true, confidence: 0.92 },
      { startTime: 16, endTime: 19, symbol: 'Bb', roman: 'I', quality: 'major', isBorrowed: false, confidence: 0.9 },
      { startTime: 18, endTime: 20, symbol: 'F', roman: 'V', quality: 'major', isBorrowed: false, confidence: 1.2 },
      { startTime: 22, endTime: 23, symbol: 'Ab', roman: 'bVII', quality: 'major', isBorrowed: true, confidence: 0.95 },
      { startTime: 25, endTime: 26, symbol: 'Ebm', roman: 'IVm', quality: 'minor', isBorrowed: true, confidence: 0.79 },
      { startTime: 30, endTime: 29, symbol: 'Gm', roman: 'vi', quality: 'minor', isBorrowed: false, confidence: 0.9 },
    ],
  });
  assert.deepEqual(scene.key, { tonic: 'Bb', mode: 'major', label: 'Bb Maj' });
  assert.deepEqual(scene.chords.map((chord) => chord.roman), ['I', 'V', 'bVII', 'bVII', 'IVm']);
  assert.equal(scene.chords[0].endTime, 18, 'overlapping windows must have a single active chord');
  assert.equal(scene.chords[1].confidence, 1);
  assert.deepEqual(scene.arrangementCues.filter((cue) => cue.label === 'Borrowed Chord'), [
    { time: 21, label: 'Borrowed Chord' },
  ]);
  assert.equal(buildStageScene(makeSyntheticSong()).key, null);
});

test('arrangement cues identify a drum fill and the following chorus drop', () => {
  const scene = buildStageScene(makeSyntheticSong());
  assert.ok(scene.arrangementCues.some((cue) => cue.label === 'Drum Fill' && cue.time === 14));
  assert.ok(scene.arrangementCues.some((cue) => cue.label === 'Chorus Drop' && cue.time === 16));
  assert.ok(scene.arrangementCues.every((cue, index, cues) => index === 0 || cue.time - cues[index - 1].time >= 1.1));
  // Bass and a borrowed chord also arrive at the drop. Only one pill can own this beat.
  const withBorrowed = buildStageScene(makeSyntheticSong(), undefined, 100, 'auto', [], [], [], {
    key: { tonic: 'Bb', mode: 'major', label: 'Bb Maj' },
    chords: [{ startTime: 16, endTime: 18, symbol: 'Ab', roman: 'bVII', quality: 'major', isBorrowed: true, confidence: 0.97 }],
  });
  assert.deepEqual(withBorrowed.arrangementCues.filter((cue) => cue.time === 16), [{ time: 16, label: 'Chorus Drop' }]);
});

test('bass cues require two silent bars and a sustained, dramatic return', () => {
  const song = makeSyntheticSong();
  const bass = song.tracks.find((track) => track.instrument === 'bass')!;
  bass.peaks = song.waveform!.map((_, index) => {
    const time = index / song.waveform!.length * song.duration;
    return time < 6 || time >= 10 ? 0.9 : 0.01;
  });
  const cues = buildStageScene(song).arrangementCues;
  assert.ok(cues.some((cue) => cue.label === 'Bass Out' && cue.time === 6));
  assert.ok(cues.some((cue) => cue.label === 'Bass In' && cue.time === 10));

  // A short energy spike during the fill must not obscure a real re-entry.
  bass.peaks = song.waveform!.map((_, index) => {
    const time = index / song.waveform!.length * song.duration;
    return time < 6 || time >= 12 ? 0.9 : 0.01;
  });
  const returnDuringBuild = buildStageScene(song).arrangementCues;
  assert.ok(returnDuringBuild.some((cue) => cue.label === 'Bass In' && cue.time === 12));
  assert.deepEqual(returnDuringBuild.filter((cue) => cue.label === 'Chorus Drop').map((cue) => cue.time), [16]);

  bass.peaks = song.waveform!.map((_, index) => {
    const time = index / song.waveform!.length * song.duration;
    return time >= 6 && time < 8 ? 0.01 : 0.9;
  });
  assert.ok(!buildStageScene(song).arrangementCues.some((cue) => cue.label === 'Bass Out'));
});

test('deconstruction stages progressively enable the four lanes with matching banners', () => {
  const expected = [
    { activeLanes: ['drums'], deconstructBanner: '1/4 · Drums' },
    { activeLanes: ['drums', 'bass'], deconstructBanner: '2/4 · + Bass' },
    { activeLanes: ['drums', 'bass', 'harmony'], deconstructBanner: '3/4 · + Guitar' },
    { activeLanes: ['drums', 'bass', 'harmony', 'vocals'], deconstructBanner: '4/4 · Full Mix' },
  ];
  for (let index = 0; index < expected.length; index += 1) {
    assert.deepEqual(getDeconstructionStage(index), expected[index]);
  }
  assert.deepEqual(getDeconstructionStage(-1), expected[0]);
  assert.deepEqual(getDeconstructionStage(99), expected[3]);
  const first = getDeconstructionStage(0);
  first.activeLanes.push('vocals');
  assert.deepEqual(getDeconstructionStage(0).activeLanes, ['drums']);
});

test('transient subtitles track progressive layers without leaking muted chord or lyric content', () => {
  const scene = buildStageScene(makeSyntheticSong(), undefined, 100, 'auto', [], [], [
    { text: 'sing', startTime: 16, endTime: 17.5 },
  ], {
    key: { tonic: 'Bb', mode: 'major', label: 'Bb Maj' },
    chords: [{ startTime: 16, endTime: 18, symbol: 'Bb', roman: 'I', quality: 'major', isBorrowed: false, confidence: 0.92 }],
  });
  const labels = new Set<string>();
  const gradient = { addColorStop() {} };
  const ctx = new Proxy({
    globalAlpha: 1,
    createLinearGradient: () => gradient,
    createRadialGradient: () => gradient,
    measureText: (text: string) => ({ width: text.length * 20 }),
    fillText: (text: string) => labels.add(text),
  }, {
    get: (target, prop) => Reflect.get(target, prop) ?? (() => undefined),
  }) as unknown as CanvasRenderingContext2D;

  for (let index = 0; index < 4; index += 1) {
    labels.clear();
    const options = getDeconstructionStage(index);
    const frame = renderStageCanvasFrame(ctx, scene, 16.4, 1920, 1080, { ...options, deconstructElapsed: 0.4 });
    const cue = stageSubtitle(scene, frame.time, { ...options, deconstructElapsed: 0.4 });
    assert.equal(cue?.text, ['Drums', '+ Bass', '+ Guitar', 'Full Mix'][index]);
    assert.ok(labels.has(cue!.text));
    assert.ok(!labels.has('Chorus'));
    assert.ok(!labels.has('Chorus Drop') && !labels.has(scene.title));
    assert.equal(labels.has('I · Bb'), index >= 2);
    assert.ok(labels.has('Bb Maj'), 'the key stays visible even during the drums-only pass');
    assert.equal(labels.has('sing'), index === 3);
    assert.equal((frame.stemLevels.bass ?? 0) > 0, index >= 1);
    assert.equal((frame.stemLevels.vocals ?? 0) > 0, index === 3);
    assert.equal(frame.dropShockwave > 0, index === 3);
  }
  labels.clear();
  renderStageCanvasFrame(ctx, scene, 16.4);
  assert.ok(labels.has('Chorus Drop') && !labels.has(scene.title));
  assert.ok(!labels.has('Chorus') && !labels.has('Full Mix'));
  labels.clear();
  renderStageCanvasFrame(ctx, scene, 19);
  assert.ok(!labels.has('Chorus Drop'));
  assert.ok(!labels.has('Full Mix') && !labels.has('+ Bass'));
});

test('chorus loop selection favors all layers and avoids missing downbeats', () => {
  const scene = buildStageScene(makeSyntheticSong());
  assert.deepEqual(findBestChorusLoop(scene, 4), { start: 16, end: 24 });
  const vocals = scene.tracks.find((track) => track.instrument === 'vocals')!;
  vocals.envelope.fill(0, 16 * vocals.sampleRateHz, 20 * vocals.sampleRateHz);
  const stronger = findBestChorusLoop(scene, 4);
  assert.ok(stronger.start >= 20 && stronger.end <= 28);
  scene.downbeats = scene.downbeats.filter((time) => time !== 22);
  const gapSafe = findBestChorusLoop(scene, 4);
  assert.ok(gapSafe.end <= 20 || gapSafe.start >= 24, 'a missing downbeat cannot count as a full bar');
  assert.deepEqual(findBestChorusLoop({ ...scene, duration: 1, bars: [], beats: [], downbeats: [] }), { start: 0, end: 1 });
});

test('loop preview clips intervals and repeats only the selected source window', () => {
  const scene = buildStageScene(makeSyntheticSong());
  const note = { laneKey: 'harmony' as const, laneIndex: 1, instrument: 'other' as const,
    color: '#ffffff', kind: 'hold' as const, energy: 0.8 };
  scene.rhythmNotes = [
    { ...note, id: 'a', startTime: 9, endTime: 11 },
    { ...note, id: 'b', startTime: 13, endTime: 15 },
    { ...note, id: 'future', startTime: 15, endTime: 16 },
  ];
  scene.lyricWords = [{ id: 'word', text: 'hello', startTime: 13, endTime: 15, energy: 0.7 }];
  scene.chords = [{ startTime: 9, endTime: 11, symbol: 'Bb', roman: 'I', quality: 'major', isBorrowed: false, confidence: 0.9 }];
  scene.chordConnectors = [{ time: 10, minLaneIndex: 0, maxLaneIndex: 2 }, { time: 14, minLaneIndex: 0, maxLaneIndex: 3 }];
  scene.beats = [9, 10, 11, 13, 14, 15];
  const preview = buildLoopPreview(scene, 10, 14, 1);
  assert.deepEqual(preview.rhythmNotes.map((item) => [item.startTime, item.endTime]), [[10, 11], [13, 14], [14, 15], [17, 18]]);
  assert.equal(new Set(preview.rhythmNotes.map((item) => item.id)).size, 4);
  assert.deepEqual(preview.lyricWords.map((item) => [item.startTime, item.endTime]), [[13, 14], [17, 18]]);
  assert.deepEqual(preview.chords.map((item) => [item.startTime, item.endTime]), [[10, 11], [14, 15]]);
  assert.deepEqual(preview.chordConnectors.map((item) => item.time), [10, 14]);
  assert.deepEqual(preview.beats, [10, 11, 13, 14, 15, 17]);
  assert.equal(scene.rhythmNotes[0].startTime, 9, 'the source scene remains unchanged');
});

test('dense crystal attacks stay separated, full-size and on time at the receptor', () => {
  const taps = [1, 1.06, 1.14, 1.22].map((time, index) => ({
    id: String(index), laneKey: 'drums' as const, laneIndex: 3, instrument: 'drums' as const,
    color: '#ffffff', kind: 'tap' as const, drumKind: index % 2 ? 'kick' as const : 'snare' as const,
    startTime: time, endTime: time + 0.04, energy: 1,
  }));
  const notes = [
    { ...taps[0], id: 'hold', kind: 'hold' as const, laneKey: 'harmony' as const, laneIndex: 1,
      instrument: 'other' as const, startTime: 0.5, endTime: 1.02 },
    ...taps,
  ];
  for (const time of [0.8, 1, 1.03, 1.06, 1.14, 1.22]) {
    const gems = layoutRhythmGems(notes, time, 3.85, 427, 1447, 1);
    const drums = gems.filter((gem) => gem.note.laneIndex === 3);
    for (const [index, gem] of drums.entries()) {
      assert.equal(gem.radius, gem.note.drumKind === 'kick' ? 28.5 : 30.5);
      if (gem.note.startTime === time) assert.equal(gem.x, 427);
      if (index > 0) {
        const prev = drums[index - 1];
        assert.ok(gem.x - gem.halfWidth > prev.x + prev.halfWidth);
      }
    }
    if (time <= 1.02) assert.equal(gems[0].x, 427, 'a sustained guitar gem stays on its own receptor');
  }
});

function stem(relRms: number, activeShare = 0.8, brightness = 1800, subShare = 0.2) {
  return { relRms, p95: relRms * 1.5, activeShare, brightness, subShare,
    active: relRms >= 0.055 && activeShare >= 0.035 };
}

function buildWithStats(stats: StageStemStats, bpm = 82) {
  const song = makeSyntheticSong();
  song.bpm = bpm;
  const beat = 60 / bpm;
  song.beats = Array.from({ length: Math.floor(song.duration / beat) }, (_, i) => i * beat);
  song.downbeats = song.beats.filter((_, i) => i % 4 === 0);
  const hit = song.events[0];
  song.events = song.beats.flatMap((t, i) => ['kick', 'hi_hat', 'snare', 'hi_hat'].map((event_type, j) => ({
    ...hit, id: `kit_${i}_${j}`, event_type, timestamp: t + j * beat / 4,
  })));
  return buildStageScene(song, undefined, 100, 'auto', undefined, undefined, undefined, undefined, stats);
}

test('inactive sources cannot create vocal crystals, words, drum hits or phantom lanes', () => {
  const song = makeSyntheticSong();
  song.bpm = 83;
  const stats = { vocals: stem(0.001), drums: stem(0.023), bass: stem(0.164, 0.17), other: stem(0.971, 0.99, 1020) };
  const contour = { instrument: 'vocals' as const, role: 'lead' as const,
    midi: new Array(3200).fill(60), energy: new Array(3200).fill(1) };
  const scene = buildStageScene(song, undefined, 100, 'auto', [contour], [
    { instrument: 'other', midi: 64, startTime: 1, endTime: 1.18, energy: 0.76 },
  ], [{ text: 'phantom', startTime: 1, endTime: 2 }], undefined, stats);
  assert.deepEqual(scene.activeLanes, ['harmony', 'bass']);
  assert.equal(scene.detectedStyleId, 'golden');
  assert.equal(scene.harmonyLabel, 'Piano');
  assert.deepEqual(scene.lyricWords, []);
  assert.deepEqual(scene.drumHits, []);
  assert.ok(!scene.melodyPhrases.some(p => p.role === 'lead'));
  assert.deepEqual(scene.rhythmNotes.map(note => [note.laneIndex, note.kind]), [[1, 'tap']]);
  assert.deepEqual(getDeconstructionStages(scene), [
    { activeLanes: ['bass'], deconstructBanner: '1/2 · Bass' },
    { activeLanes: ['bass', 'harmony'], deconstructBanner: '2/2 · Full Mix' },
  ]);
});

test('dynamic harmony naming uses relative stereo energy and spectral balance across genres', () => {
  const cases = [
    [80, 0.49, 0.60, 0.32, 0.50, 1960, 0.60, 'golden', 'Keys'],
    [82, 0.48, 0.32, 0.23, 0.66, 1771, 0.88, 'anthem', 'Guitar'],
    [136, 0.72, 0.40, 0.21, 0.42, 2140, 0.71, 'aurora', 'Harmony'],
    [144, 0.46, 0.42, 0.41, 0.52, 2180, 0.88, 'anthem', 'Guitar'],
    [120, 0.67, 0.29, 0.25, 0.54, 2700, 0.81, 'anthem', 'Guitar'],
    [128, 0.12, 0.52, 0.66, 0.25, 2500, 0.85, 'cyber', 'Synth'],
  ] as const;
  for (const [bpm, v, d, b, h, hz, coverage, style, label] of cases) {
    const scene = buildWithStats({
      vocals: stem(v), drums: stem(d, coverage), bass: stem(b, 0.8, 300, b > 0.55 ? 0.7 : 0.15), other: stem(h, 0.9, hz),
    }, bpm);
    assert.equal(scene.detectedStyleId, style, `style for ${bpm} BPM`);
    assert.equal(scene.harmonyLabel, label);
    assert.equal(getDeconstructionStages(scene)[2].deconstructBanner, `3/4 · + ${label}`);
  }
});

test('one to four sources adapt the score and keyboard legend without drawing inactive instruments', () => {
  const combinations = [
    ['other'], ['other', 'bass'], ['vocals', 'other', 'bass'], ['vocals', 'other', 'bass', 'drums'],
  ];
  for (const keys of combinations) {
    const stats = Object.fromEntries(keys.map(k => [k, stem(0.34, 0.82, 1100)]));
    const scene = buildWithStats(stats);
    const rows: number[] = [];
    const labels = new Set<string>();
    const gradient = { addColorStop() {} };
    const ctx = new Proxy({
      globalAlpha: 1,
      createLinearGradient: () => gradient, createRadialGradient: () => gradient,
      measureText: (s: string) => ({ width: s.length * 20 }),
      fillText: (s: string, x: number, y: number) => {
        labels.add(s);
        // Only the left staff names and right keyboard legend identify lanes.
        if ((x < 286 || x > 1500) && ['Vocals', 'Bass', 'Drums', scene.harmonyLabel].includes(s)) rows.push(y);
      },
    }, { get: (target, prop) => Reflect.get(target, prop) ?? (() => undefined) }) as unknown as CanvasRenderingContext2D;
    renderStageCanvasFrame(ctx, scene, 17, 1920, 1080);
    assert.equal(rows.length, keys.length);
    if (keys.length <= 2) {
      assert.ok(rows.every(y => y < 100), 'the expanded waterfall keeps the legend in the header');
      assert.ok(!labels.has('Vocals') && !labels.has('Drums'));
    } else {
      assert.ok(rows[0] > 130 && rows.at(-1)! < 768);
      assert.ok(rows.every((y, i) => i === 0 || y > rows[i - 1]));
    }
    labels.clear();
    renderStageCanvasFrame(ctx, scene, 17, 1920, 1080, { mode: 'pianoroll' });
    assert.ok(labels.has(scene.harmonyLabel));
    assert.equal(labels.has('Vocals'), keys.includes('vocals'));
    assert.equal(labels.has('Bass'), keys.includes('bass'));
    assert.equal(labels.has('Drums'), keys.includes('drums'));
    assert.equal(labels.has('DRUMS'), keys.includes('drums'));
    const alternate = applyStageStyle(scene, 'cyber');
    assert.equal(alternate.harmonyLabel, 'Synth');
    assert.equal(alternate.tracks.find(track => track.instrument === 'other')?.label, 'Synth');
    const stages = getDeconstructionStages(scene);
    assert.equal(stages.length, keys.length === 1 ? 0 : keys.length);
    if (keys.length === 3) {
      assert.deepEqual(stages.map(s => s.activeLanes), [['bass'], ['bass', 'harmony'], ['bass', 'harmony', 'vocals']]);
      assert.equal(stages.at(-1)?.deconstructBanner, '3/3 · Full Mix');
    }
  }
});

test('legacy source lists still map to at most four visible instrument tracks', () => {
  const song = makeSyntheticSong();
  song.tracks.push({ ...song.tracks[3], instrument: 'guitar' }, { ...song.tracks[3], instrument: 'piano' });
  const scene = buildStageScene(song);
  assert.deepEqual(scene.activeLanes, ['vocals', 'harmony', 'bass', 'drums']);
  assert.equal(scene.tracks.length, 4);
});

test('automatic loop length changes at 105 BPM and respects extra half-bar markers', () => {
  const scene = buildStageScene(makeSyntheticSong());
  scene.downbeats = scene.beats.filter((_, i) => i % 2 === 0);
  for (const [bpm, bars] of [[80, 2], [104.99, 2], [105, 4], [144, 4]]) {
    const modified = { ...scene, bpm };
    const loop = findBestChorusLoop(modified);
    assert.equal(loop.end - loop.start, bars * 2, 'each fixture bar is exactly two seconds');
    assert.deepEqual(loop, findBestChorusLoop(modified, 0));
    const forced = findBestChorusLoop(modified, 3);
    assert.equal(forced.end - forced.start, 6);
  }
});

test('a quiet intro cannot turn a compressed verse into an all-song chorus', () => {
  const song = makeSyntheticSong();
  song.duration = 120;
  song.beats = Array.from({ length: 240 }, (_, i) => i / 2);
  song.downbeats = song.beats.filter((_, i) => i % 4 === 0);
  song.events = [];
  song.waveform = Array.from({ length: 1200 }, (_, i) => {
    const t = i / 10;
    if (t < 12) return 0.03;
    if (t >= 58 && t < 64) return 0.37;
    if (t >= 64 && t < 100) return 0.91 + 0.025 * Math.sin(t * 0.67);
    return 0.72 + 0.03 * Math.sin(t * 0.97);
  });
  for (const track of song.tracks) track.peaks = song.waveform.map(x => x);
  const scene = buildStageScene(song);
  const share = scene.bars.filter(bar => bar.section === 'chorus').length / scene.bars.length;
  assert.ok(share >= 0.25 && share <= 0.40, `unexpected chorus share ${share}`);
  const best = findBestHighlightWindow(scene);
  assert.ok(best.dropTime >= 62 && best.dropTime <= 68);
  assert.ok(evaluateStageFrame(scene, best.dropTime + 0.2).pixelsPerSecondFactor >= 2.29);
});

test('a clipped plateau cannot flood the chorus cutoff and small sustained lifts still count', () => {
  const song = makeSyntheticSong();
  song.duration = 120;
  song.beats = Array.from({ length: 240 }, (_, i) => i / 2);
  song.downbeats = song.beats.filter((_, i) => i % 4 === 0);
  song.events = [];
  for (const withLift of [false, true]) {
    song.waveform = Array.from({ length: 1200 }, (_, i) => {
      if (i < 180) return 0.02;
      return withLift && ((i >= 415 && i < 615) || (i >= 880 && i < 1080)) ? 0.92 : 0.87;
    });
    for (const track of song.tracks) track.peaks = [...song.waveform];
    const scene = buildStageScene(song);
    const share = scene.bars.filter(b => b.section === 'chorus').length / scene.bars.length;
    assert.ok(share >= 0.25 && share <= 0.40);
    if (withLift) assert.ok([42, 88].includes(findBestHighlightWindow(scene).dropTime));
  }
});

test('the hook omits a globally active stem that is silent inside the selected loop', () => {
  const scene = buildStageScene(makeSyntheticSong());
  const drums = scene.tracks.find(t => t.instrument === 'drums')!;
  drums.envelope.fill(0);
  drums.envelope.fill(1, 0, 100);
  const plan = planDeconstruction(scene);
  assert.ok(plan.selection && plan.selection.start >= 1);
  assert.deepEqual(plan.stages.map(s => s.activeLanes), [
    ['bass'], ['bass', 'harmony'], ['bass', 'harmony', 'vocals'],
  ]);
  assert.equal(plan.stages.at(-1)?.deconstructBanner, '3/3 · Full Mix');
  assert.ok(scene.activeLanes.includes('drums'), 'the full-song lane set stays intact for Act 2');
  for (const track of scene.tracks) {
    if (track.instrument !== 'other') track.envelope.fill(0);
  }
  assert.deepEqual(planDeconstruction(scene), { selection: null, stages: [] });
});

test('a later sustained drop wins over an even larger intro-to-verse jump', () => {
  const scene = buildStageScene(makeSyntheticSong());
  const seed = scene.bars[0];
  scene.duration = 120;
  scene.tracks = [];
  scene.dropTimes = [12, 72];
  scene.bars = Array.from({ length: 60 }, (_, i) => {
    const time = i * 2;
    const chorus = (time >= 12 && time < 26) || (time >= 72 && time < 88);
    return { ...seed, startTime: time, endTime: time + 2, energy: chorus ? 1 : time < 12 ? 0 : 0.48,
      section: chorus ? 'chorus' : 'groove', isDropBar: scene.dropTimes.includes(time) };
  });
  assert.equal(findBestHighlightWindow(scene).dropTime, 72);
});

test('vocal melody crystals remain available when no trusted words survive', () => {
  const scene = buildWithStats({ vocals: stem(0.62), bass: stem(0.33), other: stem(0.6), drums: stem(0.4) }, 118);
  assert.equal(scene.lyricWords.length, 0);
  assert.ok(scene.rhythmNotes.some(note => note.laneKey === 'vocals'));
});

// The optional Python integration suite uses the caller's explicit MusicScope
// environment. The frontend remains runnable on hosts without the audio stack.
const stagePython = process.env.MUSICSCOPE_PYTHON;
if (stagePython) {
  function checkExporter(source: string) {
    execFileSync(stagePython!, ['-B', '-X', 'utf8', '-c', [
      'import json, tempfile',
      'from pathlib import Path',
      'from unittest.mock import patch',
      'import numpy as np, soundfile as sf',
      'from scripts import render_stage_video as video, stage_harmony as harmony',
      source,
    ].join('\n')], { cwd: fileURLToPath(new URL('../../', import.meta.url)), stdio: 'pipe' });
  }

  test('the background CLI forwards custom paths, vinyl overrides, and zero-prompt defaults', () => {
    checkExporter(`
import contextlib, io
for mode in (None, 'on', 'off', 'auto'):
    argv = ['render_stage_video.py', '--job-dir', 'job', '--output', 'out.mp4']
    if mode:
        argv.extend(['--bg-image', 'custom art.jpg', '--bg-vinyl', mode])
    with patch('sys.argv', argv), patch.object(video, 'render_stage_video', return_value={}) as run:
        with contextlib.redirect_stdout(io.StringIO()):
            video.main()
        cfg = run.call_args.kwargs
        assert cfg['bg_image'] == (Path('custom art.jpg') if mode else None)
        assert cfg['bg_vinyl'] == (mode or 'auto')
`);
  });

  test('embedded art is cached, custom art wins, and audio without a cover falls back', () => {
    checkExporter(String.raw`
import subprocess
ffmpeg = video.imageio_ffmpeg.get_ffmpeg_exe()
with tempfile.TemporaryDirectory() as folder:
    job = Path(folder)
    track = job / 'input'
    sf.write(track, np.zeros(12000), 12000, format='WAV')
    assert video.load_stage_artwork(job, None, ffmpeg) == (None, 'none')
    art = job / 'landscape.ppm'
    art.write_bytes(b'P6\n64 32\n255\n' + bytes((170, 110, 100)) * 64 * 32)
    custom, kind = video.load_stage_artwork(job, art, ffmpeg)
    assert kind == 'custom' and custom.startswith(b'\xff\xd8') and not (job / 'cover.jpg').exists()
    attached = job / 'art.mp3'
    subprocess.run([ffmpeg, '-loglevel', 'error', '-threads', '2', '-i', str(track),
                    '-threads', '2', '-i', str(art), '-map', '0:a', '-map', '1:v', '-threads', '2',
                    '-c:a', 'libmp3lame', '-c:v', 'mjpeg', '-disposition:v', 'attached_pic',
                    '-id3v2_version', '3', str(attached)], check=True)
    attached.replace(track)
    data, kind = video.load_stage_artwork(job, None, ffmpeg)
    assert kind == 'embedded' and (job / 'cover.jpg').read_bytes() == data
    with patch.object(video.subprocess, 'run', side_effect=AssertionError('unexpected extraction')):
        assert video.load_stage_artwork(job, None, ffmpeg) == (data, 'embedded')
    assert video.load_stage_artwork(job, art, ffmpeg)[1] == 'custom'
    assert (job / 'cover.jpg').read_bytes() == data
`);
  });

  test('the exporter gates leaked stereo signals before pitch analysis or recognition', () => {
    checkExporter(`
with tempfile.TemporaryDirectory() as folder:
    job = Path(folder)
    x = 0.16 * np.sin(2 * np.pi * 220 * np.arange(24000) / 12000)
    for name, gain in [('original', 1), ('vocals', .001), ('drums', .023), ('bass', .164), ('other', .971)]:
        sf.write(job / (name + '.wav'), np.column_stack((x, -x)) * gain, 12000, subtype='FLOAT')
    env, master, stats = video.analyze_stems(job)
    assert np.isclose(stats['bass']['relRms'], .164, atol=1e-4)
    assert [k for k in video.LANE_STEMS.values() if stats[k]['active']] == ['bass', 'other']
    assert stats['vocals']['activeShare'] == 0 and stats['original']['p95'] > 0
    (job / 'lyrics_words.json').write_text('[{"text":"phantom"}]')
    (job / 'original.lrc').write_text('[00:00.00]unwanted')
    with patch.object(video, '_whisper_models', side_effect=AssertionError('ASR must not start')):
        lyrics = video.compute_lyric_words(job, env['vocals'], stem_stats=stats)
    assert lyrics['source'] == 'none' and not lyrics['words']
    assert json.loads((job / 'lyrics_words.json').read_text())['version'] == video.LYRICS_VERSION
    silent = {k: {**s, 'active': False} for k,s in stats.items()}
    with patch.object(video.librosa, 'yin', side_effect=AssertionError('YIN must not start')):
        assert video.compute_melody_contours(job, stem_stats=silent) == ([], [])
`);
  });

  test('sidecar auto-discovery and explicit overrides preserve timed lines and word tags', () => {
    checkExporter(String.raw`
with tempfile.TemporaryDirectory() as folder:
    job = Path(folder)
    (job / 'vocals.wav').touch()
    (job / 'result.json').write_text('{"filename":"Ballad.mp3"}')
    (job / 'Ballad.lrc').write_text('[offset:+100]\n[00:01.50][00:04.50]day light\n[00:06.00]')
    alt = job / 'manual.lrc'
    alt.write_text('[00:01.00]<00:01.20>gold<00:02.25>sun<00:02.75>', encoding='utf-16')
    args = dict(vocal_envelope=[.5]*800, stem_stats={'vocals': {'active':True, 'relRms':.4}})
    with patch.object(video, '_whisper_models', side_effect=AssertionError('sidecars bypass ASR')):
        auto = video.compute_lyric_words(job, **args)
        manual = video.compute_lyric_words(job, lyrics_path=alt, **args)
    assert auto['source'] == 'lrc' and auto['reliability'] == 1 and not auto['fallbackToCrystals']
    assert [w['startTime'] for w in auto['words'] if w['text']=='day'] == [1.6,4.6]
    assert [(w['text'],w['startTime'],w['endTime']) for w in manual['words']] == [('gold',1.2,2.25),('sun',2.25,2.75)]
    imported = job / 'imports' / 'new-job'
    imported.mkdir(parents=True)
    (imported / 'Song.mp3').touch()
    (imported / 'Song.lrc').write_text('[00:01.00]opening')
    converted = job / 'processed'
    converted.mkdir()
    (converted / 'vocals.wav').touch()
    with patch.object(video, '_whisper_models', side_effect=AssertionError('imported sidecar bypasses ASR')):
        match = video.compute_lyric_words(converted, filename='Song.mp3', **args)
    assert match['source'] == 'lrc' and match['words'][0]['text'] == 'opening'
`);
  });

  test('stacked tokens, repeated phantom loops, silence and weak probabilities trigger the crystal fallback', () => {
    checkExporter(`
def word(text, t, p=.9):
    return dict(text=text, startTime=t, endTime=t+.3, confidence=p)
env = [.3]*500 + [0]*300
raw = [word('stack'+str(i),1) for i in range(5)] + [word('weak',2,.34),word('noise',6)]
raw += [word('echo', 2.5+i*.31) for i in range(6)]
words, score, metrics = video.filter_lyric_words(raw,env)
assert [w['text'] for w in words] == ['echo']
assert metrics['stackedWords']==5 and metrics['repeatedWords']>=4 and score<video.LYRIC_MIN_RELIABILITY
with tempfile.TemporaryDirectory() as folder:
    job = Path(folder)
    (job/'vocals.wav').touch()
    (job/'lyrics_words.json').write_text('[{"text":"stale"}]')
    args = dict(vocal_envelope=env,stem_stats={'vocals':{'active':True,'relRms':.4}})
    with patch.object(video,'_whisper_models',return_value=[('small','local')]), patch.object(
        video,'_recognize_vocals',return_value=(raw,'small','cpu','en',.8)) as recognize:
        lyrics = video.compute_lyric_words(job,**args)
        assert lyrics['fallbackToCrystals'] and not lyrics['words']
        assert video.compute_lyric_words(job,**args) == lyrics
        assert recognize.call_count == 1
`);
  });

  test('relative key changes need repeated tonic arrivals and respect harmonic minor', () => {
    checkExporter(`
def sequence(names):
    return [dict(startTime=2*i,endTime=2*i+2,symbol=s,quality='minor' if s.endswith('m') else 'major')
            for i,s in enumerate(names)]
initial = harmony._parse_key('Bb Maj')
relative = harmony._parse_key('G minor')
assert harmony._calibrate_relative_key(initial, sequence(['D','Gm','F','Gm']*4), 32) == relative
assert harmony._calibrate_relative_key(relative, sequence(['F','Bb','Eb','Bb']*4), 32) == initial
assert harmony._calibrate_relative_key(initial, sequence(['Gm','Eb','Bb','F']*4), 32) == initial
assert harmony._describe_chord(2,'major',*relative) == ('D','V',False)
assert harmony._describe_chord(6,'diminished',*relative) == ('F#dim','vii' + chr(176),False)
assert harmony._describe_chord(9,'major',*relative) == ('A','II',True)
assert harmony._CACHE_VERSION == 5
`);
  });

  test('two and three layer WAVs and the combined master land on exact samples with monotone energy', () => {
    checkExporter(`
with tempfile.TemporaryDirectory() as folder:
    job=Path(folder)
    rate=16000
    t=np.arange(6*rate)/rate
    wave={s: .15*np.sin(2*np.pi*f*t) for s,f in [('bass',117),('other',225),('vocals',337)]}
    wave['original']=sum(wave.values())
    for name,signal in wave.items():
        sf.write(job/(name+'.wav'),signal,rate,subtype='FLOAT')
    for layers in [['harmony','bass'],['vocals','bass','harmony']]:
        file=job/'combined.wav'
        meta=video.build_deconstruction_audio(job,.1234,1.3579,file,active_lanes=layers,highlight=(2.0,5.0))
        y,sr=sf.read(file,always_2d=True)
        n=round(1.3579*rate)-round(.1234*rate)
        assert len(y)==len(layers)*n+3*rate and meta['hookSamples']==len(layers)*n
        assert meta['layers'][0]=='bass' and meta['crossfadeSamples']==480 and meta['handoffSamples']==4480
        assert all(np.diff(meta['stageRms'])>0) and abs(np.max(np.abs(y))-.88)<1e-6
        assert abs(y[0,0])<1e-6 and abs(y[-1,0])<1e-6
        master=y[len(layers)*n+rate:len(layers)*n+2*rate,0]
        assert np.corrcoef(master,wave['original'][3*rate:4*rate])[0,1]>.99999
    assert video.build_deconstruction_audio(job,0,2,job/'unused.wav',active_lanes=['harmony'])['stageCount']==0
    assert not (job/'unused.wav').exists()
`);
  });
}


function makeGrooveScene(
  beats: number[],
  downbeats: number[],
  meter: number,
  duration: number,
  hits: Array<{ id: string; time: number; lane: 'kick' | 'snare' | 'hi_hat'; confidence?: number }>,
) {
  const scene = buildStageScene(makeSyntheticSong());
  scene.duration = duration;
  scene.meter = meter;
  scene.beats = beats;
  scene.downbeats = downbeats;
  scene.activeLanes = ['drums'];
  scene.drumHits = hits.map((hit) => ({ ...hit, confidence: hit.confidence ?? 0.95 }));
  scene.arrangementCues = [];
  const seedBar = scene.bars[0]!;
  scene.bars = downbeats.map((startTime, index) => ({
    ...seedBar,
    barNumber: index + 1,
    startTime,
    endTime: downbeats[index + 1] ?? duration,
  }));
  return scene;
}

test('groove bars follow nonuniform beat anchors and mark only real hits in repeated patterns', () => {
  const scene = makeGrooveScene(
    [0, 0.4, 0.95, 1.45, 2, 2.55, 3.05, 3.52, 4, 4.45, 5, 5.47, 6],
    [0, 2, 4],
    4,
    6,
    [
      { id: 'kick_1', time: 0, lane: 'kick' },
      { id: 'snare_1a', time: 0.4, lane: 'snare' },
      { id: 'offbeat_1', time: 0.675, lane: 'kick' },
      { id: 'snare_1b', time: 1.45, lane: 'snare' },
      { id: 'kick_2', time: 2, lane: 'kick' },
      { id: 'snare_2a', time: 2.55, lane: 'snare' },
      { id: 'offbeat_2', time: 2.8, lane: 'kick' },
      { id: 'snare_2b', time: 3.52, lane: 'snare' },
      { id: 'kick_3', time: 4, lane: 'kick' },
      { id: 'fill_hit', time: 5.85, lane: 'hi_hat' },
    ],
  );
  scene.arrangementCues = [{ time: 5.3, label: 'Drum Fill' }];

  const bars = buildGrooveBars(scene);
  assert.equal(bars.length, 3);
  assert.equal(bars.reduce((count, bar) => count + bar.hits.length, 0), 10, 'the matrix adds no synthetic hits');
  const first = bars[0]!;
  assert.equal(first.start, 0);
  assert.equal(first.end, 2);
  assert.equal(first.edges.length, 9);
  for (const [index, anchor] of [0, 0.4, 0.95, 1.45, 2].entries()) {
    assert.ok(Math.abs(first.edges[index * 2]! - anchor) < 1e-9, `beat anchor ${index} stays exact`);
  }
  assert.equal(first.slots.length, 8);
  assert.equal(first.slots[0]!.kick, true);
  assert.equal(first.slots[1]!.kick, false, 'empty slots stay empty');
  assert.equal(first.slots[3]!.kick, true);
  assert.ok(first.slots[0]!.accent);
  assert.ok(first.slots[2]!.accent);
  assert.ok(first.slots[3]!.accent);
  assert.ok(first.slots[6]!.accent);

  const firstHits = first.hits;
  assert.equal(firstHits.find((hit) => hit.time === 0)?.accent, 'downbeat');
  assert.equal(firstHits.find((hit) => hit.time === 0.4)?.accent, 'backbeat');
  assert.equal(firstHits.find((hit) => hit.time === 0.675)?.accent, 'syncopation');
  assert.equal(firstHits.some((hit) => hit.time === 5.85), false, 'a later bar hit cannot leak into this bar');
  const finalBar = bars[2]!;
  assert.equal(finalBar.hits.find((hit) => hit.time === 5.85)?.accent, 'fill');
  assert.equal(finalBar.slots[7]!.hiHat, true);

  const current = grooveAt(bars, 0.41);
  assert.equal(current?.bar, first);
  assert.equal(current?.slot, 2);
  assert.equal(grooveAt(bars, -0.01), null);
  assert.equal(grooveAt([], 1), null);
});

test('early downbeats keep their real attack when a loop ends before their grid slot', () => {
  const scene = makeGrooveScene([0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4], [0, 2], 4, 4, [
    { id: 'kick_0', time: 0.01, lane: 'kick' },
    { id: 'snare_0', time: 0.49, lane: 'snare' },
    { id: 'kick_1', time: 1.979, lane: 'kick' },
    { id: 'hat_1', time: 1.979, lane: 'hi_hat' },
    { id: 'snare_1', time: 2.5, lane: 'snare' },
  ]);
  scene.grooves = buildGrooveBars(scene);
  assert.equal(scene.grooves[1].hits[0].accent, 'downbeat');
  assert.equal(scene.grooves[0].hits[1].accent, 'backbeat');
  const result = buildLoopPreview(scene, 0, 2, 1).grooves;
  assert.deepEqual(result.flatMap(bar => bar.hits.map(hit => Math.round(hit.time * 1000))),
    [10, 490, 1979, 1979, 2010, 2490, 3979, 3979]);
  assert.equal(grooveAt(result, 2)?.slot, 0);
});

test('groove matrix adapts to three-beat meter and disappears without active drum hits', () => {
  const scene = makeGrooveScene(
    [0, 0.5, 1, 1.5, 2, 2.5, 3],
    [0, 1.5],
    3,
    3,
    [
      { id: 'three_kick_1', time: 0, lane: 'kick' },
      { id: 'three_snare_1', time: 0.5, lane: 'snare' },
      { id: 'three_kick_2', time: 1.5, lane: 'kick' },
    ],
  );
  const bars = buildGrooveBars(scene);
  assert.equal(bars.length, 2);
  assert.deepEqual(bars.map((bar) => [bar.start, bar.end, bar.slots.length, bar.edges.length]), [
    [0, 1.5, 6, 7],
    [1.5, 3, 6, 7],
  ]);

  scene.activeLanes = ['bass'];
  assert.deepEqual(buildGrooveBars(scene), []);
  scene.activeLanes = ['drums'];
  scene.drumHits = [];
  assert.deepEqual(buildGrooveBars(scene), []);
});
