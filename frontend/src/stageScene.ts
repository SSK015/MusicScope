import { classifyDrumEvent, medianBeatInterval } from './timelineHelpers.ts';
import type { DrumLane } from './timelineHelpers.ts';
import type { AnalysisResult, Instrument } from './types.ts';

export type StageSectionKind = 'calm' | 'groove' | 'buildup' | 'chorus';
export type StageVisualMode = 'pianoroll' | 'rhythmgame' | 'melody' | 'core' | 'ribbons' | 'horizon';
export type StageStyleId = 'auto' | 'anthem' | 'cyber' | 'golden' | 'aurora';
export type ResolvedStageStyleId = Exclude<StageStyleId, 'auto'>;
export type StageParticleKind = 'sparks' | 'shards' | 'fireflies' | 'droplets';
export type StageMelodyRole = 'lead' | 'bass' | 'harmony';
export type StageRhythmLaneKey = 'vocals' | 'harmony' | 'bass' | 'drums';
export type StageInstrumentTag =
  | 'vocals'
  | 'piano'
  | 'keys'
  | 'guitar'
  | 'violin'
  | 'cello'
  | 'strings'
  | 'synth'
  | 'brass'
  | 'winds'
  | 'bass'
  | 'harmony';
export type StageHarmonyLabel =
  | 'Piano'
  | 'Guitar'
  | 'Keys'
  | 'Synth'
  | 'Strings'
  | 'Violin'
  | 'Cello'
  | 'Brass'
  | 'Winds'
  | 'Harmony';

export interface StageDetectedInstrument {
  id: StageInstrumentTag;
  label: string;
  audioStem: string;
  relRms: number;
  noteCount: number;
}

export type StageStemStats = Partial<Record<Instrument | 'original', {
  relRms: number;
  p95: number;
  activeShare: number;
  active: boolean;
  brightness?: number;
  flatness?: number;
  subShare?: number;
}>>;

export interface StageKeySignature {
  tonic: string;
  mode: 'major' | 'minor';
  label: string;
}

export interface StageChordSegment {
  startTime: number;
  endTime: number;
  symbol: string;
  roman: string;
  quality: string;
  isBorrowed: boolean;
  isPivot?: boolean;
  confidence: number;
}

export interface StageChordAnalysis {
  key: StageKeySignature | null;
  chords: readonly StageChordSegment[];
}

export interface StageArrangementCue {
  time: number;
  label: 'Bass Out' | 'Bass In' | 'Drum Fill' | 'Chorus Drop' | 'Borrowed Chord';
}

export interface StageQuantizedBrick {
  id: string;
  instrument: Instrument;
  instrumentTag?: StageInstrumentTag;
  audioStem?: string;
  role: StageMelodyRole;
  color: string;
  midi: number;
  startTime: number;
  endTime: number;
  energy: number;
}

export interface StageRhythmNote {
  id: string;
  laneKey: StageRhythmLaneKey;
  laneIndex: number;
  instrument: Instrument;
  color: string;
  kind: 'tap' | 'hold';
  drumKind?: 'kick' | 'snare' | 'hi_hat';
  startTime: number;
  endTime: number;
  energy: number;
}

export interface StageChordConnector {
  time: number;
  minLaneIndex: number;
  maxLaneIndex: number;
}

export interface RawMelodyContour {
  instrument: Instrument;
  role: StageMelodyRole;
  midi: number[];
  energy: number[];
  voiced?: number[] | boolean[];
}

export interface RawHarmonyBar {
  instrument: Instrument;
  instrumentTag?: StageInstrumentTag;
  audioStem?: string;
  startTime: number;
  endTime: number;
  midi: number;
  energy: number;
}

export interface RawLyricWord {
  text: string;
  startTime: number;
  endTime: number;
  confidence?: number;
}

export interface StageLyricWord {
  id: string;
  text: string;
  startTime: number;
  endTime: number;
  energy: number;
}

export interface StageMelodyPhrase {
  id: string;
  instrument: Instrument;
  instrumentTag?: StageInstrumentTag;
  audioStem?: string;
  role: StageMelodyRole;
  color: string;
  startTime: number;
  endTime: number;
  sampleRateHz: number;
  midi: Float32Array;
  energy: Float32Array;
  meanMidi: number;
}

export interface StemEnvelopeMap {
  original?: number[];
  vocals?: number[];
  drums?: number[];
  bass?: number[];
  guitar?: number[];
  piano?: number[];
  other?: number[];
}

export interface StageStyleProfile {
  id: ResolvedStageStyleId;
  label: string;
  voidTop: string;
  voidMid: string;
  voidBottom: string;
  accentColor: string;
  chargeColor: string;
  stemColors: Record<Instrument, string>;
  drumColors: {
    kick: string;
    snare: string;
    hi_hat: string;
    other: string;
  };
  punchGain: number;
  motionSpeedScale: number;
  curveSmoothing: number;
  bloomIntensity: number;
  particleKind: StageParticleKind;
}

export interface StageAtmosphere {
  hasImage: boolean;
  base: string;
  primary: string;
  secondary: string;
  vinyl: boolean;
  aspect: number;
}

export const STAGE_STYLE_PROFILES: Record<ResolvedStageStyleId, StageStyleProfile> = {
  anthem: {
    id: 'anthem',
    label: 'Arena Anthem (Rock / Band)',
    voidTop: '#04050a',
    voidMid: '#090c16',
    voidBottom: '#030408',
    accentColor: '#ff5e7e',
    chargeColor: '#ffd166',
    stemColors: {
      vocals: '#4df3d0',
      drums: '#ff8a5b',
      bass: '#5ca8ff',
      guitar: '#ff66b5',
      piano: '#b69eff',
      other: '#ff5e7e',
    },
    drumColors: {
      kick: '#ff5e7e',
      snare: '#ffd166',
      hi_hat: '#fff0b8',
      other: '#7fe7ff',
    },
    punchGain: 1.0,
    motionSpeedScale: 1.05,
    curveSmoothing: 0.32,
    bloomIntensity: 1.0,
    particleKind: 'sparks',
  },
  cyber: {
    id: 'cyber',
    label: 'Cyber Pulse (EDM / Trap / Synth)',
    voidTop: '#020307',
    voidMid: '#070614',
    voidBottom: '#020205',
    accentColor: '#00f0ff',
    chargeColor: '#ff2ec4',
    stemColors: {
      vocals: '#00f0ff',
      drums: '#ff2ec4',
      bass: '#7b4dff',
      guitar: '#ff479c',
      piano: '#9d7bff',
      other: '#b8ff47',
    },
    drumColors: {
      kick: '#ff2ec4',
      snare: '#00f0ff',
      hi_hat: '#c8ff4d',
      other: '#9d7bff',
    },
    punchGain: 1.18,
    motionSpeedScale: 1.15,
    curveSmoothing: 0.18,
    bloomIntensity: 1.12,
    particleKind: 'shards',
  },
  golden: {
    id: 'golden',
    label: 'Golden Vinyl (Acoustic / Ballad / Piano)',
    voidTop: '#070608',
    voidMid: '#110d10',
    voidBottom: '#050406',
    accentColor: '#f5c97b',
    chargeColor: '#ffe6b3',
    stemColors: {
      vocals: '#f7d08a',
      drums: '#e59872',
      bass: '#88b3c8',
      guitar: '#eba37a',
      piano: '#fff0d4',
      other: '#d99b84',
    },
    drumColors: {
      kick: '#e59872',
      snare: '#f7d08a',
      hi_hat: '#fff3dc',
      other: '#b8d4e3',
    },
    punchGain: 0.42,
    motionSpeedScale: 0.76,
    curveSmoothing: 0.78,
    bloomIntensity: 0.85,
    particleKind: 'fireflies',
  },
  aurora: {
    id: 'aurora',
    label: 'Midnight Aurora (Pop / R&B / Indie)',
    voidTop: '#040610',
    voidMid: '#090d20',
    voidBottom: '#03040b',
    accentColor: '#64f4ac',
    chargeColor: '#ff9ce3',
    stemColors: {
      vocals: '#64f4ac',
      drums: '#ff8fb1',
      bass: '#7da6ff',
      guitar: '#ff9ce3',
      piano: '#c59bff',
      other: '#b59dff',
    },
    drumColors: {
      kick: '#ff7aa8',
      snare: '#c59bff',
      hi_hat: '#b8ffe0',
      other: '#7da6ff',
    },
    punchGain: 0.74,
    motionSpeedScale: 0.92,
    curveSmoothing: 0.56,
    bloomIntensity: 0.96,
    particleKind: 'droplets',
  },
};

export interface StageBarSegment {
  barNumber: number;
  startTime: number;
  endTime: number;
  energy: number;
  rawEnergy: number;
  drumDensity: number;
  activeStems: Instrument[];
  section: StageSectionKind;
  isDropBar: boolean;
}

export interface StageStemEntry {
  instrument: Instrument;
  label: string;
  color: string;
  time: number;
  barNumber: number;
}

export interface StageDrumHit {
  id: string;
  time: number;
  lane: DrumLane;
  confidence: number;
}

export interface StageTrackWave {
  instrument: Instrument;
  label: string;
  color: string;
  envelope: Float32Array;
  smoothEnvelope: Float32Array;
  sampleRateHz: number;
}

export type StageVoice = Exclude<StageRhythmLaneKey, 'drums'>;

export interface VoiceNote {
  lane: StageVoice;
  instrumentTag?: StageInstrumentTag;
  audioStem?: string;
  midi: number;
  startTime: number;
  endTime: number;
  energy: number;
  accent: boolean;
}

export interface VoiceScore {
  steps: VoiceNote[];
  low: number;
  high: number;
  keyboardOffset: number;
}

interface StageScore {
  voices: Record<StageVoice, VoiceScore>;
  notes: VoiceNote[];
}

/**
 * Quantize a measured monophonic contour. Require a pitch change to persist
 * before leaving a plateau, then backdate the step to the first changed frame.
 * Long unvoiced gaps remain rests even if the lyric spans the gap.
 */
export function contourNotes(contour: RawMelodyContour, duration: number): VoiceNote[] {
  const lane = contour.role === 'lead' ? 'vocals' : 'bass';
  const n = Math.min(contour.midi.length, contour.energy.length);
  if (!n || duration <= 0) return [];
  const hz = Math.max(1, Math.round(n / duration));
  const minFrames = Math.max(2, Math.round(hz * (lane === 'bass' ? 0.15 : 0.115)));
  const gap = Math.round(hz * (lane === 'bass' ? 0.08 : 0.10));
  const notes: VoiceNote[] = [];
  let onset = -1;
  let last = -1;
  let pitch = 0;
  let change = -1;
  const finish = (end: number) => {
    if (onset < 0 || end - onset < minFrames) return;
    let total = 0;
    for (let i = onset; i < end; i++) total += contour.energy[i];
    const center = Math.round(percentile(contour.midi.slice(onset, end), 0.5));
    notes.push({ lane, midi: Math.abs(center - pitch) <= 1 ? center : pitch,
      startTime: onset / hz, endTime: Math.min(duration, end / hz),
      energy: clamp(total / (end - onset), 0, 1), accent: false });
  };
  for (let i = 0; i < n; i++) {
    const m = contour.midi[i];
    if (!(m >= 20 && m <= 102 && contour.energy[i] >= 0.08) || (contour.voiced && !contour.voiced[i])) continue;
    if (onset < 0 || i - last > gap + 1) {
      finish(last + 1);
      onset = i;
      pitch = Math.round(m);
      change = -1;
    } else if (Math.abs(m - pitch) < 0.82) {
      change = -1;
    } else {
      if (change < 0) change = i;
      if (i - change + 1 >= minFrames) {
        const next = Math.round(percentile(contour.midi.slice(change, i + 1), 0.5));
        if (next !== pitch) {
          finish(change);
          onset = change;
          pitch = next;
        }
        change = -1;
      }
    }
    last = i;
  }
  finish(last + 1);
  const result: VoiceNote[] = [];
  for (const [i, note] of notes.entries()) {
    const length = note.endTime - note.startTime;
    // Drop weak breath tails and sub-16th pitch-tracker slivers that are not real played notes.
    if (length < (lane === 'bass' ? 0.15 : 0.115)) continue;
    if (length < 0.18 && note.energy < 0.36) continue;
    // Correct brief octave aliases only when both sides agree on the
    // register. Drop isolated unstable frames rather than inventing a note.
    if (length <= (lane === 'bass' ? 0.64 : 0.25)) {
      const radius = lane === 'bass' ? 0.32 : 0.42;
      if (length < 0.165) {
        const left = Math.max(0, Math.round((note.startTime - radius) * hz));
        const right = Math.round((note.endTime + radius) * hz);
        const nearby = contour.midi.slice(left, right).filter((m, j) =>
          m >= 20 && m <= 102 && (!contour.voiced || contour.voiced[j + left]));
        const median = percentile(nearby, 0.5);
        const jump = note.midi - median;
        if (Math.abs(Math.abs(jump) - 12) <= 2.1) note.midi -= Math.sign(jump) * 12;
        else if (Math.abs(jump) > 7.5) continue;
      }
      let a: VoiceNote | undefined;
      for (let j = result.length - 1; j >= 0 && result[j].endTime >= note.startTime - radius; j--) {
        if (result[j].endTime - result[j].startTime > 0.16) { a = result[j]; break; }
      }
      let b: VoiceNote | undefined;
      for (let j = i + 1; j < notes.length && notes[j].startTime <= note.endTime + radius; j++) {
        if (notes[j].endTime - notes[j].startTime > 0.16) { b = notes[j]; break; }
      }
      if (a && b && Math.abs(a.midi - b.midi) <= 4) {
        const deviation = note.midi - (a.midi + b.midi) * 0.5;
        if (Math.abs(Math.abs(deviation) - 12) <= 2.25) note.midi -= Math.sign(deviation) * 12;
        else if (length < 0.16 && Math.abs(deviation) > 5) continue;
      }
    }
    const prior = result.at(-1);
    const gapToPrior = prior ? note.startTime - prior.endTime : Infinity;
    // Absorb brief 1-2 semitone fret-buzz / kick-bleed / vocal-slide wobbles into the held note.
    if (prior && gapToPrior <= 0.045 && length < (lane === 'bass' ? 0.24 : 0.17)
        && Math.abs(note.midi - prior.midi) <= (lane === 'bass' ? 2 : 1)
        && (prior.endTime - prior.startTime >= 0.24 || note.energy < prior.energy * 0.85)) {
      prior.endTime = note.endTime;
      prior.energy = Math.max(prior.energy, note.energy);
      continue;
    }
    if (prior && prior.midi === note.midi && gapToPrior < 0.095) {
      prior.endTime = note.endTime;
      prior.energy = Math.max(prior.energy, note.energy);
    } else {
      result.push(note);
    }
  }
  return result.filter((n, idx, arr) => {
    const dur = n.endTime - n.startTime;
    const minKeep = lane === 'bass' ? 0.22 : 0.18;
    if (dur >= minKeep) return true;
    // Drop brief vocal pitch scoops / bass attack glitches (< 160 ms) while keeping brisk real syllables.
    if (dur < 0.16) return false;
    const prevGap = idx > 0 ? n.startTime - arr[idx - 1].endTime : Infinity;
    const nextGap = idx + 1 < arr.length ? arr[idx + 1].startTime - n.endTime : Infinity;
    return n.energy >= 0.56 && Math.min(prevGap, nextGap) <= 0.08;
  });
}

/** Select a single staff line from measured attacks. Repeated partials can
 * support a held chord tone, but never move or remove any keyboard note. */
export function dominantSteps(
  notes: readonly VoiceNote[], chords: readonly StageChordSegment[] = [],
): VoiceNote[] {
  const dwell = 0.22;
  // Adjacent analysis windows can describe the same held chord. Join
  // their support here without changing the chord rail or its timing.
  const changes: StageChordSegment[] = [];
  for (const chord of chords) {
    const last = changes.at(-1);
    if (last && last.symbol === chord.symbol && chord.startTime <= last.endTime + 0.05) {
      last.endTime = Math.max(last.endTime, chord.endTime);
    } else {
      changes.push({ ...chord });
    }
  }
  const boundaries = changes.map(c => c.startTime);
  const edges = [...new Set([...boundaries, ...notes.flatMap(n => [n.startTime, n.endTime])])].sort((a, b) => a - b);
  const line: VoiceNote[] = [];
  let active: VoiceNote[] = [];
  let index = 0;
  let chordIndex = -1;
  let protectedAttack = false;
  for (let i = 0; i + 1 < edges.length; i++) {
    const start = edges[i];
    const boundary = start === boundaries[chordIndex + 1];
    if (boundary) chordIndex++;
    active = active.filter(n => n.endTime > start);
    while (index < notes.length && notes[index].startTime <= start) active.push(notes[index++]);
    if (!active.length) continue;

    const previous = line.at(-1);
    const joined = previous && start - previous.endTime <= 0.065;
    const chord = changes[chordIndex];
    const sameChord = joined && !boundary && chord && start < chord.endTime && previous.endTime >= chord.startTime;
    const root = chord && start < chord.endTime ? chordRoot(chord.symbol) : -1;
    const rank = (n: VoiceNote) => {
      const leap = joined && !boundary ? Math.abs(n.midi - previous.midi) : 0;
      return n.energy + Math.min(0.72, n.endTime - start) * 0.72
        + (n.midi % 12 === root ? 0.1 : 0) - Math.min(15, leap) * 0.012;
    };
    let best = active.reduce((a, b) => rank(b) > rank(a) ? b : a);
    const solo = active.length === 1 && start === best.startTime
      && (notes[index]?.startTime ?? Infinity) >= best.endTime - 0.025;
    const incumbent = joined && !boundary ? active.find(n => n.midi === previous.midi) : undefined;
    // Test the fresh attack itself before duration weighting can drown out
    // a short, emphatic lead note under a long accompaniment.
    const currentEnergy = incumbent?.energy ?? previous?.energy ?? 0;
    const strong = active.filter(n => n.startTime === start && n.endTime - start >= 0.10 - 1e-8
      && n.energy >= currentEnergy + 0.30).sort((a, b) => b.energy - a.energy)[0];
    if (joined && !boundary) best = strong ?? incumbent ?? best;
    if (sameChord && !solo && !strong && !incumbent) {
      // Keep an established register through octave doubling or a short gap
      // between strums. Isolated attacks and actual rests remain independent.
      const octave = active.some(n => Math.abs(n.midi - previous.midi) % 12 === 0);
      let restrike = false;
      for (let j = index; j < notes.length && notes[j].startTime < Math.min(start + 0.15, chord.endTime); j++) {
        if (notes[j].midi % 12 === previous.midi % 12) { restrike = true; break; }
      }
      if (octave || restrike) {
        previous.endTime = edges[i + 1];
        continue;
      }
    }
    if (joined && previous.midi === best.midi) {
      previous.endTime = edges[i + 1];
      previous.energy = best.energy;
      continue;
    }

    // A released partial can briefly expose another chord tone. Only
    // suppress such passing slices. Do not delay the next measured attack.
    if (joined && !protectedAttack && previous.endTime - previous.startTime < dwell) {
      const earlier = line.at(-2);
      if (earlier && previous.startTime - earlier.endTime < 0.065) {
        line.pop();
        earlier.endTime = previous.endTime;
        if (earlier.midi === best.midi) {
          earlier.endTime = edges[i + 1];
          earlier.energy = best.energy;
          protectedAttack = true;
          continue;
        }
      }
    }
    protectedAttack = !!strong || solo || !joined || (boundary && best.startTime === start);
    line.push({ ...best, startTime: start, endTime: edges[i + 1] });
  }
  return line.filter(n => n.endTime - n.startTime >= 0.05 - 1e-8);
}

const PITCH_CLASS: Record<string, number> = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };

function chordRoot(symbol?: string): number {
  const root = symbol?.match(/^([A-G])([#b]?)/);
  if (!root) return -1;
  return (PITCH_CLASS[root[1]] + (root[2] === '#' ? 1 : root[2] === 'b' ? -1 : 0) + 12) % 12;
}

/** A common chord can pivot to a new key. Require two resolutions
 * of its foreign dominant before marking it, so an isolated secondary
 * dominant does not relabel a whole passage. Keep the song key intact. */
function markPivots(chords: StageChordSegment[]): void {
  for (let i = 1; i + 1 < chords.length; i++) {
    const before = chords[i - 1];
    const dominant = chords[i];
    const tonic = chords[i + 1];
    if (before.isBorrowed || before.isPivot !== undefined || !dominant.isBorrowed
        || dominant.quality !== 'major' || Math.min(before.confidence, dominant.confidence, tonic.confidence) < 0.72) continue;
    const target = chordRoot(tonic.symbol);
    if (target < 0 || chordRoot(dominant.symbol) !== (target + 7) % 12) continue;
    const interval = (chordRoot(before.symbol) - target + 12) % 12;
    const minor = tonic.quality === 'minor';
    const shared = before.quality === 'major' ? (minor ? [3, 8, 10] : [0, 5, 7])
      : before.quality === 'minor' ? (minor ? [0, 5, 7] : [2, 4, 9]) : [];
    if (!shared.includes(interval)) continue;
    const returns = chords.slice(i + 3, i + 9).some((chord, j) => {
      const resolution = chords[i + 4 + j];
      return chord.symbol === dominant.symbol && resolution?.symbol === tonic.symbol
        && Math.min(chord.confidence, resolution.confidence) >= 0.72 && resolution.endTime - tonic.startTime < 24;
    });
    if (returns) before.isPivot = true;
  }
}

function buildStageScore(
  contours: readonly RawMelodyContour[], bricks: readonly StageQuantizedBrick[], lanes: StageRhythmLaneKey[],
  measures: { start: number }[], chords: StageChordSegment[], duration: number,
  detectedInstruments?: readonly StageDetectedInstrument[],
): StageScore {
  const byLane: Record<StageVoice, VoiceNote[]> = { vocals: [], harmony: [], bass: [] };
  for (const source of contours) {
    const lane = source.role === 'lead' ? 'vocals' : source.role === 'bass' ? 'bass' : 'harmony';
    if (lane !== 'harmony' && lanes.includes(lane)) {
      byLane[lane] = contourNotes(source, duration).map((n) => ({
        ...n,
        instrumentTag: lane === 'vocals' ? 'vocals' : 'bass',
        audioStem: lane === 'vocals' ? 'vocals' : 'bass',
      }));
    }
  }
  const harmony = byLane.harmony;
  const soloInstrumental = !lanes.includes('vocals') && !lanes.includes('drums');
  const hasSeparateBassStem = Boolean(detectedInstruments?.some((d) => d.audioStem === 'bass' && d.relRms >= 0.065));
  const celloBricks = soloInstrumental ? bricks.filter((b) => b.role === 'harmony' && b.instrumentTag === 'cello') : [];
  const useCelloAsBass = soloInstrumental && celloBricks.length >= 6 && !hasSeparateBassStem;
  if (useCelloAsBass) {
    byLane.bass = [];
    for (const brick of celloBricks) {
      if (!Number.isFinite(brick.midi) || brick.endTime - brick.startTime < 0.09 || brick.startTime >= duration) continue;
      byLane.bass.push({
        lane: 'bass',
        instrumentTag: 'cello',
        audioStem: brick.audioStem ?? 'other',
        midi: brick.midi,
        startTime: brick.startTime,
        endTime: Math.min(duration, brick.endTime),
        energy: brick.energy,
        accent: false,
      });
    }
    byLane.bass.sort((a, b) => a.startTime - b.startTime);
  }
  const bassPitches = byLane.bass.map(n => n.midi);
  const bassLo = percentile(bassPitches, 0.05);
  const bassOffset = bassPitches.length && bassLo < 36 ? 12 * Math.ceil((36 - bassLo) / 12) : 0;
  const wrapKey = (midi: number) => {
    let m = midi;
    while (m < 36) m += 12;
    while (m > 96) m -= 12;
    return m;
  };
  const byPitch = new Map<string, VoiceNote>();
  for (const brick of bricks) {
    if (brick.role !== 'harmony' || !lanes.includes('harmony') || !Number.isFinite(brick.midi)
        || brick.endTime - brick.startTime < 0.09 || brick.startTime >= duration) continue;
    if (useCelloAsBass && brick.instrumentTag === 'cello') continue;
    const startTime = brick.startTime;
    const endTime = Math.min(duration, brick.endTime);
    const keyId = `${brick.instrumentTag ?? 'harmony'}:${brick.midi}`;
    const sameKey = byPitch.get(keyId);
    if (sameKey && sameKey.endTime > startTime) {
      if (startTime - sameKey.startTime < 0.11 || endTime <= sameKey.endTime) {
        sameKey.endTime = Math.max(sameKey.endTime, endTime);
        continue;
      }
      sameKey.endTime = startTime;
    }
    const note: VoiceNote = {
      lane: 'harmony',
      instrumentTag: brick.instrumentTag,
      audioStem: brick.audioStem,
      midi: brick.midi,
      startTime,
      endTime,
      energy: brick.energy,
      accent: false,
    };
    byPitch.set(keyId, note);
    harmony.push(note);
  }
  // Keep full harmony notes for the horizontal staff line, while preventing
  // skinny multi-color keyboard splits when two voices touch the exact same key.
  const staffHarmony = byLane.harmony.map((n) => ({ ...n }));
  const vocalsPitches = byLane.vocals.map(n => n.midi);
  const vocalsLo = percentile(vocalsPitches, 0.05);
  const vocalsOffset = vocalsPitches.length && vocalsLo < 36 ? 12 * Math.ceil((36 - vocalsLo) / 12) : 0;
  if (soloInstrumental) {
    const ownerPriority = (note: VoiceNote, mappedKey: number): number => {
      const tag = note.instrumentTag ?? note.lane;
      if (mappedKey < 48) {
        if (tag === 'cello' || tag === 'bass') return 4;
        if (tag === 'piano' || tag === 'keys') return 3;
        return 1;
      }
      if (mappedKey >= 72) {
        if (tag === 'violin' || tag === 'strings' || tag === 'winds' || tag === 'brass') return 4;
        if (tag === 'piano' || tag === 'keys' || tag === 'guitar') return 3;
        return 1;
      }
      if (tag === 'piano' || tag === 'keys' || tag === 'guitar') return 4;
      if (tag === 'violin' || tag === 'strings') return 3;
      if (tag === 'cello' || tag === 'bass') return 2;
      return 1;
    };
    const combined = [...byLane.bass, ...byLane.harmony].sort((a, b) => {
      const ka = wrapKey(a.midi + (a.lane === 'bass' ? bassOffset : 0));
      const kb = wrapKey(b.midi + (b.lane === 'bass' ? bassOffset : 0));
      const pa = ownerPriority(a, ka);
      const pb = ownerPriority(b, kb);
      if (pa !== pb) return pb - pa;
      return b.energy - a.energy;
    });
    const acceptedByKey = new Map<number, VoiceNote[]>();
    const keptBass: VoiceNote[] = [];
    const keptHarmony: VoiceNote[] = [];
    for (const cand of combined) {
      const mapped = wrapKey(cand.midi + (cand.lane === 'bass' ? bassOffset : 0));
      const existing = acceptedByKey.get(mapped) ?? [];
      let s = cand.startTime;
      let e = cand.endTime;
      for (const other of existing) {
        if (other.endTime <= s || other.startTime >= e) continue;
        if (s < other.startTime) {
          e = Math.min(e, other.startTime - 0.02);
        } else {
          s = Math.max(s, other.endTime + 0.02);
        }
      }
      if (e - s < 0.10) continue;
      cand.startTime = s;
      cand.endTime = e;
      existing.push(cand);
      acceptedByKey.set(mapped, existing);
      if (cand.lane === 'bass') keptBass.push(cand);
      else keptHarmony.push(cand);
    }
    byLane.bass = keptBass.sort((a, b) => a.startTime - b.startTime);
    byLane.harmony = keptHarmony.sort((a, b) => a.startTime - b.startTime);
  } else if (byLane.harmony.length > 0 && (byLane.vocals.length > 0 || byLane.bass.length > 0)) {
    const anchorsByKey = new Map<number, { startTime: number; endTime: number }[]>();
    for (const v of byLane.vocals) {
      const k = wrapKey(v.midi + vocalsOffset);
      const list = anchorsByKey.get(k) ?? [];
      list.push(v);
      anchorsByKey.set(k, list);
    }
    for (const b of byLane.bass) {
      const k = wrapKey(b.midi + bassOffset);
      const list = anchorsByKey.get(k) ?? [];
      list.push(b);
      anchorsByKey.set(k, list);
    }
    const keptHarmony: VoiceNote[] = [];
    for (const cand of byLane.harmony) {
      const mapped = wrapKey(cand.midi);
      const anchors = anchorsByKey.get(mapped);
      let s = cand.startTime;
      let e = cand.endTime;
      if (anchors) {
        for (const other of anchors) {
          if (other.endTime <= s || other.startTime >= e) continue;
          if (s < other.startTime) {
            e = Math.min(e, other.startTime - 0.02);
          } else {
            s = Math.max(s, other.endTime + 0.02);
          }
        }
      }
      if (e - s < 0.14) continue;
      cand.startTime = s;
      cand.endTime = e;
      keptHarmony.push(cand);
    }
    byLane.harmony = keptHarmony;
  }
  const notes = Object.values(byLane).flat().sort((a, b) => a.startTime - b.startTime);
  const starts = measures.map(b => b.start);
  const changes = chords.map(c => c.startTime);
  for (const n of notes) {
    const bar = measures[upperBound(starts, n.startTime + 0.085) - 1];
    const chord = chords[upperBound(changes, n.startTime + 0.085) - 1];
    const downbeat = bar && Math.abs(n.startTime - bar.start) <= 0.085;
    const root = chord && n.startTime < chord.endTime && n.midi % 12 === chordRoot(chord.symbol);
    n.accent = Boolean(downbeat || (root && (n.lane === 'bass' || Math.abs(n.startTime - chord.startTime) <= 0.10)));
  }
  const voice = (lane: StageVoice): VoiceScore => {
    const steps = lane === 'harmony' ? dominantSteps(soloInstrumental ? byLane.harmony : staffHarmony, chords) : byLane[lane];
    const pitches = steps.map(n => n.midi);
    const lo = percentile(pitches, 0.05);
    const hi = percentile(pitches, 0.95);
    const center = (lo + hi) / 2;
    const span = Math.max(5, (hi - lo) / 2 + 1);
    // Move the entire bass register together when it falls below C2. A
    // per-note wrap at B1/C2 would invert adjacent semitones on the keyboard.
    return { steps, low: center - span, high: center + span,
      keyboardOffset: pitches.length && lo < 36 ? 12 * Math.ceil((36 - lo) / 12) : 0 };
  };
  return { voices: { vocals: voice('vocals'), bass: voice('bass'), harmony: voice('harmony') }, notes };
}

export interface StageMeasure {
  start: number;
  end: number;
  even: boolean;
}

export interface StageScene {
  score: StageScore;
  barSeconds: number;
  measures: StageMeasure[];
  grooves: GrooveBar[];
  title: string;
  duration: number;
  bpm: number;
  meter: number;
  detectedStyleId: ResolvedStageStyleId;
  style: StageStyleProfile;
  atmosphere: StageAtmosphere;
  beats: number[];
  downbeats: number[];
  bars: StageBarSegment[];
  tracks: StageTrackWave[];
  masterEnvelope: Float32Array;
  smoothMasterEnvelope: Float32Array;
  envelopeHz: number;
  drumHits: StageDrumHit[];
  kickTimes: number[];
  snareTimes: number[];
  hihatTimes: number[];
  dropTimes: number[];
  stemEntries: StageStemEntry[];
  melodyPhrases: StageMelodyPhrase[];
  pitchRange: { minMidi: number; maxMidi: number };
  pianoBricks: StageQuantizedBrick[];
  keyboardRange: { minMidi: number; maxMidi: number };
  rhythmNotes: StageRhythmNote[];
  chordConnectors: StageChordConnector[];
  lyricWords: StageLyricWord[];
  key: StageKeySignature | null;
  chords: StageChordSegment[];
  arrangementCues: StageArrangementCue[];
  activeLanes: StageRhythmLaneKey[];
  harmonyLabel: StageHarmonyLabel;
  detectedInstruments: StageDetectedInstrument[];
  stemStats?: StageStemStats;
}

export interface StageFrameState {
  time: number;
  barNumber: number;
  beatInBar: number;
  beatPhase: number;
  section: StageSectionKind;
  energy: number;
  windowSeconds: number;
  pixelsPerSecondFactor: number;
  kickImpulse: number;
  snareImpulse: number;
  hihatImpulse: number;
  downbeatImpulse: number;
  dropShockwave: number;
  buildupCharge: number;
  primaryColors: [string, string];
  stemLevels: Partial<Record<Instrument, number>>;
  recentEntry: StageStemEntry | null;
}

export const STAGE_STEM_META: readonly { key: Instrument; label: string; color: string }[] = [
  { key: 'vocals', label: 'Vocals', color: '#5ce1c2' },
  { key: 'drums', label: 'Drums', color: '#ff9666' },
  { key: 'bass', label: 'Bass', color: '#6cb6ff' },
  { key: 'guitar', label: 'Guitar', color: '#f48ad4' },
  { key: 'piano', label: 'Piano', color: '#ae97ff' },
  { key: 'other', label: 'Synths / Guitar', color: '#b7db86' },
];

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  return Math.min(max, Math.max(min, value));
}

function atmosphereHslHex(hue: number, saturation: number, lightness: number): string {
  const h = ((hue % 360) + 360) % 360 / 60;
  const s = clamp(saturation, 0, 1);
  const l = clamp(lightness, 0, 1);
  const chroma = (1 - Math.abs(2 * l - 1)) * s;
  const x = chroma * (1 - Math.abs(h % 2 - 1));
  const m = l - chroma / 2;
  const channels = h < 1 ? [chroma, x, 0] : h < 2 ? [x, chroma, 0]
    : h < 3 ? [0, chroma, x] : h < 4 ? [0, x, chroma]
      : h < 5 ? [x, 0, chroma] : [chroma, 0, x];
  return `#${channels.map(channel => Math.round((channel + m) * 255).toString(16).padStart(2, '0')).join('')}`;
}

function atmosphereLuminance(hex: string): number {
  const channels = [1, 3, 5].map(offset => {
    const c = parseInt(hex.slice(offset, offset + 2), 16) / 255;
    return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2];
}

function luminousAtmosphereColor(hue: number, saturation: number, minimumLuminance: number): string {
  // Check the rounded sRGB color, since that is the color the canvas displays.
  for (let step = 0; step <= 54; step += 1) {
    const color = atmosphereHslHex(hue, saturation, 0.72 + step * 0.005);
    if (atmosphereLuminance(color) >= minimumLuminance) return color;
  }
  return '#ffffff';
}

function hueDistance(a: number, b: number): number {
  const distance = Math.abs(a - b) % 360;
  return Math.min(distance, 360 - distance);
}

/**
 * Derive a restrained, dark ambient palette from an RGBA image sample.
 * Image dimensions describe the original artwork and may differ from the
 * downsampled pixel buffer. The sample is read once when the artwork loads.
 */
export function buildStageAtmosphere(
  pixels: Uint8ClampedArray | null,
  width: number,
  height: number,
  embedded: boolean,
  vinylMode: 'auto' | 'on' | 'off',
  style: StageStyleProfile,
): StageAtmosphere {
  const hasImage = !!pixels && pixels.length >= 4 && Number.isFinite(width) && width > 0
    && Number.isFinite(height) && height > 0;
  const aspect = hasImage ? width / height : 1;
  const fallbackHues: Record<ResolvedStageStyleId, [number, number]> = {
    anthem: [350, 35], cyber: [218, 35], golden: [32, 205], aurora: [192, 32],
  };
  let [primaryHue, secondaryHue] = fallbackHues[style.id];
  let meanLight = 0.5;
  let meanChroma = 0;

  if (hasImage && pixels) {
    const count = Math.floor(pixels.length / 4);
    const samples = Math.min(count, 4096);
    const bins = new Array<number>(24).fill(0);
    let lightSum = 0;
    let chromaSum = 0;
    let weightSum = 0;
    for (let i = 0; i < samples; i += 1) {
      const offset = 4 * Math.min(count - 1, Math.floor((i + 0.5) * count / samples));
      const alpha = pixels[offset + 3] / 255;
      if (alpha <= 0.05) continue;
      const r = pixels[offset] / 255;
      const g = pixels[offset + 1] / 255;
      const b = pixels[offset + 2] / 255;
      const high = Math.max(r, g, b);
      const low = Math.min(r, g, b);
      const chroma = high - low;
      const light = (high + low) / 2;
      lightSum += light * alpha;
      chromaSum += chroma * alpha;
      weightSum += alpha;
      if (chroma < 0.035) continue;
      const sector = high === r ? (g - b) / chroma : high === g ? (b - r) / chroma + 2 : (r - g) / chroma + 4;
      const hue = ((sector * 60) % 360 + 360) % 360;
      const bin = Math.round(hue / 15) % bins.length;
      // Suppress colored noise in deep shadows and nearly white highlights.
      bins[bin] += alpha * chroma * Math.max(0.12, Math.sin(Math.PI * light));
    }
    if (weightSum > 0) {
      meanLight = lightSum / weightSum;
      meanChroma = chromaSum / weightSum;
    }
    let first = 0;
    for (let i = 1; i < bins.length; i += 1) if (bins[i] > bins[first]) first = i;
    if (bins[first] > Math.max(0.01, weightSum * 0.008)) {
      primaryHue = first * 15;
      let second = -1;
      let bestScore = 0;
      for (let i = 0; i < bins.length; i += 1) {
        const distance = hueDistance(i * 15, primaryHue);
        if (distance < 50 || bins[i] < bins[first] * 0.16) continue;
        const score = bins[i] * (0.55 + 0.45 * distance / 180);
        if (score > bestScore) {
          second = i;
          bestScore = score;
        }
      }
      const warmPrimary = hueDistance(primaryHue, 32) < 85;
      secondaryHue = second >= 0 ? second * 15 : warmPrimary ? 205 : 32;
    }
  }

  const saturation = clamp(0.18 + meanChroma * 0.18, 0.18, 0.34);
  const base = atmosphereHslHex(primaryHue, clamp(saturation * 0.72, 0.12, 0.24), 0.13 + meanLight * 0.04);
  // Both accents meet 7:1 against #383438, a conservative dark composite.
  const primary = luminousAtmosphereColor(primaryHue, saturation, 0.59);
  const secondary = luminousAtmosphereColor(secondaryHue, Math.min(0.31, saturation), 0.56);
  const vinyl = vinylMode === 'on' || (vinylMode === 'auto' && hasImage
    && (embedded || (aspect >= 0.9 && aspect <= 1.12)));
  return { hasImage, base, primary, secondary, vinyl, aspect };
}

function percentile(values: readonly number[], q: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const pos = clamp(q, 0, 1) * (sorted.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return lo === hi ? sorted[lo] : sorted[lo] * (hi - pos) + sorted[hi] * (pos - lo);
}

function resampleEnvelope(values: readonly number[], duration: number, targetHz: number): Float32Array {
  const count = Math.max(2, Math.ceil(duration * targetHz));
  const out = new Float32Array(count);
  if (!values || values.length === 0) return out;
  const maxVal = Math.max(1e-5, percentile(values, 0.992));
  for (let i = 0; i < count; i += 1) {
    const progress = i / Math.max(1, count - 1);
    const srcPos = progress * (values.length - 1);
    const lo = Math.floor(srcPos);
    const hi = Math.min(values.length - 1, lo + 1);
    const frac = srcPos - lo;
    const raw = values[lo] * (1 - frac) + values[hi] * frac;
    out[i] = clamp(Number.isFinite(raw) ? raw / maxVal : 0, 0, 1.15);
  }
  return out;
}

/**
 * Critically damped zero-phase Gaussian smoothing so visual curves glide
 * organically without frantic 100 Hz micro-jitter.
 */
export function buildSmoothedEnvelope(source: Float32Array, hz: number, smoothingFactor: number): Float32Array {
  const n = source.length;
  if (n <= 2) return new Float32Array(source);
  const radiusSec = 0.018 + clamp(smoothingFactor, 0.05, 1) * 0.068;
  const radius = Math.max(1, Math.round(radiusSec * hz));
  const sigma = Math.max(0.8, radius * 0.52);
  const weights = new Float32Array(radius * 2 + 1);
  let weightSum = 0;
  for (let k = -radius; k <= radius; k += 1) {
    const w = Math.exp(-(k * k) / (2 * sigma * sigma));
    weights[k + radius] = w;
    weightSum += w;
  }
  for (let i = 0; i < weights.length; i += 1) weights[i] /= weightSum;

  const out = new Float32Array(n);
  for (let i = 0; i < n; i += 1) {
    let acc = 0;
    for (let k = -radius; k <= radius; k += 1) {
      const idx = i + k < 0 ? 0 : i + k >= n ? n - 1 : i + k;
      acc += source[idx] * weights[k + radius];
    }
    out[i] = acc;
  }
  return out;
}

export function sampleEnvelopeAt(envelope: Float32Array, hz: number, time: number): number {
  if (envelope.length === 0 || !Number.isFinite(time) || time < 0) return 0;
  const pos = time * hz;
  const lo = Math.floor(pos);
  if (lo >= envelope.length - 1) return envelope[envelope.length - 1] ?? 0;
  if (lo < 0) return envelope[0] ?? 0;
  const frac = pos - lo;
  return envelope[lo] * (1 - frac) + envelope[lo + 1] * frac;
}

function meanAll(envelope: Float32Array): number {
  if (envelope.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < envelope.length; i += 1) sum += envelope[i];
  return sum / envelope.length;
}

function meanRange(envelope: Float32Array, hz: number, t0: number, t1: number): number {
  const i0 = clamp(Math.floor(t0 * hz), 0, Math.max(0, envelope.length - 1));
  const i1 = clamp(Math.ceil(t1 * hz), i0 + 1, envelope.length);
  if (i1 <= i0) return 0;
  let sum = 0;
  for (let i = i0; i < i1; i += 1) sum += envelope[i];
  return sum / (i1 - i0);
}

function upperBound(sorted: readonly number[], time: number): number {
  let lo = 0;
  let hi = sorted.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (sorted[mid] <= time) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function normalizeStageChords(chords: readonly StageChordSegment[], duration: number): StageChordSegment[] {
  const ordered = chords
    .filter((chord) => Number.isFinite(chord.startTime) && Number.isFinite(chord.endTime)
      && chord.endTime > 0 && chord.startTime < duration && chord.endTime > chord.startTime
      && typeof chord.symbol === 'string' && chord.symbol.length > 0
      && typeof chord.roman === 'string' && chord.roman.length > 0)
    .map((chord) => ({
      ...chord,
      startTime: clamp(chord.startTime, 0, duration),
      endTime: clamp(chord.endTime, 0, duration),
      confidence: clamp(chord.confidence, 0, 1),
    }))
    .sort((a, b) => a.startTime - b.startTime);

  // Keep the active chord unambiguous if an analysis has overlapping windows.
  return ordered.map((chord, index) => ({
    ...chord,
    endTime: Math.min(chord.endTime, ordered[index + 1]?.startTime ?? duration),
  })).filter((chord) => chord.endTime > chord.startTime);
}

function buildArrangementCues(
  bars: readonly StageBarSegment[],
  tracks: readonly StageTrackWave[],
  stemEntries: readonly StageStemEntry[],
  chords: readonly StageChordSegment[],
): StageArrangementCue[] {
  const candidates: StageArrangementCue[] = [];
  const bass = tracks.find((track) => track.instrument === 'bass');
  const bassLevels = bass
    ? bars.map((bar) => meanRange(bass.envelope, bass.sampleRateHz, bar.startTime, bar.endTime))
    : [];
  const densities = bars.map((bar) => bar.drumDensity);

  for (let i = 1; i < bars.length; i += 1) {
    const bar = bars[i];
    // Suppress isolated energy spikes. For consecutive jumps, keep the
    // strongest onset of the sustained chorus.
    const next = bars[i + 1];
    const sustainedDrop = bar.isDropBar && bar.section === 'chorus' && next?.section === 'chorus'
      && !(next.isDropBar && next.energy > bar.energy);
    if (sustainedDrop) {
      candidates.push({ time: bar.startTime, label: 'Chorus Drop' });
      // A fill must be unusually dense compared with the preceding bars.
      const fillIndex = i - 1;
      const history = densities.slice(Math.max(0, fillIndex - 4), fillIndex);
      const reference = percentile(history, 0.5);
      if (bars[fillIndex].section === 'buildup' && history.length > 0
        && densities[fillIndex] >= Math.max(2, reference * 1.18, reference + 0.7)) {
        candidates.push({ time: bars[fillIndex].startTime, label: 'Drum Fill' });
      }
    }

    if (bassLevels.length === 0) continue;
    const otherActive = bar.activeStems.some((instrument) => instrument !== 'bass');
    if (i + 1 < bars.length && bassLevels[i - 1] >= 0.16
      && bassLevels[i] < 0.08 && bassLevels[i + 1] < 0.08
      && otherActive && bars[i + 1].activeStems.some((instrument) => instrument !== 'bass')) {
      candidates.push({ time: bar.startTime, label: 'Bass Out' });
    }
    const quietBefore = i >= 2 && bassLevels[i - 1] < 0.08 && bassLevels[i - 2] < 0.09;
    const confirmedEntry = stemEntries.some((entry) => entry.instrument === 'bass'
      && Math.abs(entry.time - bar.startTime) < 0.06);
    const strongNow = bassLevels[i] >= 0.22
      && ((i + 1 < bars.length && bassLevels[i + 1] >= 0.16) || confirmedEntry);
    if (quietBefore && strongNow && bassLevels[i] - bassLevels[i - 1] >= 0.14) {
      candidates.push({ time: bar.startTime, label: 'Bass In' });
    }
  }

  for (let i = 0; i < chords.length; i += 1) {
    const chord = chords[i];
    const previous = chords[i - 1];
    const continued = previous && previous.symbol === chord.symbol
      && previous.endTime >= chord.startTime - 0.05;
    if (chord.isBorrowed && chord.confidence >= 0.8 && !continued) {
      candidates.push({ time: chord.startTime, label: 'Borrowed Chord' });
    }
  }

  // Favor a drop when several events share a downbeat. Closely spaced cues
  // can be rendered up to the next onset without overlapping their labels.
  const priority: Record<StageArrangementCue['label'], number> = {
    'Chorus Drop': 5,
    'Drum Fill': 4,
    'Bass Out': 3,
    'Bass In': 2,
    'Borrowed Chord': 1,
  };
  const selected: StageArrangementCue[] = [];
  for (const cue of candidates.sort((a, b) => priority[b.label] - priority[a.label] || a.time - b.time)) {
    if (selected.some((other) => Math.abs(other.time - cue.time) < 1.1
      || (other.label === cue.label && Math.abs(other.time - cue.time) < 5))) continue;
    selected.push(cue);
  }
  return selected.sort((a, b) => a.time - b.time);
}

/** Fast attack + exponential decay impulse from sorted event timestamps. */
export function computeImpulse(sortedTimes: readonly number[], time: number, decaySeconds: number, attackLead = 0.008): number {
  if (sortedTimes.length === 0 || !Number.isFinite(time)) return 0;
  const idx = upperBound(sortedTimes, time + attackLead) - 1;
  if (idx < 0) return 0;
  const dt = time - sortedTimes[idx];
  if (dt < -attackLead) return 0;
  if (dt < 0) return clamp((dt + attackLead) / attackLead, 0, 1);
  if (dt > decaySeconds * 4.5) return 0;
  return Math.exp(-dt / decaySeconds);
}

function buildBarBoundaries(beats: readonly number[], downbeats: readonly number[], meter: number, duration: number): { start: number; end: number }[] {
  if (beats.length >= meter * 2) {
    let anchor = 0;
    if (downbeats.length > 0) {
      let bestDist = Infinity;
      for (let i = 0; i < beats.length; i += 1) {
        const d = Math.abs(beats[i] - downbeats[0]);
        if (d < bestDist) {
          bestDist = d;
          anchor = i;
        }
      }
    }
    const bars: { start: number; end: number }[] = [];
    for (let i = anchor; i < beats.length; i += meter) {
      const start = beats[i];
      const nextIdx = i + meter;
      const end = nextIdx < beats.length
        ? beats[nextIdx]
        : Math.min(duration, start + (beats[beats.length - 1] - beats[Math.max(0, beats.length - 2)]) * meter);
      if (end - start > 0.25) bars.push({ start, end });
    }
    if (bars.length > 0) return bars;
  }
  const fallbackBarSec = 2.0;
  const count = Math.max(1, Math.ceil(duration / fallbackBarSec));
  return Array.from({ length: count }, (_, idx) => ({
    start: idx * fallbackBarSec,
    end: Math.min(duration, (idx + 1) * fallbackBarSec),
  }));
}

/**
 * Automatically infer the most fitting visual & physics style profile from the
 * separated stems, tempo, drum transient density, and dynamic range.
 */
export function detectStageStyleId(params: {
  bpm: number;
  duration: number;
  stemMeans: Partial<Record<Instrument, number>>;
  drumHitCount: number;
  kickCount: number;
  dynamicSpan: number;
  stemStats?: StageStemStats;
}): ResolvedStageStyleId {
  const safeDur = Math.max(1, params.duration);
  const drumHitsPerSec = params.drumHitCount / safeDur;
  const kickRate = params.kickCount / safeDur;

  const vocals = params.stemMeans.vocals ?? 0;
  const drums = params.stemMeans.drums ?? 0;
  const bass = params.stemMeans.bass ?? 0;
  const harmonic = (params.stemMeans.guitar ?? 0) + (params.stemMeans.piano ?? 0) + (params.stemMeans.other ?? 0);
  const total = Math.max(1e-4, vocals + drums + bass + harmonic);
  const percussiveShare = (drums + bass) / total;

  if (params.stemStats) {
    const drumShare = drums / total;
    const bassShare = bass / total;
    // Relative stem RMS keeps quiet separation leakage from dominating the style.
    if (drumHitsPerSec < 1.15 || (drumShare < 0.10 && bassShare < 0.28)
      || (params.bpm < 105 && (params.stemStats.drums?.activeShare ?? 1) < 0.72)) return 'golden';
    // Dense live drums alone do not indicate electronic dance music.
    if (kickRate >= 1.0 && percussiveShare >= 0.60 && (params.stemStats.bass?.subShare ?? 1) >= 0.35
      && bass > vocals * 1.25 && bass > harmonic * 1.15) return 'cyber';
    // A strongly vocal-led mix retains the softer pop palette even at a fast tempo.
    if (vocals > harmonic * 1.45 && vocals > bass * 2 && drums < vocals * 0.72) return 'aurora';
    const denseBand = (params.stemStats.drums?.activeShare ?? 0) >= 0.75
      && harmonic > vocals * 1.2 && (params.stemStats.other?.brightness ?? 0) > 1450;
    if ((denseBand && kickRate >= 1) || (params.bpm >= 126 && drumHitsPerSec >= 2.2)
      || (params.bpm >= 110 && kickRate >= 1.4 && drums >= total * 0.15 && harmonic >= bass * 1.5)
      || (drumHitsPerSec >= 3.2 && params.dynamicSpan >= 0.42)) return 'anthem';
    return 'aurora';
  }

  // 1. Acoustic / Ballad / Piano / Chill: sparse drums or slow melodic warmth
  if (
    drumHitsPerSec < 1.15
    || (params.bpm < 98 && drumHitsPerSec < 2.1 && percussiveShare < 0.45)
    || (percussiveShare < 0.26 && params.bpm < 118)
  ) {
    return 'golden';
  }

  // 2. EDM / Trap / Synth / Club: sub-bass + drum pulse clearly outweighs vocals & guitars
  if (
    (percussiveShare >= 0.58 && kickRate >= 1.0)
    || (bass > vocals * 1.28 && bass > harmonic * 1.25 && kickRate >= 1.15 && params.bpm >= 115)
  ) {
    return 'cyber';
  }

  // 3. Rock / Pop-Punk / J-Rock / Live Band Anthem: fast tempo, dense drum kit, wide dynamics
  if (
    (params.bpm >= 126 && drumHitsPerSec >= 2.2)
    || (drumHitsPerSec >= 3.2 && params.dynamicSpan >= 0.42)
  ) {
    return 'anthem';
  }

  // 4. Pop / R&B / Indie / City Pop: balanced vocal-led groove
  return 'aurora';
}

function resolveHarmonyLabel(
  instruments: readonly Instrument[],
  style: ResolvedStageStyleId,
  stats?: StageStemStats,
  detected?: readonly StageDetectedInstrument[],
): StageHarmonyLabel {
  if (detected && detected.length > 0) {
    const melodic = detected.filter((item) => item.id !== 'vocals' && item.id !== 'bass' && item.id !== 'cello');
    if (melodic.length > 0) {
      const ranked = [...melodic].sort((a, b) => (b.relRms * 1.4 + Math.min(1, b.noteCount / 300) * 0.4)
        - (a.relRms * 1.4 + Math.min(1, a.noteCount / 300) * 0.4));
      const top = ranked[0].id;
      const map: Partial<Record<StageInstrumentTag, StageHarmonyLabel>> = {
        piano: 'Piano',
        keys: 'Keys',
        guitar: 'Guitar',
        violin: 'Violin',
        strings: 'Strings',
        synth: 'Synth',
        brass: 'Brass',
        winds: 'Winds',
      };
      if (map[top]) return map[top]!;
    }
  }
  const guitar = instruments.includes('guitar');
  const piano = instruments.includes('piano');
  if (guitar && piano) {
    const guitarRms = stats?.guitar?.relRms ?? 0;
    const pianoRms = stats?.piano?.relRms ?? 0;
    if (guitarRms > pianoRms * 1.6) return 'Guitar';
    if (pianoRms > guitarRms * 1.6) return 'Piano';
    return 'Harmony';
  }
  if (piano) return 'Piano';
  if (guitar) return 'Guitar';
  if (!instruments.includes('other')) return 'Harmony';
  if (!stats) return 'Guitar';
  const other = stats.other;
  if (style === 'cyber' || (other?.flatness ?? 0) > 0.015) return 'Synth';
  if (style === 'golden') return other?.brightness !== undefined && other.brightness < 1500 ? 'Piano' : 'Keys';
  if (style === 'anthem') return 'Guitar';
  return 'Harmony';
}

export function resolveStageStyleProfile(styleId: StageStyleId, detectedId: ResolvedStageStyleId): StageStyleProfile {
  if (styleId === 'auto') return STAGE_STYLE_PROFILES[detectedId];
  return STAGE_STYLE_PROFILES[styleId] ?? STAGE_STYLE_PROFILES[detectedId];
}

/**
 * Re-apply a style profile onto an existing StageScene (updating stem colors
 * and curve smoothing without re-running bar segmentation).
 */
export function applyStageStyle(scene: StageScene, styleId: StageStyleId): StageScene {
  const style = resolveStageStyleProfile(styleId, scene.detectedStyleId);
  if (style.id === scene.style.id) return scene;
  const atmosphere = scene.atmosphere.hasImage ? scene.atmosphere
    : buildStageAtmosphere(null, 0, 0, false, scene.atmosphere.vinyl ? 'on' : 'off', style);
  const harmonyLabel = resolveHarmonyLabel(
    scene.tracks.map(tr => tr.instrument), style.id, scene.stemStats, scene.detectedInstruments,
  );
  const tracks = scene.tracks.map((tr) => ({
    ...tr,
    label: tr.instrument === 'other' ? harmonyLabel : tr.label,
    color: tr.instrument === 'other' && harmonyLabel === 'Piano' ? style.stemColors.piano
      : style.stemColors[tr.instrument] ?? tr.color,
    smoothEnvelope: buildSmoothedEnvelope(tr.envelope, tr.sampleRateHz, style.curveSmoothing),
  }));
  const stemEntries = scene.stemEntries.map((entry) => ({
    ...entry,
    label: entry.instrument === 'other' ? harmonyLabel : entry.label,
    color: tracks.find(tr => tr.instrument === entry.instrument)?.color ?? entry.color,
  }));
  const melodyPhrases = scene.melodyPhrases.map((phrase) => ({
    ...phrase,
    color: style.stemColors[phrase.instrument] ?? phrase.color,
  }));
  const pianoBricks = scene.pianoBricks.map((brick) => ({
    ...brick,
    color: style.stemColors[brick.instrument] ?? brick.color,
  }));
  const rhythmNotes = scene.rhythmNotes.map((note) => ({
    ...note,
    color: note.laneKey === 'drums'
      ? (note.drumKind === 'kick'
        ? style.drumColors.kick
        : note.drumKind === 'snare'
          ? style.drumColors.snare
          : style.drumColors.hi_hat)
      : (style.stemColors[note.instrument] ?? note.color),
  }));
  return {
    ...scene,
    style,
    atmosphere,
    harmonyLabel,
    tracks,
    smoothMasterEnvelope: buildSmoothedEnvelope(scene.masterEnvelope, scene.envelopeHz, style.curveSmoothing),
    stemEntries,
    melodyPhrases,
    pianoBricks,
    rhythmNotes,
  };
}

function buildMelodyPhrasesFromContours(
  contours: readonly RawMelodyContour[],
  harmonyBars: readonly RawHarmonyBar[],
  tracks: readonly StageTrackWave[],
  style: StageStyleProfile,
  duration: number,
  hz: number,
  allowFallback = true,
): { phrases: StageMelodyPhrase[]; pitchRange: { minMidi: number; maxMidi: number } } {
  const effectiveContours: RawMelodyContour[] = contours.length > 0
    ? [...contours]
    : (allowFallback ? tracks : [])
        .filter((tr) => tr.instrument !== 'drums')
        .map((tr) => {
          const role: StageMelodyRole = tr.instrument === 'vocals'
            ? 'lead'
            : tr.instrument === 'bass'
              ? 'bass'
              : 'harmony';
          const baseMidi = role === 'bass' ? 35 : role === 'lead' ? 58 : 64;
          const span = role === 'bass' ? 7 : role === 'lead' ? 11 : 9;
          const n = tr.smoothEnvelope.length;
          const midi = new Array<number>(n);
          const energy = new Array<number>(n);
          const voiced = new Array<boolean>(n);
          for (let i = 0; i < n; i += 1) {
            const t = i / hz;
            const env = tr.smoothEnvelope[i];
            energy[i] = env;
            voiced[i] = env >= (role === 'harmony' ? 0.14 : 0.08);
            midi[i] = baseMidi + span * (0.55 * (env - 0.35) + 0.45 * Math.sin(t * (role === 'bass' ? 1.1 : 1.7)));
          }
          return { instrument: tr.instrument, role, midi, energy, voiced };
        });

  const phrases: StageMelodyPhrase[] = [];
  const allMidis: number[] = [];
  let phraseCounter = 1;

  for (const contour of effectiveContours) {
    const n = Math.min(contour.midi.length, contour.energy.length);
    if (n < 4) continue;
    const srcHz = Math.max(10, Math.round(n / Math.max(0.5, duration)));
    const color = style.stemColors[contour.instrument] ?? style.accentColor;

    const minEnergy = contour.role === 'harmony' ? 0.14 : contour.role === 'bass' ? 0.085 : 0.078;
    const active = new Uint8Array(n);
    const cleanMidi = new Float32Array(n);

    for (let i = 0; i < n; i += 1) {
      const m = contour.midi[i];
      const e = contour.energy[i];
      const vFlag = contour.voiced ? Boolean(contour.voiced[i]) : true;
      if (vFlag && Number.isFinite(m) && m >= 20 && m <= 102 && Number.isFinite(e) && e >= minEnergy) {
        active[i] = 1;
        cleanMidi[i] = m;
      }
    }

    // Bridge brief unvoiced consonant gaps inside a phrase ONLY when pitch stays continuous
    const maxGapFrames = contour.role === 'lead'
      ? Math.round(0.075 * srcHz)
      : contour.role === 'harmony'
        ? Math.round(0.06 * srcHz)
        : Math.round(0.035 * srcHz);
    const maxBridgeSemitones = contour.role === 'lead' ? 3.2 : contour.role === 'harmony' ? 2.5 : 1.1;

    let idx = 0;
    while (idx < n) {
      if (active[idx] === 1) {
        idx += 1;
        continue;
      }
      const gapStart = idx;
      while (idx < n && active[idx] === 0) idx += 1;
      const gapEnd = idx;
      const gapLen = gapEnd - gapStart;
      if (gapStart > 0 && gapEnd < n && gapLen <= maxGapFrames) {
        const m0 = cleanMidi[gapStart - 1];
        const m1 = cleanMidi[gapEnd];
        if (Math.abs(m1 - m0) <= maxBridgeSemitones) {
          for (let g = gapStart; g < gapEnd; g += 1) {
            const frac = (g - gapStart + 1) / (gapLen + 1);
            cleanMidi[g] = m0 * (1 - frac) + m1 * frac;
            active[g] = 1;
          }
        }
      }
    }

    // Segment into clean phrases, splitting on impossible pitch cliffs or discrete bass steps
    const minPhraseFrames = Math.max(4, Math.round((contour.role === 'bass' ? 0.08 : 0.11) * srcHz));
    const jumpSplitThreshold = contour.role === 'bass' ? 1.35 : 1.75;

    let pStart = -1;
    const flushPhrase = (rawStart: number, rawEndExclusive: number) => {
      // Trim unstable 1-2 edge frames at breath attack/release if pitch flicks sharply
      let sIdx = rawStart;
      let eIdx = rawEndExclusive;
      while (eIdx - sIdx > minPhraseFrames && Math.abs(cleanMidi[sIdx + 1] - cleanMidi[sIdx]) > 0.75) {
        sIdx += 1;
      }
      while (eIdx - sIdx > minPhraseFrames && Math.abs(cleanMidi[eIdx - 1] - cleanMidi[eIdx - 2]) > 0.75) {
        eIdx -= 1;
      }
      const len = eIdx - sIdx;
      if (len < minPhraseFrames) return;

      const rawSlice = cleanMidi.subarray(sIdx, eIdx);
      const smoothFactor = contour.role === 'bass' ? 0.28 : 0.42;
      const smoothedMidi = buildSmoothedEnvelope(rawSlice, srcHz, smoothFactor);
      const outEnergy = new Float32Array(len);
      let midiSum = 0;
      for (let k = 0; k < len; k += 1) {
        outEnergy[k] = clamp(contour.energy[sIdx + k] ?? 0, 0.08, 1.15);
        midiSum += smoothedMidi[k];
        if (k % 3 === 0) allMidis.push(smoothedMidi[k]);
      }

      phrases.push({
        id: `mp_${phraseCounter++}`,
        instrument: contour.instrument,
        role: contour.role,
        color,
        startTime: sIdx / srcHz,
        endTime: (eIdx - 1) / srcHz,
        sampleRateHz: srcHz,
        midi: smoothedMidi,
        energy: outEnergy,
        meanMidi: midiSum / len,
      });
    };

    for (let i = 0; i < n; i += 1) {
      if (active[i] === 1) {
        if (pStart < 0) {
          pStart = i;
        } else {
          const prevM = cleanMidi[i - 1];
          const currM = cleanMidi[i];
          const stepDiff = contour.role === 'bass' && i - pStart >= 3
            ? Math.abs(currM - cleanMidi[Math.max(pStart, i - 2)])
            : Math.abs(currM - prevM);
          if (stepDiff >= jumpSplitThreshold) {
            flushPhrase(pStart, i);
            pStart = i;
          }
        }
      } else if (pStart >= 0) {
        flushPhrase(pStart, i);
        pStart = -1;
      }
    }
    if (pStart >= 0) flushPhrase(pStart, n);
  }

  // Append clean polyphonic chord-tone / neural-transcribed instrument bars
  for (const bar of harmonyBars) {
    const minSpan = bar.instrumentTag ? 0.09 : 0.14;
    if (!Number.isFinite(bar.startTime) || !Number.isFinite(bar.endTime) || bar.endTime - bar.startTime < minSpan) {
      continue;
    }
    const barHz = 25;
    const len = Math.max(4, Math.round((bar.endTime - bar.startTime) * barHz) + 1);
    const midiArr = new Float32Array(len).fill(bar.midi);
    const energyArr = new Float32Array(len).fill(clamp(bar.energy, 0.1, 1.0));
    const color = style.stemColors[bar.instrument] ?? style.accentColor;
    phrases.push({
      id: `mp_${phraseCounter++}`,
      instrument: bar.instrument,
      instrumentTag: bar.instrumentTag,
      audioStem: bar.audioStem,
      role: 'harmony',
      color,
      startTime: bar.startTime,
      endTime: bar.endTime,
      sampleRateHz: barHz,
      midi: midiArr,
      energy: energyArr,
      meanMidi: bar.midi,
    });
    allMidis.push(bar.midi);
  }

  phrases.sort((a, b) => a.startTime - b.startTime);

  let minMidi = 30;
  let maxMidi = 74;
  if (allMidis.length >= 8) {
    const lo = percentile(allMidis, 0.03) - 3.5;
    const hi = percentile(allMidis, 0.97) + 4.0;
    const center = (lo + hi) * 0.5;
    const halfSpan = Math.max(17, (hi - lo) * 0.5);
    minMidi = clamp(center - halfSpan, 18, 66);
    maxMidi = clamp(center + halfSpan, minMidi + 28, 98);
  }

  return { phrases, pitchRange: { minMidi, maxMidi } };
}

function buildQuantizedPianoAndRhythmData(
  melodyPhrases: readonly StageMelodyPhrase[],
  drumHits: readonly StageDrumHit[],
  style: StageStyleProfile,
  soloInstrumental = false,
  primaryHarmonyTag?: StageInstrumentTag,
): {
  pianoBricks: StageQuantizedBrick[];
  keyboardRange: { minMidi: number; maxMidi: number };
  rhythmNotes: StageRhythmNote[];
  chordConnectors: StageChordConnector[];
} {
  const rawBricks: StageQuantizedBrick[] = [];
  let brickId = 1;

  for (const phrase of melodyPhrases) {
    if (phrase.role === 'harmony') {
      const dur = phrase.endTime - phrase.startTime;
      let eMean = 0;
      for (let i = 0; i < phrase.energy.length; i += 1) eMean += phrase.energy[i];
      eMean /= Math.max(1, phrase.energy.length);
      const minDur = soloInstrumental
        ? (phrase.instrumentTag ? 0.09 : 0.16)
        : (phrase.instrumentTag ? 0.14 : 0.16);
      const minEnergy = phrase.instrumentTag ? 0.16 : 0.28;
      if (dur >= minDur && eMean >= minEnergy) {
        rawBricks.push({
          id: `pb_${brickId++}`,
          instrument: phrase.instrument,
          instrumentTag: phrase.instrumentTag,
          audioStem: phrase.audioStem,
          role: 'harmony',
          color: phrase.color,
          midi: Math.round(phrase.meanMidi),
          startTime: phrase.startTime,
          endTime: phrase.endTime,
          energy: clamp(eMean, 0.15, 1),
        });
      }
      continue;
    }

    // Quantize monophonic lead/bass phrases into crisp integer MIDI bricks with 0.68-semitone hysteresis
    const len = phrase.midi.length;
    if (len < 3) continue;
    const hz = phrase.sampleRateHz;
    const minFrames = Math.max(4, Math.round(0.095 * hz));

    let segStart = 0;
    let currentIntMidi = Math.round(phrase.midi[0]);
    let minEnergySinceStart = phrase.energy[0];

    const commitBrick = (sIdx: number, eIdxExclusive: number, intMidi: number, leaveGap: boolean) => {
      const span = eIdxExclusive - sIdx;
      if (span < minFrames) return;
      let eSum = 0;
      for (let k = sIdx; k < eIdxExclusive; k += 1) eSum += phrase.energy[k];
      const t0 = phrase.startTime + sIdx / hz;
      const rawT1 = phrase.startTime + (eIdxExclusive - 1) / hz;
      const t1 = leaveGap ? Math.max(t0 + 0.075, rawT1 - 0.022) : Math.max(t0 + 0.08, rawT1);
      rawBricks.push({
        id: `pb_${brickId++}`,
        instrument: phrase.instrument,
        role: phrase.role,
        color: phrase.color,
        midi: intMidi,
        startTime: t0,
        endTime: t1,
        energy: clamp(eSum / span, 0.12, 1),
      });
    };

    for (let i = 1; i < len; i += 1) {
      const m = phrase.midi[i];
      const e = phrase.energy[i];
      minEnergySinceStart = Math.min(minEnergySinceStart, e);

      const pitchChanged = Math.abs(m - currentIntMidi) >= 0.68
        && (i + 2 >= len || Math.abs(phrase.midi[i + 2] - currentIntMidi) >= 0.58);
      const syllableRearticulated = i - segStart >= Math.round(0.14 * hz)
        && e - minEnergySinceStart >= 0.14
        && minEnergySinceStart < 0.42;

      if (pitchChanged || syllableRearticulated) {
        commitBrick(segStart, i, currentIntMidi, syllableRearticulated && !pitchChanged);
        segStart = i;
        currentIntMidi = Math.round(m);
        minEnergySinceStart = e;
      }
    }
    commitBrick(segStart, len, currentIntMidi, false);
  }

  // Enforce interval-wide per-instrument and global polyphony ceilings so
  // orchestral pads or reverb layers never flood the keyboard or let adjacent semitones collide.
  const nonHarmony = rawBricks.filter((b) => b.role !== 'harmony');
  const rawHarmony = rawBricks.filter((b) => b.role === 'harmony');
  const hasMultiTags = rawHarmony.some((b) => b.instrumentTag !== undefined);
  const globalMaxPoly = hasMultiTags
    ? (soloInstrumental ? 5 : 2)
    : (nonHarmony.some((b) => b.role === 'lead') ? 2 : 3);
  const instCap = (tag?: StageInstrumentTag): number => {
    if (!tag) return globalMaxPoly;
    if (tag === 'cello' || tag === 'bass') return 1;
    if (tag === 'piano' || tag === 'keys') return soloInstrumental ? 3 : 2;
    if (tag === 'violin' || tag === 'strings') return soloInstrumental ? 2 : 1;
    return 2;
  };
  const harmonyWeight = (b: StageQuantizedBrick) => {
    const base = b.energy * (0.72 + 0.28 * Math.min(1.0, b.endTime - b.startTime));
    const primaryBoost = !soloInstrumental && primaryHarmonyTag && b.instrumentTag === primaryHarmonyTag ? 1.25 : 1.0;
    const melodyBoost = soloInstrumental && (b.instrumentTag === 'violin' || b.instrumentTag === 'winds') && b.midi >= 64
      ? 1.12 : 1.0;
    return base * primaryBoost * melodyBoost;
  };
  const harmonySorted = [...rawHarmony].sort((a, b) => harmonyWeight(b) - harmonyWeight(a));
  const keptHarmony: StageQuantizedBrick[] = [];
  for (const cand of harmonySorted) {
    const tag = cand.instrumentTag;
    const cap = instCap(tag);
    const overlapping = keptHarmony.filter((h) => h.startTime < cand.endTime && h.endTime > cand.startTime);
    const sameTagOverlap = overlapping.filter((h) => h.instrumentTag === tag);
    const tooClosePitch = sameTagOverlap.some((h) => {
      if (Math.abs(h.midi - cand.midi) > 1) return false;
      const ov = Math.min(h.endTime, cand.endTime) - Math.max(h.startTime, cand.startTime);
      return ov > 0.06;
    });
    if (tooClosePitch) continue;
    let crowded = false;
    const span = Math.max(0.02, cand.endTime - cand.startTime);
    const steps = Math.max(2, Math.ceil(span / 0.06));
    for (let s = 0; s <= steps; s += 1) {
      const t = cand.startTime + (span * (s + 0.5)) / (steps + 1);
      let totalCount = 0;
      let tagCount = 0;
      for (const h of overlapping) {
        if (h.startTime <= t && h.endTime > t) {
          totalCount += 1;
          if (h.instrumentTag === tag) tagCount += 1;
          if (totalCount >= globalMaxPoly || tagCount >= cap) { crowded = true; break; }
        }
      }
      if (crowded) break;
    }
    if (!crowded) {
      keptHarmony.push(cand);
    }
  }

  const pianoBricks = [...nonHarmony, ...keptHarmony].sort((a, b) => a.startTime - b.startTime);

  // Snap piano keyboard range to clean octave boundaries (multiples of 12 = C keys)
  let kbMin = 36; // C2
  let kbMax = 72; // C5
  if (pianoBricks.length >= 4) {
    const midis = pianoBricks.map((b) => b.midi);
    const pLo = Math.floor((percentile(midis, 0.02) - 2) / 12) * 12;
    const pHi = Math.ceil((percentile(midis, 0.98) + 2) / 12) * 12;
    kbMin = clamp(pLo, 24, 60);
    kbMax = clamp(Math.max(kbMin + 36, pHi), kbMin + 36, 96);
    if (kbMax - kbMin > 48) {
      kbMax = kbMin + 48;
    }
  }

  // Build strictly non-overlapping 4-lane Rhythm-Game chart notes
  const rhythmNotes: StageRhythmNote[] = [];
  let rNoteId = 1;

  const buildMelodicLaneNotes = (
    laneKey: 'vocals' | 'harmony' | 'bass',
    laneIndex: number,
    sourceBricks: readonly StageQuantizedBrick[],
    defaultInst: Instrument,
  ) => {
    const sorted = [...sourceBricks].sort((a, b) => a.startTime - b.startTime || b.energy - a.energy);
    const deduped: StageQuantizedBrick[] = [];
    for (const b of sorted) {
      const prev = deduped[deduped.length - 1];
      if (prev && b.startTime - prev.startTime < 0.095) {
        if (b.energy > prev.energy) deduped[deduped.length - 1] = b;
        continue;
      }
      deduped.push(b);
    }

    for (let i = 0; i < deduped.length; i += 1) {
      const cur = deduped[i];
      const next = deduped[i + 1];
      const maxEnd = next ? next.startTime - 0.038 : cur.endTime;
      const clampedEnd = Math.max(cur.startTime + 0.05, Math.min(cur.endTime, maxEnd));
      const dur = clampedEnd - cur.startTime;
      const isHold = dur >= 0.24;
      rhythmNotes.push({
        id: `rn_${rNoteId++}`,
        laneKey,
        laneIndex,
        instrument: cur.instrument ?? defaultInst,
        color: cur.color,
        kind: isHold ? 'hold' : 'tap',
        startTime: cur.startTime,
        endTime: isHold ? clampedEnd : cur.startTime + 0.05,
        energy: cur.energy,
      });
    }
  };

  buildMelodicLaneNotes('vocals', 0, pianoBricks.filter((b) => b.role === 'lead'), 'vocals');
  buildMelodicLaneNotes('harmony', 1, keptHarmony, 'other');
  buildMelodicLaneNotes('bass', 2, pianoBricks.filter((b) => b.role === 'bass'), 'bass');

  // Lane 3: Drums (prioritize kick & snare over simultaneous hi-hat so gems stay crisp)
  const sortedDrums = [...drumHits].sort((a, b) => a.time - b.time);
  let lastDrumTime = -1;
  let lastDrumPriority = 0;
  for (const hit of sortedDrums) {
    const drumKind: 'kick' | 'snare' | 'hi_hat' = hit.lane === 'kick'
      ? 'kick'
      : hit.lane === 'hi_hat'
        ? 'hi_hat'
        : 'snare';
    const prio = drumKind === 'kick' ? 3 : drumKind === 'snare' ? 3 : 1;
    if (hit.time - lastDrumTime < 0.055) {
      if (prio > lastDrumPriority && rhythmNotes.length > 0) {
        rhythmNotes.pop();
      } else {
        continue;
      }
    }
    const col = drumKind === 'kick'
      ? style.drumColors.kick
      : drumKind === 'snare'
        ? style.drumColors.snare
        : style.drumColors.hi_hat;
    rhythmNotes.push({
      id: `rn_${rNoteId++}`,
      laneKey: 'drums',
      laneIndex: 3,
      instrument: 'drums',
      color: col,
      kind: 'tap',
      drumKind,
      startTime: hit.time,
      endTime: hit.time + 0.04,
      energy: drumKind === 'hi_hat' ? 0.55 : 0.92,
    });
    lastDrumTime = hit.time;
    lastDrumPriority = prio;
  }

  rhythmNotes.sort((a, b) => a.startTime - b.startTime || a.laneIndex - b.laneIndex);

  // Detect Phigros-style simultaneous multi-lane chord hits (within 36ms window)
  const chordConnectors: StageChordConnector[] = [];
  let cIdx = 0;
  while (cIdx < rhythmNotes.length) {
    const anchor = rhythmNotes[cIdx];
    if (anchor.drumKind === 'hi_hat') {
      cIdx += 1;
      continue;
    }
    let j = cIdx + 1;
    let minLane = anchor.laneIndex;
    let maxLane = anchor.laneIndex;
    const lanes = new Set<number>([anchor.laneIndex]);
    while (j < rhythmNotes.length && rhythmNotes[j].startTime - anchor.startTime <= 0.036) {
      if (rhythmNotes[j].drumKind !== 'hi_hat') {
        lanes.add(rhythmNotes[j].laneIndex);
        minLane = Math.min(minLane, rhythmNotes[j].laneIndex);
        maxLane = Math.max(maxLane, rhythmNotes[j].laneIndex);
      }
      j += 1;
    }
    if (lanes.size >= 2) {
      chordConnectors.push({
        time: anchor.startTime,
        minLaneIndex: minLane,
        maxLaneIndex: maxLane,
      });
      cIdx = j;
    } else {
      cIdx += 1;
    }
  }

  return {
    pianoBricks,
    keyboardRange: { minMidi: kbMin, maxMidi: kbMax },
    rhythmNotes,
    chordConnectors,
  };
}

function estimateVisualCharUnits(text: string): number {
  let units = 0;
  for (const ch of text) {
    units += ch.charCodeAt(0) > 255 ? 1.8 : 1.0;
  }
  return units;
}

function buildStageLyrics(
  rawLyrics: readonly RawLyricWord[],
  vocalTrack: StageTrackWave | undefined,
  masterEnvelope: Float32Array,
  hz: number,
  duration: number,
): StageLyricWord[] {
  if (!rawLyrics || rawLyrics.length === 0) return [];

  const cleaned = rawLyrics
    .map((w) => ({
      text: (w.text ?? '').replace(/^[\s,.;:!?"]+/, '').replace(/[\s,.;:!?"]+$/, '').trim(),
      startTime: clamp(w.startTime, 0, duration),
      endTime: clamp(Math.max(w.startTime + 0.06, w.endTime), 0, duration),
    }))
    .filter((w) => w.text.length > 0 && Number.isFinite(w.startTime))
    .sort((a, b) => a.startTime - b.startTime);

  if (cleaned.length === 0) return [];

  // Group ultra-rapid short unstressed words (< 0.24s) so mobile-scaled 56px words never overlap
  const grouped: { text: string; startTime: number; endTime: number }[] = [];
  for (const item of cleaned) {
    const prev = grouped[grouped.length - 1];
    if (prev) {
      const prevDur = prev.endTime - prev.startTime;
      const gap = item.startTime - prev.endTime;
      const hasCjk = /[\u3040-\u9fff]/.test(prev.text) || /[\u3040-\u9fff]/.test(item.text);
      const sep = hasCjk ? '' : ' ';
      const joined = `${prev.text}${sep}${item.text}`;
      if (prevDur < 0.24 && gap < 0.09 && estimateVisualCharUnits(joined) <= 8.5) {
        prev.text = joined;
        prev.endTime = Math.max(prev.endTime, item.endTime);
        continue;
      }
      // Guarantee non-overlapping end times
      if (prev.endTime > item.startTime - 0.02) {
        prev.endTime = Math.max(prev.startTime + 0.05, item.startTime - 0.02);
      }
    }
    grouped.push({ ...item });
  }

  const envSource = vocalTrack?.smoothEnvelope ?? masterEnvelope;
  const envHz = vocalTrack?.sampleRateHz ?? hz;

  return grouped.map((w, idx) => ({
    id: `lw_${idx + 1}`,
    text: w.text,
    startTime: w.startTime,
    endTime: w.endTime,
    energy: clamp(meanRange(envSource, envHz, w.startTime, Math.max(w.startTime + 0.05, w.endTime)), 0.15, 1.1),
  }));
}

/**
 * Analyze an AnalysisResult (plus optional high-resolution stem envelopes,
 * pitch contours, and word-level lyrics) into a deterministic StageScene.
 */
export function buildStageScene(
  result: AnalysisResult,
  highResEnvelopes?: StemEnvelopeMap,
  envelopeHz = 100,
  styleOption: StageStyleId = 'auto',
  melodyContours?: readonly RawMelodyContour[],
  harmonyBars?: readonly RawHarmonyBar[],
  rawLyrics?: readonly RawLyricWord[],
  harmonyAnalysis?: StageChordAnalysis,
  stemStats?: StageStemStats,
  multiInstruments?: readonly StageDetectedInstrument[],
): StageScene {
  const duration = Math.max(0.5, result.duration || 1);
  const beatInterval = medianBeatInterval(result.beats) ?? (result.bpm ? 60 / result.bpm : 0.5);
  const bpm = result.bpm ?? Math.round(60 / beatInterval);
  const meter = result.grid?.beats_per_bar === 3 ? 3 : 4;

  const rawTracks: { instrument: Instrument; label: string; baseColor: string; envelope: Float32Array }[] = [];
  const stemMeans: Partial<Record<Instrument, number>> = {};
  const isAvailable = (instrument: Instrument): boolean => result.tracks.some(
    (track) => track.instrument === instrument && track.available,
  ) && (!stemStats || stemStats[instrument]?.active === true);
  // The four-stem export has one harmony source. Legacy results may list
  // other instrument files as well, but they must not create more tracks.
  const harmonySource = (['other', 'guitar', 'piano'] as const).find(isAvailable);
  for (const meta of STAGE_STEM_META) {
    if (['other', 'guitar', 'piano'].includes(meta.key) && meta.key !== harmonySource) continue;
    const track = result.tracks.find((item) => item.instrument === meta.key && item.available);
    if (!track || !isAvailable(meta.key)) continue;
    const raw = highResEnvelopes?.[meta.key] ?? track.peaks ?? [];
    const envelope = resampleEnvelope(raw, duration, envelopeHz);
    const rms = stemStats?.[meta.key]?.relRms;
    stemMeans[meta.key] = typeof rms === 'number' && Number.isFinite(rms) && rms >= 0 ? rms : meanAll(envelope);
    rawTracks.push({
      instrument: meta.key,
      label: meta.label,
      baseColor: meta.color,
      envelope,
    });
  }

  const masterRaw = highResEnvelopes?.original ?? result.waveform ?? [];
  const masterEnvelope = resampleEnvelope(masterRaw, duration, envelopeHz);

  const drumHits: StageDrumHit[] = [];
  const kickTimes: number[] = [];
  const snareTimes: number[] = [];
  const hihatTimes: number[] = [];

  const sortedEvents = (isAvailable('drums') ? result.events : [])
    .filter((ev) => ev.instrument === 'drums' && Number.isFinite(ev.timestamp) && ev.timestamp >= 0)
    .sort((a, b) => a.timestamp - b.timestamp);

  for (const ev of sortedEvents) {
    const lane = classifyDrumEvent(ev.event_type);
    drumHits.push({
      id: ev.id,
      time: ev.timestamp,
      lane,
      confidence: typeof ev.confidence === 'number' && Number.isFinite(ev.confidence) ? ev.confidence : 0.85,
    });
    if (lane === 'kick') kickTimes.push(ev.timestamp);
    else if (lane === 'snare') snareTimes.push(ev.timestamp);
    else if (lane === 'hi_hat') hihatTimes.push(ev.timestamp);
    else snareTimes.push(ev.timestamp);
  }

  const rawBars = buildBarBoundaries(result.beats, result.downbeats, meter, duration);
  const hitTimes = drumHits.map((hit) => hit.time);
  const barMetrics = rawBars.map((bounds, idx) => {
    const span = Math.max(0.25, bounds.end - bounds.start);
    const masterMean = meanRange(masterEnvelope, envelopeHz, bounds.start, bounds.end);
    const activeStems: Instrument[] = [];
    let stemEnergySum = 0;
    for (const tr of rawTracks) {
      const m = meanRange(tr.envelope, envelopeHz, bounds.start, bounds.end);
      stemEnergySum += m;
      if (m >= 0.16) activeStems.push(tr.instrument);
    }
    const stemMean = rawTracks.length > 0 ? stemEnergySum / rawTracks.length : masterMean;
    const hitCount = upperBound(hitTimes, bounds.end - 0.001) - upperBound(hitTimes, bounds.start - 0.001);
    const drumDensity = hitCount / span;
    return {
      barNumber: idx + 1,
      startTime: bounds.start,
      endTime: bounds.end,
      masterMean,
      stemMean,
      activeRatio: rawTracks.length > 0 ? activeStems.length / rawTracks.length : 0.5,
      activeStems,
      drumDensity,
    };
  });

  const maxDensity = Math.max(1, percentile(barMetrics.map((b) => b.drumDensity), 0.95));
  const rawComposites = barMetrics.map(
    (b) => 0.46 * b.masterMean + 0.28 * b.stemMean + 0.14 * b.activeRatio + 0.12 * clamp(b.drumDensity / maxDensity, 0, 1.2),
  );
  const lowRef = percentile(rawComposites, 0.12);
  const highRef = Math.max(lowRef + 0.08, percentile(rawComposites, 0.9));
  const dynamicSpan = highRef - lowRef;
  const normalized = rawComposites.map((val) => clamp((val - lowRef) / (highRef - lowRef), 0, 1));

  const detectedStyleId = detectStageStyleId({
    bpm,
    duration,
    stemMeans,
    drumHitCount: drumHits.length,
    kickCount: kickTimes.length,
    dynamicSpan,
    stemStats,
  });
  const style = resolveStageStyleProfile(styleOption, detectedStyleId);
  const activeLanes: StageRhythmLaneKey[] = (['vocals', 'harmony', 'bass', 'drums'] as const)
    .filter((lane) => lane === 'harmony'
      ? harmonySource !== undefined
      : isAvailable(lane));
  const detectedInstruments: StageDetectedInstrument[] = (multiInstruments ?? [])
    .filter((item) => item && item.noteCount > 0)
    .map((item) => ({ ...item }));
  const harmonyLabel = resolveHarmonyLabel(
    rawTracks.map((track) => track.instrument), style.id, stemStats, detectedInstruments,
  );
  const soloInstrumental = !activeLanes.includes('vocals') && !activeLanes.includes('drums') && activeLanes.length > 0;
  const primaryHarmonyTag = detectedInstruments.find(
    (item) => item.id !== 'vocals' && item.id !== 'bass' && item.id !== 'cello',
  )?.id;

  const tracks: StageTrackWave[] = rawTracks.map((tr) => ({
    instrument: tr.instrument,
    label: tr.instrument === 'other' ? harmonyLabel : tr.label,
    color: tr.instrument === 'other' && harmonyLabel === 'Piano' ? style.stemColors.piano
      : style.stemColors[tr.instrument] ?? tr.baseColor,
    envelope: tr.envelope,
    smoothEnvelope: buildSmoothedEnvelope(tr.envelope, envelopeHz, style.curveSmoothing),
    sampleRateHz: envelopeHz,
  }));
  const smoothMasterEnvelope = buildSmoothedEnvelope(masterEnvelope, envelopeHz, style.curveSmoothing);

  // Light 3-tap temporal smoothing that preserves sharp drops
  const smoothed = normalized.map((val, idx) => {
    const prev = normalized[Math.max(0, idx - 1)];
    const next = normalized[Math.min(normalized.length - 1, idx + 1)];
    if (val - prev >= 0.22) return clamp(0.78 * val + 0.22 * next, 0, 1);
    return clamp(0.2 * prev + 0.6 * val + 0.2 * next, 0, 1);
  });

  const medianDensity = Math.max(0.5, percentile(barMetrics.map((b) => b.drumDensity), 0.5));
  const vocalEnvelope = rawTracks.find((track) => track.instrument === 'vocals')?.envelope;
  const climaxScores = smoothed.map((energy, idx) => {
    const bar = barMetrics[idx];
    const previous = smoothed.slice(Math.max(0, idx - 3), idx);
    const priorEnergy = previous.length ? previous.reduce((sum, value) => sum + value, 0) / previous.length : energy;
    const contrast = clamp(0.5 + (energy - priorEnergy) * 1.5, 0, 1);
    const vocals = vocalEnvelope ? meanRange(vocalEnvelope, envelopeHz, bar.startTime, bar.endTime) : 0;
    return 0.56 * energy + 0.17 * bar.activeRatio + 0.13 * vocals + 0.14 * contrast;
  });
  const climaxCut = percentile(climaxScores, 0.70);
  const energyFloor = Math.max(0.40, percentile(smoothed, 0.44));
  const calmCut = Math.min(0.36, Math.max(0.20, percentile(smoothed, 0.24)));
  // A hard-limited mix can put dozens of bars exactly on the cutoff.
  // Break ties in playback order to preserve phrases instead of labeling
  // the entire loud plateau as one continuous chorus.
  const climaxBars = new Set(climaxScores.map((_, i) => i)
    .filter(i => climaxScores[i] >= climaxCut && smoothed[i] >= energyFloor)
    .sort((a, b) => climaxScores[b] - climaxScores[a])
    .slice(0, Math.ceil(smoothed.length * 0.35)));
  const sections: StageSectionKind[] = smoothed.map((energy, idx) => {
    if (climaxBars.has(idx)) return 'chorus';
    if (energy < calmCut) return 'calm';
    return 'groove';
  });

  // The band can hit the downbeat a bar before the singer returns.
  for (let i = 1; i + 2 < sections.length; i += 1) {
    if (sections[i + 1] === 'chorus' && sections[i + 2] === 'chorus' &&
        smoothed[i] >= 0.78 && smoothed[i] - smoothed[i - 1] >= 0.22) sections[i] = 'chorus';
  }

  // Identify 1-2 bar build-ups immediately preceding a chorus
  for (let i = 0; i < sections.length - 1; i += 1) {
    const nextIsChorus = sections[i + 1] === 'chorus' || (i + 2 < sections.length && sections[i + 2] === 'chorus');
    const denseFill = barMetrics[i].drumDensity >= medianDensity * 1.18;
    const risingIntoChorus = sections[i + 1] === 'chorus' && smoothed[i + 1] - smoothed[i] >= 0.14;
    if (sections[i] !== 'chorus' && nextIsChorus && (denseFill || risingIntoChorus)) {
      sections[i] = 'buildup';
    }
  }

  const dropTimes: number[] = [];
  const instrumentalEntries = barMetrics.map((bar, i) => !vocalEnvelope && i >= 2 && smoothed[i] >= 0.8
    && bar.activeStems.some(stem => !barMetrics[i - 1].activeStems.includes(stem)
      && !barMetrics[i - 2].activeStems.includes(stem) && barMetrics[i + 1]?.activeStems.includes(stem)));
  // A piano crescendo leading into the bass entrance is one build and drop.
  for (let i = 2; i < instrumentalEntries.length; i += 1) {
    if (instrumentalEntries[i] && sections[i] === 'chorus') {
      sections[i - 1] = sections[i - 2] = 'buildup';
    }
  }
  const bars: StageBarSegment[] = barMetrics.map((b, idx) => {
    const prevSection = idx > 0 ? sections[idx - 1] : 'calm';
    const prevEnergy = idx > 0 ? smoothed[idx - 1] : 0;
    const rise = smoothed[idx] - prevEnergy;
    const scoreRise = idx > 0 ? climaxScores[idx] - climaxScores[idx - 1] : 0;
    // On a sparse instrumental the arrival of the second instrument can be
    // much more salient than a small jump in already-loud piano dynamics.
    const isDropBar = idx > 0 && sections[idx] === 'chorus' && (
      (prevSection !== 'chorus' && (rise >= 0.06 || scoreRise >= 0.05)) || rise >= 0.24 || instrumentalEntries[idx]
    );
    if (isDropBar) dropTimes.push(b.startTime);
    return {
      barNumber: b.barNumber,
      startTime: b.startTime,
      endTime: b.endTime,
      energy: smoothed[idx],
      rawEnergy: rawComposites[idx],
      drumDensity: b.drumDensity,
      activeStems: b.activeStems,
      section: sections[idx],
      isDropBar,
    };
  });

  // Strong limiting may leave only a small lift at a sustained chorus.
  // Use that entrance when no clear drop was found after the opening.
  const opening = Math.min(25, duration * 0.14);
  if (!dropTimes.some(t => t >= opening && t <= duration - 7)) {
    for (let i = 1; i + 2 < bars.length; i += 1) {
      const bar = bars[i];
      if (bar.startTime < opening || bar.isDropBar || bars[i - 1].section === 'chorus') continue;
      if (bar.section === 'chorus' && sections[i + 1] === 'chorus' && sections[i + 2] === 'chorus'
          && bar.energy - bars[i - 1].energy >= 0.015) {
        bar.isDropBar = true;
        dropTimes.push(bar.startTime);
      }
    }
    dropTimes.sort((a, b) => a - b);
  }

  // Detect dramatic stem entries (silent for >= 2 bars, then active for >= 2 bars)
  const stemEntries: StageStemEntry[] = [];
  for (const tr of tracks) {
    const barMeans = barMetrics.map((b) => meanRange(tr.envelope, envelopeHz, b.startTime, b.endTime));
    for (let i = 1; i < barMeans.length - 1; i += 1) {
      const silentBefore = barMeans[i - 1] < 0.08 && (i < 2 || barMeans[i - 2] < 0.09);
      const strongNow = barMeans[i] >= 0.22 && barMeans[i + 1] >= 0.18;
      const lastForTrack = [...stemEntries].reverse().find((e) => e.instrument === tr.instrument);
      if (silentBefore && strongNow && (!lastForTrack || barMetrics[i].startTime - lastForTrack.time > 12)) {
        stemEntries.push({
          instrument: tr.instrument,
          label: tr.label,
          color: tr.color,
          time: barMetrics[i].startTime,
          barNumber: barMetrics[i].barNumber,
        });
      }
    }
  }
  stemEntries.sort((a, b) => a.time - b.time);

  const { phrases: melodyPhrases, pitchRange } = buildMelodyPhrasesFromContours(
    (melodyContours ?? []).filter((contour) => tracks.some(tr => tr.instrument === contour.instrument)),
    (harmonyBars ?? []).filter((bar) => bar.instrument === harmonySource),
    tracks,
    style,
    duration,
    envelopeHz,
    !melodyContours?.length && !harmonyBars?.length,
  );
  const {
    pianoBricks,
    keyboardRange,
    rhythmNotes,
    chordConnectors,
  } = buildQuantizedPianoAndRhythmData(melodyPhrases, drumHits, style, soloInstrumental, primaryHarmonyTag);

  const vocalTrack = tracks.find((t) => t.instrument === 'vocals');
  const lyricWords = buildStageLyrics(
    isAvailable('vocals') ? rawLyrics ?? [] : [],
    vocalTrack,
    smoothMasterEnvelope,
    envelopeHz,
    duration,
  );

  const chords = activeLanes.includes('harmony') ? normalizeStageChords(harmonyAnalysis?.chords ?? [], duration) : [];
  const key = harmonyAnalysis?.key ? { ...harmonyAnalysis.key } : null;
  if (key) markPivots(chords);
  const arrangementCues = buildArrangementCues(bars, tracks, stemEntries, chords);

  const cleanTitle = (result.filename || 'Untitled Track').replace(/\.(mp3|wav|flac|ogg|m4a)$/i, '');

  const measures = measureGrid({ beats: result.beats, downbeats: result.downbeats, bars, duration, bpm, meter })
    .map((bar, i) => ({ ...bar, even: i % 2 === 1 }));
  const scene: StageScene = {
    barSeconds: clamp(beatInterval * meter, 0.9, 8),
    measures,
    score: buildStageScore(melodyContours ?? [], melodyContours?.length || harmonyBars?.length ? pianoBricks : [],
      activeLanes, measures, chords, duration, detectedInstruments),
    grooves: [],
    title: cleanTitle,
    duration,
    bpm,
    meter,
    detectedStyleId,
    style,
    atmosphere: buildStageAtmosphere(null, 0, 0, false, 'off', style),
    beats: [...result.beats],
    downbeats: [...result.downbeats],
    bars,
    tracks,
    masterEnvelope,
    smoothMasterEnvelope,
    envelopeHz,
    drumHits,
    kickTimes,
    snareTimes,
    hihatTimes,
    dropTimes,
    stemEntries,
    melodyPhrases,
    pitchRange,
    pianoBricks,
    keyboardRange,
    rhythmNotes,
    chordConnectors,
    lyricWords,
    key,
    chords,
    arrangementCues,
    activeLanes,
    harmonyLabel,
    detectedInstruments,
    stemStats,
  };
  scene.grooves = buildGrooveBars(scene, measures);
  return scene;
}

/**
 * Evaluate continuous frame state at timestamp `time` (seconds).
 * Drives dynamic scroll/camera velocity, buildup implosion charge,
 * drop shockwaves, stem levels, and style-damped drum impulses.
 */
export function evaluateStageFrame(scene: StageScene, time: number): StageFrameState {
  const t = clamp(time, 0, scene.duration);
  let barIdx = 0;
  for (let i = 0; i < scene.bars.length; i += 1) {
    if (t >= scene.bars[i].startTime) barIdx = i;
    else break;
  }
  const bar = scene.bars[barIdx] ?? {
    barNumber: 1,
    startTime: 0,
    endTime: scene.duration,
    energy: 0.5,
    section: 'groove' as StageSectionKind,
    isDropBar: false,
  };

  const barSpan = Math.max(0.2, bar.endTime - bar.startTime);
  const barProgress = clamp((t - bar.startTime) / barSpan, 0, 1);
  const nextBar = scene.bars[Math.min(scene.bars.length - 1, barIdx + 1)] ?? bar;
  const smoothStep = barProgress * barProgress * (3 - 2 * barProgress);
  const continuousEnergy = clamp(bar.energy * (1 - smoothStep * 0.65) + nextBar.energy * (smoothStep * 0.65), 0, 1);

  // Style-aware dynamic motion window: calm glides slowly, chorus accelerates >2.2x
  const speedScale = scene.style.motionSpeedScale;
  const sectionTargetWindow = bar.section === 'chorus'
    ? 3.25 / speedScale
    : bar.section === 'buildup'
      ? (4.7 - 1.15 * barProgress) / speedScale
      : bar.section === 'groove'
        ? 5.6 / Math.sqrt(speedScale)
        : 7.45 / Math.sqrt(speedScale);
  const energyWindow = (7.55 - 4.3 * continuousEnergy) / Math.pow(speedScale, 0.7);
  const baseCalmWindow = 7.45 / Math.sqrt(speedScale);
  const rushWindow = bar.section === 'chorus' ? baseCalmWindow / 2.3 : 8.6;
  const windowSeconds = clamp(0.55 * sectionTargetWindow + 0.45 * energyWindow, 2.75, rushWindow);
  const pixelsPerSecondFactor = baseCalmWindow / windowSeconds;

  const beatIdx = Math.max(0, upperBound(scene.beats, t) - 1);
  const bStart = scene.beats[beatIdx] ?? 0;
  const bEnd = scene.beats[beatIdx + 1] ?? (bStart + 60 / Math.max(40, scene.bpm));
  const beatPhase = clamp((t - bStart) / Math.max(0.1, bEnd - bStart), 0, 1);
  const beatInBar = (Math.floor(barProgress * scene.meter) % scene.meter) + 1;

  // Softer, longer decay for acoustic/ballad styles; snappier decay for cyber/anthem
  const decayScale = 0.8 + 0.5 * scene.style.curveSmoothing;
  const kickImpulse = computeImpulse(scene.kickTimes, t, 0.175 * decayScale, 0.008);
  const snareImpulse = computeImpulse(scene.snareTimes, t, 0.21 * decayScale, 0.006);
  const hihatImpulse = computeImpulse(scene.hihatTimes, t, 0.085 * decayScale, 0.004);
  const downbeatImpulse = computeImpulse(scene.downbeats, t, 0.28 * decayScale, 0.01);

  let dropShockwave = 0;
  const dropIdx = upperBound(scene.dropTimes, t + 0.01) - 1;
  if (dropIdx >= 0) {
    const dt = t - scene.dropTimes[dropIdx];
    if (dt >= -0.01 && dt <= 1.2) {
      dropShockwave = clamp(1 - dt / 1.2, 0, 1);
    }
  }

  const buildupCharge = bar.section === 'buildup' ? clamp(0.25 + 0.75 * barProgress, 0, 1) : 0;

  const stemLevels: Partial<Record<Instrument, number>> = {};
  const rankedColors = scene.tracks
    .map((tr) => {
      const level = clamp(sampleEnvelopeAt(tr.smoothEnvelope, tr.sampleRateHz, t), 0, 1.15);
      stemLevels[tr.instrument] = level;
      return { color: tr.color, level };
    })
    .sort((a, b) => b.level - a.level);

  const primaryColors: [string, string] = [
    rankedColors[0]?.color ?? scene.style.accentColor,
    rankedColors[1]?.color ?? scene.style.chargeColor,
  ];

  let recentEntry: StageStemEntry | null = null;
  for (const entry of scene.stemEntries) {
    const dt = t - entry.time;
    if (dt >= -0.05 && dt <= 2.6) recentEntry = entry;
  }

  return {
    time: t,
    barNumber: bar.barNumber,
    beatInBar,
    beatPhase,
    section: bar.section,
    energy: continuousEnergy,
    windowSeconds,
    pixelsPerSecondFactor,
    kickImpulse,
    snareImpulse,
    hihatImpulse,
    downbeatImpulse,
    dropShockwave,
    buildupCharge,
    primaryColors,
    stemLevels,
    recentEntry,
  };
}

/**
 * Automatically find the best highlight clip window of `clipDuration` seconds
 * that captures a dramatic Calm/Build-up -> Chorus Drop transition.
 */
export function findBestHighlightWindow(scene: StageScene, clipDuration = 20): { start: number; end: number; dropTime: number } {
  if (scene.duration <= clipDuration) {
    return { start: 0, end: scene.duration, dropTime: scene.dropTimes[0] ?? scene.duration * 0.4 };
  }

  let bestScore = -Infinity;
  let bestDrop = scene.duration * 0.45;

  const candidates = scene.dropTimes.length > 0
    ? scene.dropTimes
    : scene.bars.filter((b) => b.energy >= 0.65).map((b) => b.startTime);
  const laterDropFloor = Math.min(25, scene.duration * 0.14);
  const hasLaterDrop = scene.dropTimes.some((time) => time >= laterDropFloor && time <= scene.duration - 7);

  for (const dropTime of candidates) {
    if (dropTime < 6 || dropTime > scene.duration - 7) continue;
    const preBars = scene.bars.filter((b) => b.endTime <= dropTime + 0.1 && b.startTime >= dropTime - 9);
    const postBars = scene.bars.filter((b) => b.startTime >= dropTime - 0.1 && b.endTime <= dropTime + 12);
    if (preBars.length === 0 || postBars.length === 0) continue;

    const minPreEnergy = Math.min(...preBars.map((b) => b.energy));
    const meanPostEnergy = postBars.reduce((acc, b) => acc + b.energy, 0) / postBars.length;
    const hasBuildup = preBars.some((b) => b.section === 'buildup') ? 0.18 : 0;
    const openingPenalty = hasLaterDrop && dropTime < laterDropFloor ? 2.5 : 0;
    const phrase = scene.bars.filter(b => b.startTime >= dropTime - 0.1 && b.startTime < dropTime + 16);
    const sustained = phrase.filter(b => b.section === 'chorus').length / Math.max(1, phrase.length);
    const richness = postBars.reduce((sum, b) => sum + b.activeStems.length, 0)
      / (postBars.length * Math.max(1, scene.tracks.length));
    const vocal = scene.tracks.find(tr => tr.instrument === 'vocals');
    const voiceLift = vocal
      ? meanRange(vocal.envelope, scene.envelopeHz, dropTime, dropTime + 6)
        - meanRange(vocal.envelope, scene.envelopeHz, dropTime - 6, dropTime)
      : 0;
    const instrumentalBalance = !vocal && scene.tracks.length > 1
      ? Math.min(...scene.tracks.map(tr => meanRange(tr.envelope, scene.envelopeHz, dropTime, dropTime + 6))) : 0;
    const contrastScore = (meanPostEnergy - minPreEnergy) * 1.1 + meanPostEnergy * 0.7 + hasBuildup
      + 0.85 * sustained + 0.38 * richness + 0.45 * voiceLift + 2 * instrumentalBalance - openingPenalty;

    if (contrastScore > bestScore) {
      bestScore = contrastScore;
      bestDrop = dropTime;
    }
  }

  const start = clamp(bestDrop - clipDuration * 0.48, 0, Math.max(0, scene.duration - clipDuration));
  return {
    start: Number(start.toFixed(2)),
    end: Number((start + clipDuration).toFixed(2)),
    dropTime: Number(bestDrop.toFixed(2)),
  };
}

const MIN_LOOP_LEVEL = 0.035;

function loopLaneLevel(scene: StageScene, lane: StageRhythmLaneKey, start: number, end: number): number {
  const track = scene.tracks.find(({ instrument }) => lane === 'harmony'
    ? instrument === 'other' || instrument === 'guitar' || instrument === 'piano'
    : instrument === lane);
  return track ? meanRange(track.envelope, track.sampleRateHz, start, end) : 0;
}

/** Select a continuous, full-bar chorus window with all audible layers. */
export function findBestChorusLoop(scene: StageScene, bars = 0): { start: number; end: number } {
  const count = Number.isFinite(bars) && bars > 0
    ? Math.max(1, Math.floor(bars)) : scene.bpm < 105 ? 2 : 4;
  const beatDuration = medianBeatInterval(scene.beats) ?? (60 / Math.max(40, scene.bpm || 120));
  const barDuration = Math.max(0.1, beatDuration * scene.meter);
  const downbeats = [...new Set(scene.downbeats.filter((time) => Number.isFinite(time)
    && time >= 0 && time <= scene.duration))].sort((a, b) => a - b);
  const beats = scene.beats.filter((time) => Number.isFinite(time)).sort((a, b) => a - b);
  const validSpan = (start: number, end: number): boolean => {
    const span = end - start;
    if (span < barDuration * 0.75 || span > barDuration * 1.25) return false;
    if (beats.length === 0) return true;
    const tolerance = beatDuration * 0.16;
    const beatCount = upperBound(beats, end - tolerance) - upperBound(beats, start - tolerance);
    return beatCount >= scene.meter - 1 && beatCount <= scene.meter + 1;
  };

  const candidates: { start: number; end: number }[] = [];
  // Use the measured downbeats when possible. Missing downbeats must not turn
  // a two-bar gap into one bar of a loop.
  for (let i = 0; i + count < downbeats.length; i += 1) {
    let j = i;
    let completed = 0;
    while (completed < count && j + 1 < downbeats.length) {
      // Piano transcriptions sometimes mark two downbeats per four-beat bar.
      const next = j + (downbeats[j + 1] - downbeats[j] < barDuration * 0.67 ? 2 : 1);
      if (next >= downbeats.length || !validSpan(downbeats[j], downbeats[next])) break;
      j = next;
      completed += 1;
    }
    if (completed === count) candidates.push({ start: downbeats[i], end: downbeats[j] });
  }
  if (candidates.length === 0) {
    for (let i = 0; i + count <= scene.bars.length; i += 1) {
      const group = scene.bars.slice(i, i + count);
      const valid = group.every((bar, j) => validSpan(bar.startTime, bar.endTime)
        && (j === 0 || Math.abs(bar.startTime - group[j - 1].endTime) < 0.05));
      if (valid) candidates.push({ start: group[0].startTime, end: group[group.length - 1].endTime });
    }
  }
  if (candidates.length === 0) {
    return { start: 0, end: Math.min(scene.duration, count * barDuration) };
  }

  const lanes = scene.activeLanes;
  const bestDrop = findBestHighlightWindow(scene).dropTime;
  const average = (values: number[]): number => values.reduce((sum, value) => sum + value, 0) / Math.max(1, values.length);
  let best = candidates[0];
  let bestScore = -Infinity;
  for (const candidate of candidates) {
    const { start, end } = candidate;
    const span = Math.max(0.1, end - start);
    const levels = lanes.map((lane) => loopLaneLevel(scene, lane, start, end));
    const firstEnd = Math.min(end, start + barDuration);
    const firstLevels = lanes.map((lane) => loopLaneLevel(scene, lane, start, firstEnd));
    const weakest = levels.length ? Math.min(...levels) : 0;
    const firstWeakest = firstLevels.length ? Math.min(...firstLevels) : 0;
    const quietFirstShare = firstLevels.filter((value) => value < 0.10).length / Math.max(1, firstLevels.length);
    let chorusShare = 0;
    let energy = 0;
    for (const bar of scene.bars) {
      const overlap = Math.max(0, Math.min(end, bar.endTime) - Math.max(start, bar.startTime));
      if (bar.section === 'chorus') chorusShare += overlap / span;
      energy += bar.energy * overlap / span;
    }
    const dropDistance = scene.dropTimes.reduce((min, time) => Math.min(min, Math.abs(time - start)), Infinity);
    const dropBonus = Math.max(0, 1 - dropDistance / Math.max(0.1, beatDuration * 1.3));
    // A phrase whose next downbeat repeats the opening harmony loops cleanly,
    // even when the biggest drum accent lands in the preceding vocal pickup.
    const opening = scene.chords.find((chord) => Math.abs(chord.startTime - start) < beatDuration * 0.2);
    const repeats = opening && scene.chords.some((chord) =>
      Math.abs(chord.startTime - end) < beatDuration * 0.2 && chord.symbol === opening.symbol);
    const tonicStart = opening?.roman === 'I' || opening?.roman === 'i';
    const phraseBonus = repeats ? (tonicStart ? 0.13 : 0.10) * opening.confidence : 0;
    const lead = loopLaneLevel(scene, 'vocals', start, end);
    const hookBonus = start >= bestDrop - beatDuration && start <= bestDrop + barDuration * 1.5
      ? 0.20 * Math.min(1, weakest / 0.12) : 0;
    const quietLayerPenalty = weakest < MIN_LOOP_LEVEL ? 3 : 0;
    const score = 0.85 * average(levels) + 0.25 * weakest + 0.18 * average(firstLevels) + 0.25 * lead + hookBonus - quietLayerPenalty
      + 0.14 * firstWeakest - 0.30 * quietFirstShare + 0.30 * chorusShare
      + 0.06 * energy + 0.04 * dropBonus + phraseBonus;
    if (score > bestScore) { bestScore = score; best = candidate; }
  }
  return best;
}

/** Preserve the four-lane helper for callers without a scene. */
export function getDeconstructionStage(index: number): { activeLanes: StageRhythmLaneKey[]; deconstructBanner: string } {
  const stage = Math.max(0, Math.min(3, Math.floor(Number.isFinite(index) ? index : 0)));
  return getDeconstructionStages({ activeLanes: ['drums', 'bass', 'harmony', 'vocals'], harmonyLabel: 'Guitar' })[stage];
}

/** Build only the stages that have audible layers in this scene. */
export function getDeconstructionStages(
  scene: Pick<StageScene, 'activeLanes' | 'harmonyLabel'>,
): { activeLanes: StageRhythmLaneKey[]; deconstructBanner: string }[] {
  const order: StageRhythmLaneKey[] = ['drums', 'bass', 'harmony', 'vocals'];
  const lanes = order.filter((lane) => scene.activeLanes.includes(lane));
  if (lanes.length < 2) return [];
  const labels: Record<StageRhythmLaneKey, string> = {
    drums: 'Drums', bass: 'Bass', harmony: scene.harmonyLabel, vocals: 'Vocals',
  };
  return lanes.map((lane, index) => ({
    activeLanes: lanes.slice(0, index + 1),
    deconstructBanner: `${index + 1}/${lanes.length} · ${index === lanes.length - 1 ? 'Full Mix' : index === 0 ? labels[lane] : `+ ${labels[lane]}`}`,
  }));
}

/** A stem audible elsewhere in the song may be entirely absent from the hook. */
export function planDeconstruction(scene: StageScene, bars = 0) {
  const loop = scene.activeLanes.length >= 2 ? findBestChorusLoop(scene, bars) : null;
  const activeLanes = loop ? scene.activeLanes.filter(lane =>
    loopLaneLevel(scene, lane, loop.start, loop.end) >= MIN_LOOP_LEVEL) : [];
  const expanded = !scene.activeLanes.includes('vocals') && !scene.activeLanes.includes('drums');
  if (loop && expanded && scene.detectedInstruments.length >= 2) {
    const stemOrder = ['bass', 'piano', 'guitar', 'other'];
    const presentStems = stemOrder.filter((stem) => scene.score.notes.some(
      (n) => n.audioStem === stem && n.endTime > loop.start && n.startTime < loop.end,
    ));
    if (presentStems.length >= 2) {
      const labelForStem = (stem: string): string => {
        if (stem === 'bass') return 'Bass';
        if (stem === 'piano') {
          return scene.detectedInstruments.find((d) => d.audioStem === 'piano')?.label ?? 'Piano';
        }
        if (stem === 'guitar') return 'Guitar';
        const others = scene.detectedInstruments.filter((d) => d.audioStem === 'other');
        if (others.some((d) => d.id === 'violin' || d.id === 'cello' || d.id === 'strings')) return 'Strings';
        return others[0]?.label ?? 'Harmony';
      };
      const stages = presentStems.map((stem, index) => ({
        activeLanes: [...scene.activeLanes],
        activeAudioStems: index === presentStems.length - 1
          ? [...new Set([...presentStems, 'bass', 'piano', 'guitar', 'other'])]
          : presentStems.slice(0, index + 1),
        deconstructBanner: `${index + 1}/${presentStems.length} · ${index === presentStems.length - 1
          ? 'Full Mix'
          : index === 0 ? labelForStem(stem) : `+ ${labelForStem(stem)}`}`,
      }));
      return { selection: loop, stages };
    }
  }
  const stages: { activeLanes: StageRhythmLaneKey[]; activeAudioStems?: string[]; deconstructBanner: string }[] =
    getDeconstructionStages({ activeLanes, harmonyLabel: scene.harmonyLabel });
  return { selection: stages.length ? loop : null, stages };
}

/** Project only the loop and its future repetitions for rhythm-game look-ahead. */
export function buildLoopPreview(scene: StageScene, start: number, end: number, remainingLoops: number): StageScene {
  const loopStart = clamp(start, 0, scene.duration);
  const loopEnd = clamp(end, loopStart, scene.duration);
  const length = loopEnd - loopStart;
  const repeats = Math.max(0, Math.min(3, Math.floor(Number.isFinite(remainingLoops) ? remainingLoops : 0)));
  const projectIntervals = <T extends { startTime: number; endTime: number }>(items: readonly T[]): T[] => {
    const result: T[] = [];
    if (length <= 0) return result;
    for (let loop = 0; loop <= repeats; loop += 1) {
      const offset = loop * length;
      for (const item of items) {
        const from = Math.max(loopStart, item.startTime);
        const to = Math.min(loopEnd, item.endTime);
        if (to <= from) continue;
        result.push({
          ...item,
          startTime: from + offset,
          endTime: to + offset,
          ...('id' in item && typeof item.id === 'string' ? { id: `${item.id}:loop${loop}` } : {}),
        });
      }
    }
    return result;
  };
  const projectTimes = (times: readonly number[]): number[] => {
    const result: number[] = [];
    if (length <= 0) return result;
    for (let loop = 0; loop <= repeats; loop += 1) {
      for (const time of times) {
        if (time >= loopStart && time < loopEnd) result.push(time + loop * length);
      }
    }
    return result;
  };
  const chordConnectors: StageChordConnector[] = [];
  if (length > 0) {
    for (let loop = 0; loop <= repeats; loop += 1) {
      for (const connector of scene.chordConnectors) {
        if (connector.time >= loopStart && connector.time < loopEnd) {
          chordConnectors.push({ ...connector, time: connector.time + loop * length });
        }
      }
    }
  }
  // A slightly early kick belongs to the next downbeat in the matrix,
  // but its audible timestamp can still be inside the outgoing audio loop.
  const loopHits = scene.grooves.flatMap(bar => bar.hits)
    .filter(hit => hit.time >= loopStart && hit.time < loopEnd);
  const loopBars = scene.grooves.filter(bar => bar.start < loopEnd && bar.end > loopStart).map(bar => ({
    ...bar, start: Math.max(bar.start, loopStart), end: Math.min(bar.end, loopEnd),
    hits: loopHits.filter(hit => hit.time >= bar.start && hit.time < bar.end),
  }));
  const grooves: GrooveBar[] = [];
  for (let loop = 0; loop <= repeats && length > 0; loop++) {
    const offset = loop * length;
    for (const bar of loopBars) {
      grooves.push({ ...bar, start: bar.start + offset, end: bar.end + offset,
        edges: bar.edges.map(t => t + offset),
        hits: bar.hits.map(hit => ({ ...hit, time: hit.time + offset })) });
    }
  }
  // Repeat measured downbeats, not clipped interval starts. A piano loop
  // may start halfway through a bar, and the left edge shows recent history.
  const anchors = scene.measures.filter(m => m.start >= loopStart && m.start < loopEnd);
  const measures: StageMeasure[] = [];
  for (let cycle = -1; cycle <= repeats + 1 && length > 0; cycle++) {
    for (const [i, m] of anchors.entries()) {
      const next = anchors[i + 1]?.start ?? (anchors[0].start + length);
      measures.push({ start: m.start + cycle * length, end: next + cycle * length,
        even: Math.abs(cycle * anchors.length) % 2 ? !m.even : m.even });
    }
  }
  const repeatVoice = (v: VoiceScore): VoiceScore => ({ ...v, steps: projectIntervals(v.steps) });
  const { vocals, harmony, bass } = scene.score.voices;
  return {
    ...scene,
    grooves,
    measures: measures.length ? measures : scene.measures,
    score: { notes: projectIntervals(scene.score.notes),
      voices: { vocals: repeatVoice(vocals), harmony: repeatVoice(harmony), bass: repeatVoice(bass) } },
    rhythmNotes: projectIntervals(scene.rhythmNotes),
    lyricWords: projectIntervals(scene.lyricWords),
    chords: projectIntervals(scene.chords),
    chordConnectors,
    beats: projectTimes(scene.beats),
  };
}

export type GrooveAccent = 'downbeat' | 'backbeat' | 'fill' | 'syncopation' | null;

export interface GrooveHit {
  time: number;
  kind: 'kick' | 'snare' | 'hi_hat';
  slot: number;
  accent: GrooveAccent;
}

export interface GrooveSlot {
  kick: boolean;
  snare: boolean;
  hiHat: boolean;
  accent: boolean;
}

export interface GrooveBar {
  start: number;
  end: number;
  edges: number[];
  hits: GrooveHit[];
  slots: GrooveSlot[];
}

function nearestGrooveBeat(beats: readonly number[], target: number): number | null {
  if (beats.length === 0) return null;
  const insertion = upperBound(beats, target);
  const before = insertion > 0 ? beats[insertion - 1] : undefined;
  const after = insertion < beats.length ? beats[insertion] : undefined;
  if (before === undefined) return after ?? null;
  if (after === undefined) return before;
  return Math.abs(target - before) <= Math.abs(after - target) ? before : after;
}

function buildGrooveEdges(start: number, end: number, beats: readonly number[], meter: number): number[] {
  const span = end - start;
  const meanBeat = span / meter;
  const beatAnchors = Array.from({ length: meter + 1 }, (_, index) => start + meanBeat * index);
  beatAnchors[meter] = end;

  // Snap integer beats to nearby measured onsets while keeping the bar's
  // endpoints fixed. This preserves rubato and unequal beat spacing.
  const tolerance = Math.max(0.025, Math.min(0.18, meanBeat * 0.42));
  for (let beat = 1; beat < meter; beat += 1) {
    const target = beatAnchors[beat];
    const measured = nearestGrooveBeat(beats, target);
    const minimum = beatAnchors[beat - 1] + meanBeat * 0.24;
    const maximum = end - meanBeat * (meter - beat) * 0.24;
    if (measured !== null && measured >= minimum && measured <= maximum && Math.abs(measured - target) <= tolerance) {
      beatAnchors[beat] = measured;
    }
  }

  const edges = new Array<number>(meter * 2 + 1);
  for (let slot = 0; slot <= meter * 2; slot += 1) {
    if (slot % 2 === 0) {
      edges[slot] = beatAnchors[slot / 2];
    } else {
      const beat = Math.floor(slot / 2);
      edges[slot] = (beatAnchors[beat] + beatAnchors[beat + 1]) * 0.5;
    }
  }
  edges[0] = start;
  edges[edges.length - 1] = end;
  return edges;
}

/** Follow measured downbeats even when the beat tracker missed a beat
 * earlier in the song. Discard half-bar markers and subdivide missing bars. */
function measureGrid(scene: Pick<StageScene, 'beats' | 'downbeats' | 'bars' | 'duration' | 'meter' | 'bpm'>) {
  const { duration, meter } = scene;
  const beats = scene.beats;
  const span = (medianBeatInterval(beats) ?? 60 / Math.max(40, scene.bpm || 120)) * meter;
  const markers = [...new Set(scene.downbeats.filter(t => t >= 0 && t <= duration))].sort((a, b) => a - b);
  if (markers.length < 2 && scene.bars.length) {
    return scene.bars.map(b => ({ start: b.startTime, end: b.endTime }));
  }
  const anchors = [markers[0] ?? beats[0] ?? 0];
  for (const t of markers.slice(1)) {
    const previous = anchors.at(-1)!;
    if (t - previous < span * 0.69) continue;
    const steps = Math.max(1, Math.round((t - previous) / span));
    for (let i = 1; i < steps; i++) {
      const predicted = previous + (t - previous) * i / steps;
      const closest = nearestGrooveBeat(beats, predicted);
      anchors.push(closest !== null && Math.abs(closest - predicted) < span * 0.13 ? closest : predicted);
    }
    anchors.push(t);
  }
  for (let t = anchors.at(-1)! + span; t < duration - span * 0.24; t += span) anchors.push(t);
  if (anchors[0] > 0.05) anchors.unshift(0);
  if (anchors.at(-1)! < duration) anchors.push(duration);
  return anchors.slice(0, -1).map((start, i) => ({ start, end: anchors[i + 1] }));
}

/** Build a measured eighth-note drum matrix from the scene's real drum hits. */
export function buildGrooveBars(scene: StageScene, bounds = measureGrid(scene)): GrooveBar[] {
  const { duration, meter } = scene;
  if (!(duration > 0) || !scene.activeLanes.includes('drums')) return [];
  const beatTimes = scene.beats;
  const bars: GrooveBar[] = [];
  for (const bound of bounds) {
    const previous = bars[bars.length - 1];
    if (previous && bound.start < previous.end - 0.02) continue;
    const start = previous ? Math.max(bound.start, previous.end) : bound.start;
    if (bound.end <= start) continue;
    const edges = buildGrooveEdges(start, bound.end, beatTimes, meter);
    const slots = Array.from({ length: meter * 2 }, (): GrooveSlot => ({
      kick: false,
      snare: false,
      hiHat: false,
      accent: false,
    }));
    bars.push({ start, end: bound.end, edges, hits: [], slots });
  }

  const rawHits = scene.drumHits
    .filter((hit) => Number.isFinite(hit.time) && hit.time >= 0 && hit.time <= duration)
    .map((hit) => ({
      time: hit.time,
      kind: hit.lane === 'kick' ? 'kick' as const
        : hit.lane === 'snare' ? 'snare' as const
          : hit.lane === 'hi_hat' ? 'hi_hat' as const : null,
    }))
    .filter((hit): hit is { time: number; kind: 'kick' | 'snare' | 'hi_hat' } => hit.kind !== null)
    .sort((a, b) => a.time - b.time);
  if (bars.length === 0 || rawHits.length === 0) return [];

  const starts = bars.map(b => b.start);
  for (const hit of rawHits) {
    const i = upperBound(starts, hit.time) - 1;
    const next = bars[i + 1];
    // Musicians can anticipate a beat. Classify against the nearest grid
    // edge within tolerance, but draw the original unrounded attack.
    const early = next && next.start - hit.time <= Math.min(0.085, (next.end - next.start) / meter * 0.14);
    const bar = early ? next : bars[i];
    if (!bar || hit.time >= bar.end) continue;
    const allowance = Math.min(0.085, (bar.end - bar.start) / meter * 0.14);
    const slot = clamp(upperBound(bar.edges, hit.time + allowance) - 1, 0, bar.slots.length - 1);
    bar.hits.push({ time: hit.time, kind: hit.kind, slot, accent: null });
  }

  const backbeatSlots = meter === 4
    ? new Set([2, 6])
    : meter === 3
      ? new Set([4])
      : new Set(meter % 2 === 0 ? [2, 2 * Math.min(3, meter - 1)] : [2 * (meter - 1)]);
  const fillTailStart = Math.max(0, meter * 2 - Math.min(4, meter * 2));
  const fillCueTimes = scene.arrangementCues
    .filter((cue) => cue.label === 'Drum Fill' && Number.isFinite(cue.time))
    .map((cue) => cue.time);
  const fillBars = bars.map((bar, index) => {
    const barHits = bar.hits;
    const tailHits = barHits.filter((hit) => hit.slot >= fillTailStart);
    const earlyHits = barHits.filter((hit) => hit.slot < fillTailStart);
    const cueTime = fillCueTimes.find((time) => time >= bar.start - 0.12 && time < bar.end);
    if (cueTime !== undefined) return cueTime;

    const neighbors = bars
      .filter((_, neighborIndex) => Math.abs(neighborIndex - index) >= 1 && Math.abs(neighborIndex - index) <= 2)
      .map((neighbor) => ({
        total: neighbor.hits.length,
        tail: neighbor.hits.filter((hit) => hit.slot >= fillTailStart).length,
      }));
    const typicalTotal = percentile(neighbors.map(n => n.total), 0.5);
    const typicalTail = percentile(neighbors.map(n => n.tail), 0.5);
    const denseLateCluster = tailHits.length >= 4
      && tailHits.length >= earlyHits.length * 1.35
      && tailHits.length >= typicalTail * 1.4 + 1
      && barHits.length >= typicalTotal + 3;
    return denseLateCluster ? bar.start : undefined;
  });

  const repeatsInNeighborBars = (barIndex: number, kind: GrooveHit['kind'], slot: number): boolean => {
    let support = 0;
    for (let index = Math.max(0, barIndex - 1); index <= Math.min(bars.length - 1, barIndex + 1); index += 1) {
      if (bars[index].hits.some((hit) => hit.kind === kind && hit.slot === slot)) support += 1;
    }
    return support >= 2;
  };

  for (let barIndex = 0; barIndex < bars.length; barIndex += 1) {
    const bar = bars[barIndex];
    const fill = fillBars[barIndex];
    for (const hit of bar.hits) {
      const aligned = Math.abs(hit.time - bar.edges[hit.slot]) < (bar.end - bar.start) / meter * 0.17;
      const isFillHit = fill !== undefined && hit.slot >= fillTailStart && hit.time + 0.12 >= fill;
      if (isFillHit) {
        hit.accent = 'fill';
      } else if (aligned && hit.kind === 'kick' && hit.slot === 0
        && repeatsInNeighborBars(barIndex, hit.kind, hit.slot)) {
        hit.accent = 'downbeat';
      } else if (aligned && hit.kind === 'snare' && backbeatSlots.has(hit.slot)
        && repeatsInNeighborBars(barIndex, hit.kind, hit.slot)) {
        hit.accent = 'backbeat';
      } else if (aligned && (hit.kind === 'kick' || hit.kind === 'snare') && hit.slot % 2 === 1
        && repeatsInNeighborBars(barIndex, hit.kind, hit.slot)
        && !bar.hits.some(other => other.kind === hit.kind && other.slot === hit.slot - 1)) {
        hit.accent = 'syncopation';
      }

      const slot = bar.slots[hit.slot];
      if (hit.kind === 'kick') slot.kick = true;
      else if (hit.kind === 'snare') slot.snare = true;
      else slot.hiHat = true;
      if (hit.accent !== null) slot.accent = true;
    }
  }

  return bars;
}

/** Return the active groove bar and eighth-note slot at `time` seconds. */
export function grooveAt(bars: readonly GrooveBar[], time: number): { bar: GrooveBar; slot: number } | null {
  if (!Number.isFinite(time) || bars.length === 0) return null;
  let low = 0;
  let high = bars.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (bars[middle].start <= time) low = middle + 1;
    else high = middle;
  }
  const index = low - 1;
  if (index < 0) return null;
  const bar = bars[index];
  const isLastEndpoint = index === bars.length - 1 && time === bar.end;
  if (time < bar.start || (time >= bar.end && !isLastEndpoint) || bar.slots.length === 0) return null;
  const slot = Math.max(0, Math.min(bar.slots.length - 1, upperBound(bar.edges, time) - 1));
  return { bar, slot };
}
