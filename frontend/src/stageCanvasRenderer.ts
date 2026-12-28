import { applyStageStyle, evaluateStageFrame, sampleEnvelopeAt } from './stageScene.ts';
import type {
  StageChordSegment,
  StageFrameState,
  StageInstrumentTag,
  StageMelodyPhrase,
  StageParticleKind,
  StageRhythmLaneKey,
  StageRhythmNote,
  StageScene,
  StageStyleId,
  StageStyleProfile,
  StageTrackWave,
  StageVisualMode,
  StageVoice,
  VoiceNote,
} from './stageScene.ts';

export interface PrebakedRoomAssets {
  wash: HTMLCanvasElement | OffscreenCanvas | ImageBitmap;
  vignette: HTMLCanvasElement | OffscreenCanvas | ImageBitmap;
  sheen: HTMLCanvasElement | OffscreenCanvas | ImageBitmap | null;
  record: HTMLCanvasElement | OffscreenCanvas | ImageBitmap | null;
  exposure: { scrimAlpha: number; vinylAlpha: number; labelDim: number; labelGain: number };
}

export interface StageRenderOptions {
  mode?: StageVisualMode;
  artwork?: HTMLImageElement | ImageBitmap;
  prebakedRoom?: PrebakedRoomAssets;
  displayTime?: number;
  style?: StageStyleId;
  showTitleWatermark?: boolean;
  activeLanes?: StageRhythmLaneKey[];
  activeAudioStems?: string[];
  showcaseDrop?: number;
  deconstructBanner?: string;
  deconstructFullMix?: boolean;
  deconstructElapsed?: number;
  handoffPhase?: number;
  handoffVisibility?: number;
}

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  return Math.min(max, Math.max(min, value));
}

function hexToRgbTuple(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  const full = clean.length === 3
    ? clean.split('').map((c) => c + c).join('')
    : clean;
  const num = Number.parseInt(full, 16);
  if (!Number.isFinite(num)) return [255, 255, 255];
  return [(num >> 16) & 255, (num >> 8) & 255, num & 255];
}

function mixHexToWhiteRgba(hex: string, whiteMix: number, alpha: number): string {
  const [r0, g0, b0] = hexToRgbTuple(hex);
  const w = clamp(whiteMix, 0, 1);
  const r = Math.round(r0 + (255 - r0) * w);
  const g = Math.round(g0 + (255 - g0) * w);
  const b = Math.round(b0 + (255 - b0) * w);
  return `rgba(${r}, ${g}, ${b}, ${clamp(alpha, 0, 1).toFixed(3)})`;
}

function hexToRgba(hex: string, alpha: number): string {
  const [r, g, b] = hexToRgbTuple(hex);
  return `rgba(${r}, ${g}, ${b}, ${clamp(alpha, 0, 1).toFixed(3)})`;
}

function pseudoRandom(seed: number): number {
  const x = Math.sin(seed * 12.9898 + 78.233) * 43758.5453;
  return x - Math.floor(x);
}

function upperBoundTimes(sorted: readonly { time: number }[], time: number): number {
  let lo = 0;
  let hi = sorted.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (sorted[mid].time <= time) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function getTrackByRole(tracks: readonly StageTrackWave[], roles: readonly string[]): StageTrackWave | undefined {
  for (const role of roles) {
    const found = tracks.find((t) => t.instrument === role);
    if (found) return found;
  }
  return undefined;
}

function drawPureVoidBackground(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  focalX: number,
  focalY: number,
  style: StageStyleProfile,
  frame: StageFrameState,
): void {
  const bg = ctx.createLinearGradient(0, 0, 0, height);
  bg.addColorStop(0, style.voidTop);
  bg.addColorStop(0.52, style.voidMid);
  bg.addColorStop(1, style.voidBottom);
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, width, height);

  // Keep ~90% pitch-dark negative space in calm sections; bloom deeply in chorus
  const ambientAlpha = clamp(
    (Math.pow(frame.energy, 1.85) * 0.28
      + frame.kickImpulse * 0.09 * frame.energy * style.punchGain
      + frame.dropShockwave * 0.24)
      * style.bloomIntensity,
    0.025,
    0.46,
  );

  ctx.save();
  ctx.globalCompositeOperation = 'lighter';

  const radiusPrimary = Math.max(width, height) * (0.28 + 0.26 * frame.energy);
  const g1 = ctx.createRadialGradient(focalX, focalY, 8, focalX, focalY, radiusPrimary);
  g1.addColorStop(0, hexToRgba(frame.primaryColors[0], ambientAlpha));
  g1.addColorStop(0.45, hexToRgba(frame.primaryColors[1], ambientAlpha * 0.38));
  g1.addColorStop(1, 'rgba(0, 0, 0, 0)');
  ctx.fillStyle = g1;
  ctx.fillRect(0, 0, width, height);

  if (frame.buildupCharge > 0) {
    const chargeR = Math.min(width, height) * (0.36 - 0.14 * frame.buildupCharge);
    const cg = ctx.createRadialGradient(focalX, focalY, 4, focalX, focalY, chargeR);
    cg.addColorStop(0, hexToRgba(style.chargeColor, 0.22 * frame.buildupCharge));
    cg.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = cg;
    ctx.fillRect(0, 0, width, height);
  }

  ctx.restore();
}

function drawMinimalistWatermark(
  ctx: CanvasRenderingContext2D,
  scene: StageScene,
  frame: StageFrameState,
  width: number,
  height: number,
): void {
  const fontSans = "'Inter', 'Segoe UI', system-ui, sans-serif";
  const padX = Math.round(width * 0.034);
  const y = height - Math.round(height * 0.044);

  ctx.save();
  const dotGlow = 0.22 + 0.32 * frame.kickImpulse + 0.18 * frame.energy;
  ctx.beginPath();
  ctx.arc(padX + 4, y - 5, 3.2, 0, Math.PI * 2);
  ctx.fillStyle = hexToRgba(scene.style.accentColor, dotGlow);
  ctx.fill();

  const title = scene.title.length > 56 ? `${scene.title.slice(0, 54)}…` : scene.title;
  ctx.font = `500 ${Math.round(height * 0.0175)}px ${fontSans}`;
  ctx.fillStyle = 'rgba(238, 244, 252, 0.26)';
  ctx.textBaseline = 'alphabetic';
  ctx.fillText(title, padX + 16, y);
  ctx.restore();
}

function drawStyleParticle(
  ctx: CanvasRenderingContext2D,
  kind: StageParticleKind,
  x: number,
  y: number,
  vx: number,
  vy: number,
  radius: number,
  color: string,
  alpha: number,
): void {
  if (alpha <= 0.01 || radius <= 0.15) return;
  if (kind === 'shards') {
    const angle = Math.atan2(vy, vx);
    const len = radius * 3.2;
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(angle);
    ctx.beginPath();
    ctx.moveTo(len, 0);
    ctx.lineTo(-len * 0.4, radius * 0.85);
    ctx.lineTo(-len * 0.7, 0);
    ctx.lineTo(-len * 0.4, -radius * 0.85);
    ctx.closePath();
    ctx.fillStyle = hexToRgba(color, alpha);
    ctx.fill();
    ctx.restore();
    return;
  }

  if (kind === 'sparks') {
    const speedNorm = Math.hypot(vx, vy) || 1;
    const tail = radius * 3.4;
    ctx.strokeStyle = hexToRgba(color, alpha);
    ctx.lineWidth = Math.max(1.1, radius * 1.15);
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x - (vx / speedNorm) * tail, y - (vy / speedNorm) * tail);
    ctx.stroke();
    return;
  }

  // 'fireflies' and 'droplets': soft bokeh glow orb + bright pinpoint
  const halo = ctx.createRadialGradient(x, y, 0, x, y, radius * (kind === 'fireflies' ? 3.2 : 2.3));
  halo.addColorStop(0, hexToRgba('#ffffff', alpha * 0.85));
  halo.addColorStop(0.35, hexToRgba(color, alpha * 0.7));
  halo.addColorStop(1, 'rgba(0, 0, 0, 0)');
  ctx.fillStyle = halo;
  ctx.beginPath();
  ctx.arc(x, y, radius * (kind === 'fireflies' ? 3.2 : 2.3), 0, Math.PI * 2);
  ctx.fill();
}

function drawDropShockwaves(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  maxRadius: number,
  style: StageStyleProfile,
  frame: StageFrameState,
): void {
  if (frame.dropShockwave <= 0) return;
  const progress = 1 - frame.dropShockwave;
  const eased = 1 - Math.pow(1 - progress, 2.5);
  const rOuter = 24 + eased * maxRadius;
  const rInner = Math.max(12, rOuter * 0.68);

  ctx.save();
  ctx.globalCompositeOperation = 'lighter';

  ctx.beginPath();
  ctx.arc(cx, cy, rOuter, 0, Math.PI * 2);
  ctx.strokeStyle = hexToRgba(style.accentColor, frame.dropShockwave * 0.78);
  ctx.lineWidth = 2 + 8 * frame.dropShockwave;
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(cx, cy, rInner, 0, Math.PI * 2);
  ctx.strokeStyle = hexToRgba(frame.primaryColors[0], frame.dropShockwave * 0.58);
  ctx.lineWidth = 1.4 + 4.5 * frame.dropShockwave;
  ctx.stroke();

  ctx.restore();
}

/**
 * MODE A: CENTRAL STAR CORE ('core')
 * Single dead-center focal anchor. Zero eye movement.
 * - Upcoming Kick/Snare rings converge inward (look-ahead anticipation)
 * - Bass fills the inner liquid plasma sphere
 * - Vocals & Guitar/Synths sculpt C-infinity seamless bilateral aurora wings
 * - Calm = compact intimate ember in 90% black void; Build-up = inward implosion;
 *   Chorus = huge solar corona explosion + radial physics particles.
 */
function renderCentralCoreHero(
  ctx: CanvasRenderingContext2D,
  scene: StageScene,
  frame: StageFrameState,
  width: number,
  height: number,
): void {
  const style = scene.style;
  const cx = width * 0.5;
  const cy = height * 0.5;
  const minDim = Math.min(width, height);

  drawPureVoidBackground(ctx, width, height, cx, cy, style, frame);

  const vocalTrack = getTrackByRole(scene.tracks, ['vocals']);
  const bassTrack = getTrackByRole(scene.tracks, ['bass']);
  const harmonicTrack = getTrackByRole(scene.tracks, ['guitar', 'piano', 'other']);
  const drumTrack = getTrackByRole(scene.tracks, ['drums']);

  const bassLevel = clamp(frame.stemLevels.bass ?? 0, 0, 1.15);
  const vocalLevel = clamp(frame.stemLevels.vocals ?? 0, 0, 1.15);
  const harmonicLevel = clamp(
    Math.max(frame.stemLevels.guitar ?? 0, frame.stemLevels.piano ?? 0, frame.stemLevels.other ?? 0),
    0,
    1.15,
  );

  // Core radius breathes with section energy, implodes during build-up, and rebounds on kicks
  const energyScale = 0.68 + 0.58 * Math.pow(frame.energy, 1.25);
  const implosion = 1 - 0.19 * frame.buildupCharge;
  const kickPunch = 1 + frame.kickImpulse * style.punchGain * (0.11 + 0.22 * frame.energy);
  const dropBoost = 1 + frame.dropShockwave * 0.22;
  const coreRim = minDim * 0.108 * energyScale * implosion * kickPunch * dropBoost;

  // 1) Look-ahead converging transient rings (eyes lead ears!)
  const lookAheadSec = clamp(1.35 / frame.pixelsPerSecondFactor, 0.52, 1.45);
  const startHitIdx = upperBoundTimes(scene.drumHits, frame.time - 0.005);
  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  for (let i = startHitIdx; i < scene.drumHits.length; i += 1) {
    const hit = scene.drumHits[i];
    const dt = hit.time - frame.time;
    if (dt > lookAheadSec) break;
    if (hit.lane !== 'kick' && hit.lane !== 'snare') continue;

    const u = clamp(dt / lookAheadSec, 0, 1);
    const ringR = coreRim + Math.pow(u, 0.86) * (minDim * 0.34);
    const fadeIn = clamp((1 - u) * 1.35, 0, 1);
    const col = hit.lane === 'kick' ? style.drumColors.kick : style.drumColors.snare;
    ctx.beginPath();
    ctx.arc(cx, cy, ringR, 0, Math.PI * 2);
    ctx.strokeStyle = hexToRgba(col, fadeIn * (hit.lane === 'kick' ? 0.30 : 0.20) * (0.55 + 0.45 * frame.energy));
    ctx.lineWidth = hit.lane === 'kick' ? 1.8 : 1.1;
    ctx.stroke();
  }
  ctx.restore();

  // 2) Build-up inward implosion motes spiraling into the core
  if (frame.buildupCharge > 0.02) {
    const count = 34;
    ctx.save();
    ctx.globalCompositeOperation = 'lighter';
    for (let i = 0; i < count; i += 1) {
      const seed = i * 19.31;
      const cycle = (frame.time * (1.1 + 0.9 * frame.buildupCharge) + pseudoRandom(seed)) % 1;
      const dist = coreRim + (1 - cycle) * minDim * 0.28;
      const angle = pseudoRandom(seed + 4.7) * Math.PI * 2 + frame.time * 1.4 + (1 - cycle) * 1.8;
      const px = cx + Math.cos(angle) * dist;
      const py = cy + Math.sin(angle) * dist;
      drawStyleParticle(
        ctx,
        style.particleKind,
        px,
        py,
        -Math.cos(angle),
        -Math.sin(angle),
        (1.4 + 2.2 * cycle) * frame.buildupCharge,
        style.chargeColor,
        0.75 * frame.buildupCharge * Math.sin(cycle * Math.PI),
      );
    }
    ctx.restore();
  }

  // 3) Seamless bilateral polar corona layers (Harmonic outer crown + Vocal silk wings)
  const samples = 192;
  const maxWingSpan = minDim * (0.045 + 0.265 * Math.pow(frame.energy, 1.35));
  const spinPhase = frame.time * (0.45 + 1.35 * frame.energy) * style.motionSpeedScale;

  const drawPolarCoronaLayer = (
    track: StageTrackWave | undefined,
    fallbackColor: string,
    wingScale: number,
    historySpanSec: number,
    harmonicFreqA: number,
    harmonicFreqB: number,
    fillAlpha: number,
    strokeAlpha: number,
  ) => {
    if (!track) return;
    const color = track.color || fallbackColor;
    ctx.save();
    ctx.globalCompositeOperation = 'lighter';
    ctx.beginPath();
    for (let i = 0; i <= samples; i += 1) {
      const theta = (i / samples) * Math.PI * 2;
      // m in [0, 1] is bilaterally symmetric AND C-infinity smooth at top (theta=0, 2pi) and bottom (theta=pi)
      const m = 0.5 - 0.5 * Math.cos(theta);
      const envVal = sampleEnvelopeAt(track.smoothEnvelope, track.sampleRateHz, frame.time - m * historySpanSec);
      const wave = 0.72
        + 0.18 * Math.cos(harmonicFreqA * theta + spinPhase)
        + 0.10 * Math.cos(harmonicFreqB * theta - spinPhase * 1.3);
      const amp = Math.pow(clamp(envVal, 0, 1.15), 0.9) * maxWingSpan * wingScale * wave;
      const r = coreRim + Math.max(1.5, amp);
      const angle = theta - Math.PI * 0.5;
      const x = cx + Math.cos(angle) * r;
      const y = cy + Math.sin(angle) * r;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.closePath();

    const grad = ctx.createRadialGradient(cx, cy, coreRim * 0.85, cx, cy, coreRim + maxWingSpan * wingScale + 12);
    grad.addColorStop(0, hexToRgba(color, fillAlpha * 0.08));
    grad.addColorStop(0.58, hexToRgba(color, fillAlpha * 0.72));
    grad.addColorStop(1, hexToRgba(color, Math.min(0.65, fillAlpha * 0.95)));
    ctx.fillStyle = grad;
    ctx.shadowColor = color;
    ctx.shadowBlur = (10 + 18 * frame.energy) * style.bloomIntensity;
    ctx.fill();

    ctx.lineWidth = 1.6 + 1.8 * frame.energy;
    ctx.strokeStyle = hexToRgba('#ffffff', strokeAlpha);
    ctx.stroke();
    ctx.restore();
  };

  drawPolarCoronaLayer(harmonicTrack, style.accentColor, 1.10, 0.75, 4, 7, 0.16 + 0.22 * harmonicLevel, 0.45 + 0.35 * harmonicLevel);
  drawPolarCoronaLayer(vocalTrack, style.stemColors.vocals, 0.90, 0.52, 3, 5, 0.18 + 0.26 * vocalLevel, 0.62 + 0.32 * vocalLevel);
  if (!vocalTrack && !harmonicTrack && drumTrack) {
    drawPolarCoronaLayer(drumTrack, style.stemColors.drums, 0.95, 0.45, 4, 8, 0.34, 0.7);
  }

  // 4) Inner Core Eclipse & Bass Liquid Magma Sphere
  ctx.save();
  ctx.beginPath();
  ctx.arc(cx, cy, coreRim, 0, Math.PI * 2);
  ctx.fillStyle = style.voidTop;
  ctx.fill();

  if (bassTrack || bassLevel > 0.02) {
    const bassColor = bassTrack?.color ?? style.stemColors.bass;
    const bassAlpha = clamp(Math.pow(bassLevel, 0.85) * 0.88, 0.03, 0.92);
    const innerGrad = ctx.createRadialGradient(
      cx,
      cy,
      coreRim * 0.04,
      cx,
      cy,
      coreRim * (0.48 + 0.52 * clamp(bassLevel, 0, 1)),
    );
    innerGrad.addColorStop(0, hexToRgba('#ffffff', bassAlpha * 0.65));
    innerGrad.addColorStop(0.45, hexToRgba(bassColor, bassAlpha));
    innerGrad.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.globalCompositeOperation = 'lighter';
    ctx.fillStyle = innerGrad;
    ctx.beginPath();
    ctx.arc(cx, cy, coreRim * 0.98, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();

  // Crisp glowing core rim + Hi-hat orbital diamond dust
  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  ctx.shadowColor = frame.primaryColors[0];
  ctx.shadowBlur = (12 + 24 * frame.energy + 18 * frame.kickImpulse) * style.bloomIntensity;
  ctx.beginPath();
  ctx.arc(cx, cy, coreRim, 0, Math.PI * 2);
  ctx.strokeStyle = frame.kickImpulse > 0.35
    ? '#ffffff'
    : hexToRgba(frame.primaryColors[0], 0.58 + 0.4 * frame.energy);
  ctx.lineWidth = 2.0 + 2.6 * frame.energy + 2.5 * frame.kickImpulse * style.punchGain;
  ctx.stroke();

  // Hi-hat starlight ring
  const orbitR = Math.max(4, coreRim * 1.12 + 6);
  const starCount = 24;
  const hhBright = 0.08 + 0.72 * frame.hihatImpulse + 0.16 * frame.energy;
  for (let s = 0; s < starCount; s += 1) {
    const a = (s / starCount) * Math.PI * 2 + frame.time * 0.28 * style.motionSpeedScale;
    const twinkle = 0.35 + 0.65 * (0.5 + 0.5 * Math.sin(s * 3.7 + frame.time * 9));
    const rDot = Math.max(0.4, (1.1 + 2.2 * frame.hihatImpulse) * twinkle);
    ctx.beginPath();
    ctx.arc(cx + Math.cos(a) * orbitR, cy + Math.sin(a) * orbitR, rDot, 0, Math.PI * 2);
    ctx.fillStyle = hexToRgba(style.drumColors.hi_hat, hhBright * twinkle);
    ctx.fill();
  }
  ctx.restore();

  // 5) Deterministic outward physics particle bursts on Kick / Snare impact
  const particleWindow = style.particleKind === 'fireflies' ? 1.15 : 0.68;
  const pStartIdx = upperBoundTimes(scene.drumHits, frame.time - particleWindow);
  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  for (let idx = pStartIdx; idx < scene.drumHits.length; idx += 1) {
    const hit = scene.drumHits[idx];
    const dt = frame.time - hit.time;
    if (dt < 0) break;
    if (hit.lane !== 'kick' && hit.lane !== 'snare') continue;

    const life = 1 - dt / particleWindow;
    const count = Math.round((hit.lane === 'snare' ? 6 : 4) + 16 * Math.pow(frame.energy, 1.35));
    const col = hit.lane === 'kick' ? style.drumColors.kick : style.drumColors.snare;

    for (let p = 0; p < count; p += 1) {
      const seed = idx * 41.3 + p * 17.9;
      // Bilateral mirror pairs so bursts preserve iconic centered balance
      const baseAngle = pseudoRandom(seed) * Math.PI;
      const side = p % 2 === 0 ? 1 : -1;
      const angle = -Math.PI * 0.5 + side * baseAngle;
      const speed = (95 + 290 * pseudoRandom(seed + 2.3)) * (0.55 + 0.85 * frame.energy) * style.motionSpeedScale;
      const drag = dt * (1 - 0.34 * (dt / particleWindow));
      const floatY = style.particleKind === 'fireflies' ? -38 * dt : 0;
      const dist = coreRim + speed * drag;
      const px = cx + Math.cos(angle) * dist;
      const py = cy + Math.sin(angle) * dist + floatY;
      const rad = (1.3 + 2.6 * pseudoRandom(seed + 5.1)) * Math.pow(life, 0.75);
      drawStyleParticle(
        ctx,
        style.particleKind,
        px,
        py,
        Math.cos(angle) * speed,
        Math.sin(angle) * speed,
        rad,
        p % 4 === 0 ? '#ffffff' : col,
        life * (0.45 + 0.5 * frame.energy),
      );
    }
  }
  ctx.restore();

  drawDropShockwaves(ctx, cx, cy, Math.hypot(width, height) * 0.52, style, frame);
}

/**
 * MODE B: FRAMELESS INTERWOVEN LIGHT RIBBONS ('ribbons')
 * Zero boxes, zero cards, zero lane dividers.
 * - All 4 stems braid gracefully through one unified central horizontal stream
 * - Single feathered "Now Filament" at x = 34% width
 * - Right side = translucent sculpted look-ahead tidal wave rushing in
 * - Left side = additive incandescent neon trail fading into pure black void.
 */
function renderFlowingRibbonsHero(
  ctx: CanvasRenderingContext2D,
  scene: StageScene,
  frame: StageFrameState,
  width: number,
  height: number,
): void {
  const style = scene.style;
  const nowRatio = 0.34;
  const nowX = width * nowRatio;
  const cy = height * 0.5;

  drawPureVoidBackground(ctx, width, height, nowX, cy, style, frame);

  const punchScale = 1 + frame.kickImpulse * style.punchGain * (0.004 + 0.018 * Math.pow(frame.energy, 1.3));
  ctx.save();
  ctx.translate(nowX, cy);
  ctx.scale(punchScale, punchScale);
  ctx.translate(-nowX, -cy);

  const tLeft = frame.time - frame.windowSeconds * nowRatio;
  const tRight = frame.time + frame.windowSeconds * (1 - nowRatio);

  // Subtle horizontal edge taper so ribbons emerge from and dissolve into pure black
  const edgeFade = (u: number): number => {
    const left = clamp(u / 0.07, 0, 1);
    const right = clamp((1 - u) / 0.08, 0, 1);
    return left * right;
  };

  // Braid parameters: slender intimate threads in calm verse (~12% height), huge braided aurora in chorus (~68% height)
  const braidSpread = height * (0.012 + 0.072 * Math.pow(frame.energy, 1.25)) * (1 - 0.35 * frame.buildupCharge);
  const maxHalfH = height * (0.036 + 0.165 * Math.pow(frame.energy, 1.3));
  const samples = 220;

  const trackCount = Math.max(1, scene.tracks.length);
  const trackPaths = scene.tracks.map((track, idx) => {
    const xs = new Float32Array(samples);
    const topY = new Float32Array(samples);
    const botY = new Float32Array(samples);
    const phaseBase = (idx / trackCount) * Math.PI * 2;
    const weight = track.instrument === 'vocals' ? 1.12 : track.instrument === 'drums' ? 0.78 : 0.96;

    for (let i = 0; i < samples; i += 1) {
      const u = i / (samples - 1);
      const t = tLeft + u * (tRight - tLeft);
      const taper = edgeFade(u);
      const env = sampleEnvelopeAt(track.smoothEnvelope, track.sampleRateHz, t);
      const weave = Math.sin(t * (0.85 + idx * 0.19) + phaseBase) * braidSpread * (0.35 + 0.65 * env);
      const half = Math.max(0.5, Math.pow(clamp(env, 0, 1.15), 0.9) * maxHalfH * weight * taper);
      xs[i] = u * width;
      topY[i] = cy + weave - half;
      botY[i] = cy + weave + half;
    }

    const nowEnv = clamp(sampleEnvelopeAt(track.smoothEnvelope, track.sampleRateHz, frame.time), 0, 1.15);
    const nowWeave = Math.sin(frame.time * (0.85 + idx * 0.19) + phaseBase) * braidSpread * (0.35 + 0.65 * nowEnv);
    return { track, xs, topY, botY, nowEnv, nowY: cy + nowWeave };
  });

  const traceRibbon = (p: typeof trackPaths[number]) => {
    ctx.beginPath();
    ctx.moveTo(p.xs[0], (p.topY[0] + p.botY[0]) * 0.5);
    for (let i = 0; i < samples; i += 1) ctx.lineTo(p.xs[i], p.topY[i]);
    for (let i = samples - 1; i >= 0; i -= 1) ctx.lineTo(p.xs[i], p.botY[i]);
    ctx.closePath();
  };

  // 1) Look-ahead future ribbons (right of Now Filament): sleek translucent glass preview
  ctx.save();
  ctx.beginPath();
  ctx.rect(nowX, 0, width - nowX, height);
  ctx.clip();
  for (const p of trackPaths) {
    traceRibbon(p);
    ctx.fillStyle = hexToRgba(p.track.color, 0.15 + 0.12 * frame.energy);
    ctx.fill();
    ctx.strokeStyle = hexToRgba(p.track.color, 0.34 + 0.18 * frame.energy);
    ctx.lineWidth = 1.15;
    ctx.stroke();
  }

  // Approaching Kick & Snare light pearls gliding along the central stream toward nowX
  const hitStart = upperBoundTimes(scene.drumHits, frame.time - 0.01);
  ctx.globalCompositeOperation = 'lighter';
  for (let i = hitStart; i < scene.drumHits.length; i += 1) {
    const hit = scene.drumHits[i];
    if (hit.time > tRight) break;
    if (hit.lane !== 'kick' && hit.lane !== 'snare') continue;
    const x = ((hit.time - tLeft) / (tRight - tLeft)) * width;
    if (x < nowX) continue;
    const u = clamp((x - nowX) / Math.max(1, width - nowX), 0, 1);
    const alpha = (1 - Math.pow(u, 0.85)) * (hit.lane === 'kick' ? 0.65 : 0.45);
    const r = Math.max(1, hit.lane === 'kick' ? 4.5 + 3 * frame.energy : 3.2 + 2 * frame.energy);
    const col = hit.lane === 'kick' ? style.drumColors.kick : style.drumColors.snare;
    const glow = ctx.createRadialGradient(x, cy, 0, x, cy, r * 2.8);
    glow.addColorStop(0, hexToRgba('#ffffff', alpha));
    glow.addColorStop(0.4, hexToRgba(col, alpha * 0.8));
    glow.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = glow;
    ctx.beginPath();
    ctx.arc(x, cy, r * 2.8, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();

  // 2) Active & past ribbons (left of Now Filament): additive neon fusion
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, nowX, height);
  ctx.clip();
  ctx.globalCompositeOperation = 'lighter';

  for (const p of trackPaths) {
    const grad = ctx.createLinearGradient(0, cy - maxHalfH, 0, cy + maxHalfH);
    grad.addColorStop(0, hexToRgba(p.track.color, 0.16));
    grad.addColorStop(0.5, hexToRgba(p.track.color, 0.36 + 0.16 * frame.energy));
    grad.addColorStop(1, hexToRgba(p.track.color, 0.16));

    ctx.shadowColor = p.track.color;
    ctx.shadowBlur = (10 + 16 * frame.energy) * style.bloomIntensity;
    traceRibbon(p);
    ctx.fillStyle = grad;
    ctx.fill();

    ctx.shadowBlur = 0;
    ctx.strokeStyle = hexToRgba(p.track.color, 0.72 + 0.22 * frame.energy);
    ctx.lineWidth = 1.35;
    ctx.stroke();

    // Fine incandescent spine thread
    ctx.beginPath();
    for (let i = 0; i < samples; i += 1) {
      if (p.xs[i] > nowX + 3) break;
      const midY = (p.topY[i] + p.botY[i]) * 0.5;
      if (i === 0) ctx.moveTo(p.xs[i], midY);
      else ctx.lineTo(p.xs[i], midY);
    }
    ctx.strokeStyle = hexToRgba('#ffffff', 0.22 + 0.28 * frame.energy);
    ctx.lineWidth = 1.05;
    ctx.stroke();
  }
  ctx.restore();

  // 3) Single Focal Anchor: Feathered vertical "Now Filament" + contact jewels + particles
  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  const beamHalfH = height * (0.24 + 0.23 * frame.energy + 0.08 * frame.kickImpulse);
  const beamGrad = ctx.createLinearGradient(nowX, cy - beamHalfH, nowX, cy + beamHalfH);
  const beamCol = frame.buildupCharge > 0 ? style.chargeColor : frame.primaryColors[0];
  beamGrad.addColorStop(0, 'rgba(0, 0, 0, 0)');
  beamGrad.addColorStop(0.32, hexToRgba(beamCol, 0.32 + 0.3 * frame.energy));
  beamGrad.addColorStop(0.5, '#ffffff');
  beamGrad.addColorStop(0.68, hexToRgba(beamCol, 0.32 + 0.3 * frame.energy));
  beamGrad.addColorStop(1, 'rgba(0, 0, 0, 0)');

  ctx.shadowColor = beamCol;
  ctx.shadowBlur = (14 + 26 * frame.energy + 18 * frame.kickImpulse) * style.bloomIntensity;
  ctx.strokeStyle = beamGrad;
  ctx.lineWidth = 1.8 + 2.2 * frame.energy + 2.4 * frame.kickImpulse * style.punchGain;
  ctx.beginPath();
  ctx.moveTo(nowX, cy - beamHalfH);
  ctx.lineTo(nowX, cy + beamHalfH);
  ctx.stroke();

  // Contact jewels where active ribbons pierce the Now Filament
  ctx.shadowBlur = 0;
  for (const p of trackPaths) {
    if (p.nowEnv < 0.06) continue;
    const jr = (5 + 18 * p.nowEnv) * (0.7 + 0.5 * frame.energy);
    const jg = ctx.createRadialGradient(nowX, p.nowY, 0, nowX, p.nowY, jr * 2.2);
    jg.addColorStop(0, '#ffffff');
    jg.addColorStop(0.35, hexToRgba(p.track.color, 0.85));
    jg.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = jg;
    ctx.beginPath();
    ctx.arc(nowX, p.nowY, jr * 2.2, 0, Math.PI * 2);
    ctx.fill();
  }

  // Build-up rising charge motes along the Now Filament
  if (frame.buildupCharge > 0.02) {
    for (let i = 0; i < 24; i += 1) {
      const seed = i * 29.1;
      const u = (frame.time * (1.2 + frame.buildupCharge) + pseudoRandom(seed)) % 1;
      const py = cy + (0.5 - u) * beamHalfH * 1.6;
      const px = nowX + Math.sin(u * 10 + seed) * (18 * (1 - frame.buildupCharge * 0.6));
      drawStyleParticle(
        ctx,
        style.particleKind,
        px,
        py,
        0,
        -60,
        (1.4 + 2.2 * frame.buildupCharge) * Math.sin(u * Math.PI),
        style.chargeColor,
        0.8 * frame.buildupCharge * Math.sin(u * Math.PI),
      );
    }
  }

  // Drum impact ripples & leftward particle spray from the focal axis
  const pWindow = style.particleKind === 'fireflies' ? 1.05 : 0.62;
  const pIdx0 = upperBoundTimes(scene.drumHits, frame.time - pWindow);
  for (let idx = pIdx0; idx < scene.drumHits.length; idx += 1) {
    const hit = scene.drumHits[idx];
    const dt = frame.time - hit.time;
    if (dt < 0) break;
    if (hit.lane !== 'kick' && hit.lane !== 'snare') continue;

    const life = 1 - dt / pWindow;
    const col = hit.lane === 'kick' ? style.drumColors.kick : style.drumColors.snare;
    if (dt < 0.24) {
      const rip = 1 - dt / 0.24;
      ctx.beginPath();
      ctx.arc(nowX, cy, 8 + (1 - rip) * (46 + 52 * frame.energy), 0, Math.PI * 2);
      ctx.strokeStyle = hexToRgba(col, rip * 0.62);
      ctx.lineWidth = 2.0;
      ctx.stroke();
    }

    const sparkCount = Math.round(4 + 14 * Math.pow(frame.energy, 1.3));
    for (let p = 0; p < sparkCount; p += 1) {
      const seed = idx * 37.7 + p * 13.3;
      const angle = Math.PI * (0.56 + 0.88 * pseudoRandom(seed));
      const speed = (110 + 280 * pseudoRandom(seed + 1.9)) * (0.6 + 0.75 * frame.energy) * style.motionSpeedScale;
      const drag = dt * (1 - 0.36 * (dt / pWindow));
      const vx = Math.cos(angle) * speed;
      const vy = Math.sin(angle) * speed + (style.particleKind === 'fireflies' ? -45 : 75 * dt);
      const px = nowX + vx * drag;
      const py = cy + Math.sin(angle) * speed * drag + (style.particleKind === 'fireflies' ? -35 * dt : 55 * dt * dt);
      drawStyleParticle(
        ctx,
        style.particleKind,
        px,
        py,
        vx,
        vy,
        (1.3 + 2.3 * pseudoRandom(seed + 4.1)) * life,
        p % 3 === 0 ? '#ffffff' : col,
        life * (0.45 + 0.5 * frame.energy),
      );
    }
  }
  ctx.restore();

  drawDropShockwaves(ctx, nowX, cy, Math.hypot(width, height) * 0.55, style, frame);
  ctx.restore();
}

/**
 * MODE C: FIRST-PERSON 3D SOUNDWAVE HORIZON ('horizon')
 * Single forward vanishing-point sightline.
 * - True time-locked 3D audio terrain ridges marching from distant horizon toward camera
 * - Center energy highway = Bass, Inner soaring twin crests = Vocals, Outer canyon wings = Synths/Guitar
 * - Kick hits form approaching 3D perspective light portals
 * - Calm = serene night glide; Chorus = 2.4x Hyperspace Warp with radial star streaks & blazing eclipse.
 */
function render3DHorizonHero(
  ctx: CanvasRenderingContext2D,
  scene: StageScene,
  frame: StageFrameState,
  width: number,
  height: number,
): void {
  const style = scene.style;
  const vx = width * 0.5;
  const horizonY = height * 0.37;
  const impactY = height * 0.89;

  drawPureVoidBackground(ctx, width, height, vx, horizonY, style, frame);

  const vocalTrack = getTrackByRole(scene.tracks, ['vocals']);
  const bassTrack = getTrackByRole(scene.tracks, ['bass']);
  const harmonicTrack = getTrackByRole(scene.tracks, ['guitar', 'piano', 'other']);
  const drumTrack = getTrackByRole(scene.tracks, ['drums']);

  const vocalCol = vocalTrack?.color ?? style.stemColors.vocals;
  const bassCol = bassTrack?.color ?? style.stemColors.bass;
  const harmCol = harmonicTrack?.color ?? style.stemColors.other;

  // 1) Horizon Eclipse Core (subtle dark crescent in calm verse -> blazing solar corona in chorus)
  const sunR = Math.min(width, height) * (0.058 + 0.068 * Math.pow(frame.energy, 1.3))
    * (1 - 0.16 * frame.buildupCharge)
    * (1 + 0.14 * frame.kickImpulse * style.punchGain);
  const sunY = horizonY - sunR * 0.32;

  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  const corona = ctx.createRadialGradient(vx, sunY, sunR * 0.5, vx, sunY, sunR * (2.2 + 1.8 * frame.energy));
  corona.addColorStop(0, hexToRgba(frame.primaryColors[0], 0.18 + 0.44 * Math.pow(frame.energy, 1.4)));
  corona.addColorStop(0.45, hexToRgba(frame.primaryColors[1], 0.08 + 0.22 * frame.energy));
  corona.addColorStop(1, 'rgba(0, 0, 0, 0)');
  ctx.fillStyle = corona;
  ctx.beginPath();
  ctx.arc(vx, sunY, sunR * (2.2 + 1.8 * frame.energy), 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();

  // Dark eclipse disc + glowing rim
  ctx.save();
  ctx.beginPath();
  ctx.arc(vx, sunY, sunR, 0, Math.PI * 2);
  ctx.fillStyle = style.voidTop;
  ctx.fill();
  ctx.shadowColor = frame.buildupCharge > 0 ? style.chargeColor : frame.primaryColors[0];
  ctx.shadowBlur = (10 + 26 * frame.energy) * style.bloomIntensity;
  ctx.strokeStyle = hexToRgba(
    frame.buildupCharge > 0 ? style.chargeColor : frame.primaryColors[0],
    0.42 + 0.55 * Math.max(frame.energy, frame.buildupCharge),
  );
  ctx.lineWidth = 1.6 + 2.4 * frame.energy;
  ctx.stroke();
  ctx.restore();

  // 2) Chorus Hyperspace Warp Starlines radiating from (vx, horizonY)
  const warpPower = clamp((frame.energy - 0.32) / 0.68, 0, 1);
  if (warpPower > 0.04) {
    const streakCount = 46;
    ctx.save();
    ctx.globalCompositeOperation = 'lighter';
    const warpSpeed = (0.7 + 1.9 * frame.pixelsPerSecondFactor) * style.motionSpeedScale;
    for (let i = 0; i < streakCount; i += 1) {
      const seed = i * 23.7;
      // Keep streaks in the upper/side sky dome so terrain stays clean below
      const angle = -Math.PI * (0.04 + 0.92 * pseudoRandom(seed));
      const zCycle = (frame.time * warpSpeed * (0.45 + 0.55 * pseudoRandom(seed + 2.1)) + pseudoRandom(seed + 7.4)) % 1;
      const r0 = sunR * 1.15 + Math.pow(zCycle, 2.2) * width * 0.58;
      const r1 = r0 + (12 + 95 * Math.pow(zCycle, 1.8) * warpPower);
      const col = i % 3 === 0 ? '#ffffff' : i % 2 === 0 ? vocalCol : harmCol;
      ctx.strokeStyle = hexToRgba(col, warpPower * 0.55 * Math.sin(zCycle * Math.PI));
      ctx.lineWidth = 1.0 + 1.6 * zCycle * warpPower;
      ctx.beginPath();
      ctx.moveTo(vx + Math.cos(angle) * r0, horizonY + Math.sin(angle) * r0 * 0.72);
      ctx.lineTo(vx + Math.cos(angle) * r1, horizonY + Math.sin(angle) * r1 * 0.72);
      ctx.stroke();
    }
    ctx.restore();
  }

  // 3) True Marching 3D Audio Canyon Slices (Painter's back-to-front occlusion)
  // Look-ahead shrinks in chorus -> ridges rush 2.3x faster from horizon to camera!
  const lookAhead = clamp(3.2 / frame.pixelsPerSecondFactor, 1.25, 3.45);
  const sliceStep = 0.075;
  const firstSliceIndex = Math.ceil(frame.time / sliceStep);
  const lastSliceIndex = Math.floor((frame.time + lookAhead) / sliceStep);

  const cols = 60;
  const elevationGain = height * (0.115 + 0.195 * Math.pow(frame.energy, 1.2));
  const punchOffset = frame.kickImpulse * style.punchGain * 10 * frame.energy;

  for (let k = lastSliceIndex; k >= firstSliceIndex; k -= 1) {
    const tSlice = k * sliceStep;
    const dt = tSlice - frame.time;
    const u = clamp(dt / lookAhead, 0, 1); // 0 = foreground camera, 1 = distant horizon
    const persp = 1 / (1 + u * 4.4);
    const yBase = horizonY + (impactY - horizonY) * persp + punchOffset * persp;
    const halfSpanW = width * (0.11 + 0.68 * persp);

    const bVal = bassTrack
      ? sampleEnvelopeAt(bassTrack.smoothEnvelope, bassTrack.sampleRateHz, tSlice)
      : sampleEnvelopeAt(scene.smoothMasterEnvelope, scene.envelopeHz, tSlice) * 0.5;
    const vVal = vocalTrack
      ? sampleEnvelopeAt(vocalTrack.smoothEnvelope, vocalTrack.sampleRateHz, tSlice)
      : 0;
    const hVal = harmonicTrack
      ? sampleEnvelopeAt(harmonicTrack.smoothEnvelope, harmonicTrack.sampleRateHz, tSlice)
      : drumTrack
        ? sampleEnvelopeAt(drumTrack.smoothEnvelope, drumTrack.sampleRateHz, tSlice)
        : 0;

    // Horizon distance fog fade
    const depthAlpha = Math.pow(1 - u, 0.72);
    const ridgeScale = elevationGain * persp * (0.32 + 0.68 * (1 - u * 0.35));

    const xs = new Float32Array(cols + 1);
    const ys = new Float32Array(cols + 1);

    for (let c = 0; c <= cols; c += 1) {
      const s = (c / cols) * 2 - 1; // -1 .. +1
      const absS = Math.abs(s);

      // Center Bass road + Twin Vocal canyon crests + Outer Synth/Guitar wings
      const bassProfile = Math.exp(-Math.pow(absS / 0.13, 2)) * (0.04 + bVal * 0.56);
      const vocalProfile = Math.exp(-Math.pow((absS - 0.30) / 0.14, 2)) * (0.05 + vVal * 1.12);
      const wingProfile = Math.exp(-Math.pow((absS - 0.64) / 0.22, 2)) * (0.03 + hVal * 0.92);
      const ripple = 1 + 0.12 * Math.cos(absS * 14 - k * 0.55);
      const edgeTaper = 1 - Math.pow(absS, 4);

      const hgt = (bassProfile + vocalProfile + wingProfile) * ripple * edgeTaper * ridgeScale;
      xs[c] = vx + s * halfSpanW;
      ys[c] = yBase - hgt;
    }

    // Opaque dark silhouette fill for clean hidden-surface occlusion
    ctx.beginPath();
    ctx.moveTo(xs[0], yBase + 26 * persp);
    for (let c = 0; c <= cols; c += 1) ctx.lineTo(xs[c], ys[c]);
    ctx.lineTo(xs[cols], yBase + 26 * persp);
    ctx.closePath();
    ctx.fillStyle = style.voidBottom;
    ctx.fill();

    // Multi-stem horizontal color gradient along the 3D ridge crest
    const nearIgnition = Math.pow(clamp(1 - u * 1.25, 0, 1), 2.4);
    const lineAlpha = clamp(depthAlpha * (0.44 + 0.48 * frame.energy + 0.32 * nearIgnition), 0.08, 0.98);
    const lineGrad = ctx.createLinearGradient(vx - halfSpanW, yBase, vx + halfSpanW, yBase);
    lineGrad.addColorStop(0, hexToRgba(harmCol, lineAlpha * 0.25));
    lineGrad.addColorStop(0.18, hexToRgba(harmCol, lineAlpha));
    lineGrad.addColorStop(0.35, hexToRgba(vocalCol, lineAlpha));
    lineGrad.addColorStop(0.5, nearIgnition > 0.55 ? '#ffffff' : hexToRgba(bassCol, lineAlpha));
    lineGrad.addColorStop(0.65, hexToRgba(vocalCol, lineAlpha));
    lineGrad.addColorStop(0.82, hexToRgba(harmCol, lineAlpha));
    lineGrad.addColorStop(1, hexToRgba(harmCol, lineAlpha * 0.25));

    ctx.beginPath();
    for (let c = 0; c <= cols; c += 1) {
      if (c === 0) ctx.moveTo(xs[c], ys[c]);
      else ctx.lineTo(xs[c], ys[c]);
    }
    ctx.strokeStyle = lineGrad;
    ctx.lineWidth = (0.9 + 2.1 * persp) * (1 + 0.6 * nearIgnition);
    ctx.stroke();
  }

  // 4) Approaching 3D Kick Light Gates along the central highway + foreground impact flash
  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  const hitStart = upperBoundTimes(scene.drumHits, frame.time - 0.02);
  for (let i = hitStart; i < scene.drumHits.length; i += 1) {
    const hit = scene.drumHits[i];
    const dt = hit.time - frame.time;
    if (dt > lookAhead) break;
    if (hit.lane !== 'kick') continue;

    const u = clamp(Math.max(0, dt) / lookAhead, 0, 1);
    const persp = 1 / (1 + u * 4.4);
    const gy = horizonY + (impactY - horizonY) * persp + punchOffset * persp;
    const gateHalfW = width * (0.018 + 0.115 * persp);
    const alpha = Math.pow(1 - u, 0.8) * (0.35 + 0.6 * frame.energy);

    ctx.strokeStyle = u < 0.08 ? '#ffffff' : hexToRgba(style.drumColors.kick, alpha);
    ctx.lineWidth = 1.2 + 3.4 * persp;
    ctx.beginPath();
    ctx.moveTo(vx - gateHalfW, gy);
    ctx.lineTo(vx + gateHalfW, gy);
    ctx.stroke();
  }

  // Foreground impact threshold glow when Kick or Snare crosses z = 0
  const fgFlash = clamp(frame.kickImpulse * 0.85 + frame.snareImpulse * 0.55, 0, 1);
  if (fgFlash > 0.05) {
    const fgGrad = ctx.createRadialGradient(vx, impactY, 6, vx, impactY, width * 0.36);
    fgGrad.addColorStop(0, hexToRgba('#ffffff', fgFlash * 0.42 * style.punchGain));
    fgGrad.addColorStop(0.4, hexToRgba(style.drumColors.kick, fgFlash * 0.24 * style.punchGain));
    fgGrad.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = fgGrad;
    ctx.fillRect(0, horizonY, width, height - horizonY);
  }
  ctx.restore();

  drawDropShockwaves(ctx, vx, sunY, Math.hypot(width, height) * 0.55, style, frame);
}

function samplePhraseArray(arr: Float32Array, startTime: number, hz: number, t: number): number {
  if (arr.length === 0) return 0;
  const pos = clamp((t - startTime) * hz, 0, arr.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(arr.length - 1, lo + 1);
  const frac = pos - lo;
  return arr[lo] * (1 - frac) + arr[hi] * frac;
}

/**
 * MODE M: LINELESS GLIDING MELODY ('melody')
 * Zero vertical playhead line, zero axes, zero boxes, zero idle cursor.
 * - Real melodic phrases (Y = musical pitch in MIDI, X = time gliding right -> left)
 *   float through open velvet space.
 * - Notes self-illuminate with a smooth bioluminescent wave at the exact moment
 *   they are sung/played, shedding comet stardust trails in their wake.
 * - Calm = sparse delicate calligraphy drifting slowly; Chorus = 2.3x glide rush,
 *   soaring high vocal comet, gossamer chord harmonies, stepping bass capsules,
 *   and note-anchored rhythmic blooms.
 */
function renderGlidingMelodyHero(
  ctx: CanvasRenderingContext2D,
  scene: StageScene,
  frame: StageFrameState,
  width: number,
  height: number,
): void {
  const style = scene.style;
  const nowRatio = 0.45;
  const tLeft = frame.time - frame.windowSeconds * nowRatio;
  const tRight = frame.time + frame.windowSeconds * (1 - nowRatio);
  const timeSpan = Math.max(0.25, tRight - tLeft);

  // Gently floating pitch-gravity camera center (damped across a 4s window)
  const baseMin = scene.pitchRange.minMidi;
  const baseMax = scene.pitchRange.maxMidi;
  const baseMid = (baseMin + baseMax) * 0.5;
  let weightedMidiSum = 0;
  let weightSum = 0;
  for (const p of scene.melodyPhrases) {
    if (p.endTime < frame.time - 2.2) continue;
    if (p.startTime > frame.time + 2.2) break;
    const w = p.role === 'lead' ? 2.2 : p.role === 'bass' ? 0.6 : 0.9;
    weightedMidiSum += p.meanMidi * w;
    weightSum += w;
  }
  const localMid = weightSum > 0 ? weightedMidiSum / weightSum : baseMid;
  const cameraShift = clamp((localMid - baseMid) * 0.22, -3.5, 3.5);
  const viewMinMidi = baseMin + cameraShift;
  const viewMaxMidi = baseMax + cameraShift;

  const topPad = height * 0.15;
  const botPad = height * 0.84;
  const midiToY = (midi: number): number => {
    const norm = clamp((midi - viewMinMidi) / Math.max(12, viewMaxMidi - viewMinMidi), -0.08, 1.08);
    return botPad - norm * (botPad - topPad);
  };
  const timeToX = (t: number): number => ((t - tLeft) / timeSpan) * width;

  // Locate active singing notes right now so ambient aura follows the living melody
  const activeNotes: { phrase: StageMelodyPhrase; x: number; y: number; midi: number; energy: number }[] = [];
  let focalXSum = 0;
  let focalYSum = 0;
  let focalWSum = 0;

  for (const p of scene.melodyPhrases) {
    if (p.endTime < frame.time - 0.03) continue;
    if (p.startTime > frame.time + 0.03) break;
    if (frame.time >= p.startTime && frame.time <= p.endTime) {
      const m = samplePhraseArray(p.midi, p.startTime, p.sampleRateHz, frame.time);
      const e = samplePhraseArray(p.energy, p.startTime, p.sampleRateHz, frame.time);
      const nx = timeToX(frame.time);
      const ny = midiToY(m);
      activeNotes.push({ phrase: p, x: nx, y: ny, midi: m, energy: e });
      const w = (p.role === 'lead' ? 2.5 : 1.0) * (0.2 + e);
      focalXSum += nx * w;
      focalYSum += ny * w;
      focalWSum += w;
    }
  }

  const focalX = focalWSum > 0 ? focalXSum / focalWSum : width * nowRatio;
  const focalY = focalWSum > 0 ? focalYSum / focalWSum : height * 0.5;

  drawPureVoidBackground(ctx, width, height, focalX, focalY, style, frame);

  // 1) Subtle deep-space airflow bokeh motes (accelerating smoothly in Chorus)
  const windAlpha = clamp(0.04 + 0.24 * Math.pow(frame.energy, 1.4), 0.03, 0.30);
  const moteCount = 34;
  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  for (let i = 0; i < moteCount; i += 1) {
    const seed = i * 31.7;
    const depth = 0.35 + 0.65 * pseudoRandom(seed + 1.1);
    const speed = (0.035 + 0.085 * frame.pixelsPerSecondFactor) * depth * style.motionSpeedScale;
    const u = 1 - ((frame.time * speed + pseudoRandom(seed + 3.4)) % 1);
    const mx = u * width;
    const my = height * (0.10 + 0.80 * pseudoRandom(seed + 6.8))
      + Math.sin(frame.time * 0.7 + seed) * 14 * depth;
    const edge = clamp(Math.min(u / 0.12, (1 - u) / 0.12), 0, 1);
    const mr = (1.1 + 2.4 * depth) * (0.7 + 0.5 * frame.energy);
    const col = i % 2 === 0 ? frame.primaryColors[0] : frame.primaryColors[1];
    drawStyleParticle(
      ctx,
      style.particleKind === 'shards' ? 'droplets' : style.particleKind,
      mx,
      my,
      -80 * depth,
      0,
      mr,
      col,
      windAlpha * edge * (0.35 + 0.65 * depth),
    );
  }
  ctx.restore();

  // Screen edge fade helper so phrases materialize from and dissolve into pure darkness
  const screenEdgeFade = (x: number): number => {
    const u = x / Math.max(1, width);
    return clamp(u / 0.065, 0, 1) * clamp((1 - u) / 0.075, 0, 1);
  };

  // Smooth lineless illumination profile along time offset dt = tSample - frame.time
  const evalIllumination = (dt: number, role: StageMelodyPhrase['role']) => {
    const sigma = role === 'bass' ? 0.145 : 0.175;
    const bell = Math.exp(-(dt * dt) / (2 * sigma * sigma));
    const pastWeight = 1 / (1 + Math.exp(dt / 0.085));
    const futureAlpha = (role === 'harmony' ? 0.13 : 0.24) * Math.exp(-Math.max(0, dt) / 3.5);
    const pastAlpha = (role === 'harmony' ? 0.26 : 0.52) * Math.exp(Math.min(0, dt) / 1.75);
    const baseTail = (1 - pastWeight) * futureAlpha + pastWeight * pastAlpha;
    const peakBoost = role === 'harmony' ? 0.36 : role === 'bass' ? 0.68 : 0.78;
    const alpha = clamp(baseTail + peakBoost * bell, 0, 0.98);
    const whiteMix = bell * (role === 'lead' ? 0.64 : role === 'bass' ? 0.46 : 0.35);
    return { alpha, whiteMix, bell };
  };

  // Render layers back-to-front: gossamer harmonies -> stepping bass foundation -> hero vocal melody
  const roleOrder: Record<StageMelodyPhrase['role'], number> = { harmony: 0, bass: 1, lead: 2 };
  const visiblePhrases = scene.melodyPhrases
    .filter((p) => p.endTime >= tLeft - 0.12 && p.startTime <= tRight + 0.12)
    .sort((a, b) => roleOrder[a.role] - roleOrder[b.role]);

  const dtStep = 0.015;
  for (const phrase of visiblePhrases) {
    const visT0 = Math.max(phrase.startTime, tLeft - 0.08);
    const visT1 = Math.min(phrase.endTime, tRight + 0.08);
    if (visT1 - visT0 < 0.02) continue;

    const count = Math.max(4, Math.ceil((visT1 - visT0) / dtStep) + 1);
    const px = new Float32Array(count);
    const py = new Float32Array(count);
    const hw = new Float32Array(count);

    const phraseDur = Math.max(0.04, phrase.endTime - phrase.startTime);
    const tipWindow = Math.min(0.042, phraseDur * 0.35);

    for (let i = 0; i < count; i += 1) {
      const tSample = visT0 + (i / (count - 1)) * (visT1 - visT0);
      const m = samplePhraseArray(phrase.midi, phrase.startTime, phrase.sampleRateHz, tSample);
      const e = clamp(samplePhraseArray(phrase.energy, phrase.startTime, phrase.sampleRateHz, tSample), 0.06, 1.15);
      const dt = tSample - frame.time;
      const { bell } = evalIllumination(dt, phrase.role);

      // Gentle taper toward rounded pill end-caps (never collapsing to a pointy < > corner)
      const distToTip = Math.min(tSample - phrase.startTime, phrase.endTime - tSample);
      const tipScale = tipWindow > 0 ? (0.62 + 0.38 * clamp(distToTip / tipWindow, 0, 1)) : 1;

      let baseHalf: number;
      if (phrase.role === 'lead') {
        baseHalf = (3.4 + (11.0 + 8.0 * frame.energy) * Math.pow(e, 0.85)) * (1 + 0.58 * bell);
      } else if (phrase.role === 'bass') {
        const kickSwell = frame.kickImpulse * style.punchGain * 0.42 * bell;
        baseHalf = (4.0 + (7.0 + 4.8 * frame.energy) * Math.pow(e, 0.8)) * (1 + 0.40 * bell + kickSwell);
      } else {
        baseHalf = (2.2 + (4.2 + 3.2 * frame.energy) * Math.pow(e, 0.85)) * (1 + 0.30 * bell);
      }

      px[i] = timeToX(tSample);
      py[i] = midiToY(m);
      hw[i] = Math.max(1.2, baseHalf * tipScale);
    }

    // Build smooth 2D normal-offset calligraphic ribbon with true semicircular pill end-caps
    const upX = new Float32Array(count);
    const upY = new Float32Array(count);
    const dnX = new Float32Array(count);
    const dnY = new Float32Array(count);
    const normAngle = new Float32Array(count);

    for (let i = 0; i < count; i += 1) {
      const i0 = Math.max(0, i - 1);
      const i1 = Math.min(count - 1, i + 1);
      const dx = Math.max(0.5, px[i1] - px[i0]);
      const dy = clamp(py[i1] - py[i0], -dx * 1.4, dx * 1.4);
      const len = Math.hypot(dx, dy) || 1;
      const nx = dy / len;
      const ny = -dx / len; // orthogonal upward normal in screen coordinates (dx*nx + dy*ny === 0)
      upX[i] = px[i] + nx * hw[i];
      upY[i] = py[i] + ny * hw[i];
      dnX[i] = px[i] - nx * hw[i];
      dnY[i] = py[i] - ny * hw[i];
      normAngle[i] = Math.atan2(ny, nx);
    }

    const xMin = px[0];
    const xMax = Math.max(xMin + 2, px[count - 1]);
    const bodyGrad = ctx.createLinearGradient(xMin, 0, xMax, 0);
    const rimGrad = ctx.createLinearGradient(xMin, 0, xMax, 0);

    const stops = 13;
    for (let s = 0; s <= stops; s += 1) {
      const u = s / stops;
      const tStop = visT0 + u * (visT1 - visT0);
      const xStop = xMin + u * (xMax - xMin);
      const edge = screenEdgeFade(xStop);
      const { alpha, whiteMix, bell } = evalIllumination(tStop - frame.time, phrase.role);
      const fillAlpha = alpha * edge * (phrase.role === 'lead' ? 0.86 : phrase.role === 'bass' ? 0.78 : 0.62);
      const strokeAlpha = clamp((alpha * 1.15 + 0.14 * bell) * edge, 0, 0.98);
      bodyGrad.addColorStop(u, mixHexToWhiteRgba(phrase.color, whiteMix, fillAlpha));
      rimGrad.addColorStop(u, mixHexToWhiteRgba(phrase.color, clamp(whiteMix + 0.25, 0, 0.92), strokeAlpha));
    }

    ctx.save();
    if (phrase.role === 'lead' || frame.energy > 0.55) {
      ctx.globalCompositeOperation = 'lighter';
    }

    // Chorus wide harmonic outer aura around the lead vocal phrase
    if (phrase.role === 'lead' && frame.energy > 0.42) {
      ctx.shadowColor = phrase.color;
      ctx.shadowBlur = (10 + 22 * frame.energy) * style.bloomIntensity;
    }

    const last = count - 1;
    ctx.beginPath();
    ctx.moveTo(upX[0], upY[0]);
    for (let i = 1; i < count - 1; i += 1) {
      const midX = (upX[i] + upX[i + 1]) * 0.5;
      const midY = (upY[i] + upY[i + 1]) * 0.5;
      ctx.quadraticCurveTo(upX[i], upY[i], midX, midY);
    }
    ctx.lineTo(upX[last], upY[last]);
    // Right semicircular pill cap (clockwise from upper normal to lower normal)
    ctx.arc(px[last], py[last], hw[last], normAngle[last], normAngle[last] + Math.PI, false);
    for (let i = count - 2; i >= 1; i -= 1) {
      const midX = (dnX[i] + dnX[i - 1]) * 0.5;
      const midY = (dnY[i] + dnY[i - 1]) * 0.5;
      ctx.quadraticCurveTo(dnX[i], dnY[i], midX, midY);
    }
    ctx.lineTo(dnX[0], dnY[0]);
    // Left semicircular pill cap (clockwise from lower normal back to upper normal)
    ctx.arc(px[0], py[0], hw[0], normAngle[0] + Math.PI, normAngle[0] + Math.PI * 2, false);
    ctx.closePath();

    ctx.fillStyle = bodyGrad;
    ctx.fill();

    ctx.shadowBlur = 0;
    ctx.strokeStyle = rimGrad;
    ctx.lineWidth = phrase.role === 'lead' ? 1.45 : 1.1;
    ctx.stroke();
    ctx.restore();
  }

  // 3) Living bioluminescent bloom & comet stardust on notes sounding RIGHT NOW
  ctx.save();
  ctx.globalCompositeOperation = 'lighter';

  for (const active of activeNotes) {
    const { phrase, x, y, energy } = active;
    const edge = screenEdgeFade(x);
    if (edge <= 0.02) continue;

    const haloR = (phrase.role === 'lead' ? 38 : phrase.role === 'bass' ? 34 : 24)
      * (0.65 + 0.75 * energy)
      * (0.75 + 0.55 * frame.energy);
    const haloAlpha = (phrase.role === 'lead' ? 0.48 : phrase.role === 'bass' ? 0.38 : 0.22)
      * edge
      * style.bloomIntensity;

    const halo = ctx.createRadialGradient(x, y, 0, x, y, Math.max(4, haloR));
    halo.addColorStop(0, mixHexToWhiteRgba(phrase.color, 0.85, haloAlpha));
    halo.addColorStop(0.38, hexToRgba(phrase.color, haloAlpha * 0.55));
    halo.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = halo;
    ctx.beginPath();
    ctx.arc(x, y, Math.max(4, haloR), 0, Math.PI * 2);
    ctx.fill();

    // Bass note Kick drum ripple (emanating directly from the sounding bass note!)
    if (phrase.role === 'bass' && frame.kickImpulse > 0.06) {
      const ripProg = 1 - frame.kickImpulse;
      const ripR = 12 + ripProg * (48 + 46 * frame.energy);
      ctx.beginPath();
      ctx.arc(x, y, ripR, 0, Math.PI * 2);
      ctx.strokeStyle = hexToRgba(phrase.color, frame.kickImpulse * 0.62 * edge);
      ctx.lineWidth = 1.6 + 1.8 * frame.kickImpulse;
      ctx.stroke();
    }

    // Comet stardust wake peeling off the active lead vocal melody in high-energy passages
    if (phrase.role === 'lead') {
      const wakeSpan = 0.72;
      const emitStep = 0.038;
      const kStart = Math.ceil(Math.max(phrase.startTime, frame.time - wakeSpan) / emitStep);
      const kEnd = Math.floor(frame.time / emitStep);
      for (let k = kStart; k <= kEnd; k += 1) {
        const tEmit = k * emitStep;
        const age = frame.time - tEmit;
        if (age < 0 || age > wakeSpan) continue;
        const eEmit = samplePhraseArray(phrase.energy, phrase.startTime, phrase.sampleRateHz, tEmit);
        if (eEmit < 0.22 && frame.energy < 0.48) continue;

        const mEmit = samplePhraseArray(phrase.midi, phrase.startTime, phrase.sampleRateHz, tEmit);
        const seed = k * 23.41;
        const life = 1 - age / wakeSpan;
        const spawnCount = frame.energy > 0.62 ? 2 : 1;
        for (let s = 0; s < spawnCount; s += 1) {
          const sSeed = seed + s * 11.7;
          const driftLeft = age * (36 + 75 * frame.energy) * style.motionSpeedScale;
          const driftY = (pseudoRandom(sSeed) - 0.5) * (26 + 44 * frame.energy) * age
            + (style.particleKind === 'fireflies' ? -24 * age : 0);
          const px = timeToX(tEmit) - driftLeft;
          const py = midiToY(mEmit) + driftY;
          const rad = (1.1 + 2.1 * pseudoRandom(sSeed + 3.3)) * life * (0.65 + 0.55 * frame.energy);
          drawStyleParticle(
            ctx,
            style.particleKind,
            px,
            py,
            -90,
            driftY,
            rad,
            s === 0 ? phrase.color : '#ffffff',
            life * (0.28 + 0.48 * frame.energy) * screenEdgeFade(px),
          );
        }
      }
    }
  }

  // 4) Snare bursts anchored to the melody pitch sounding at each snare hit
  const snareWindow = 0.55;
  const hitIdx0 = upperBoundTimes(scene.drumHits, frame.time - snareWindow);
  for (let idx = hitIdx0; idx < scene.drumHits.length; idx += 1) {
    const hit = scene.drumHits[idx];
    const dt = frame.time - hit.time;
    if (dt < 0) break;
    if (hit.lane !== 'snare') continue;

    // Find the lead or harmony phrase sounding at hit.time
    const host = scene.melodyPhrases.find(
      (p) => (p.role === 'lead' || p.role === 'harmony') && hit.time >= p.startTime && hit.time <= p.endTime,
    );
    if (!host) continue;

    const mHit = samplePhraseArray(host.midi, host.startTime, host.sampleRateHz, hit.time);
    const originX = timeToX(hit.time);
    const originY = midiToY(mHit);
    const life = 1 - dt / snareWindow;
    const count = Math.round(3 + 9 * Math.pow(frame.energy, 1.3));
    for (let p = 0; p < count; p += 1) {
      const seed = idx * 31.9 + p * 17.3;
      const angle = Math.PI * (0.55 + 0.9 * pseudoRandom(seed));
      const speed = (65 + 170 * pseudoRandom(seed + 2.2)) * (0.6 + 0.7 * frame.energy) * style.motionSpeedScale;
      const px = originX + Math.cos(angle) * speed * dt;
      const py = originY + Math.sin(angle) * speed * dt;
      drawStyleParticle(
        ctx,
        style.particleKind,
        px,
        py,
        Math.cos(angle) * speed,
        Math.sin(angle) * speed,
        (1.2 + 2.0 * pseudoRandom(seed + 4.9)) * life,
        p % 3 === 0 ? '#ffffff' : style.drumColors.snare,
        life * (0.35 + 0.45 * frame.energy) * screenEdgeFade(px),
      );
    }
  }
  ctx.restore();

  // Chorus Drop soft aurora wave expanding directly from the living melodic focal center
  drawDropShockwaves(ctx, focalX, focalY, Math.hypot(width, height) * 0.48, style, frame);
}

function fillRoundedRectPath(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
): void {
  const safeW = Math.max(1, w);
  const safeH = Math.max(1, h);
  const rad = Math.max(0, Math.min(r, safeW * 0.5, safeH * 0.5));
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.arcTo(x + safeW, y, x + safeW, y + safeH, rad);
  ctx.arcTo(x + safeW, y + safeH, x, y + safeH, rad);
  ctx.arcTo(x, y + safeH, x, y, rad);
  ctx.arcTo(x, y, x + safeW, y, rad);
  ctx.closePath();
}

function drawDiamondPath(ctx: CanvasRenderingContext2D, cx: number, cy: number, radius: number): void {
  const r = Math.max(0.5, radius);
  ctx.beginPath();
  ctx.moveTo(cx, cy - r);
  ctx.lineTo(cx + r, cy);
  ctx.lineTo(cx, cy + r);
  ctx.lineTo(cx - r, cy);
  ctx.closePath();
}

const BLACK_KEY_MODS = new Set([1, 3, 6, 8, 10]);

/**
 * DEMO 1: CLEAN GEOMETRIC PIANO-ROLL BRICKS ('pianoroll' — Synthesia x smalin)
 * - 100% regular, uniform-height rounded-rectangle note bricks quantized to integer MIDI keys
 * - Sleek vertical Piano Keyboard on the left whose keys light up & burst geometric sparks on contact
 * - A color legend for the active instruments at the top right
 * - Dedicated geometric percussion gem rail at bottom for Kick (circle) & Snare (diamond)
 * - Chorus accelerates brick flow 2.25x faster with radiant key beams & particle fountains.
 */
function renderPianoRollHero(
  ctx: CanvasRenderingContext2D,
  scene: StageScene,
  frame: StageFrameState,
  width: number,
  height: number,
): void {
  const style = scene.style;
  const fontSans = "'Inter', 'Segoe UI', system-ui, sans-serif";
  const fontMono = "'JetBrains Mono', 'Cascadia Mono', Consolas, monospace";

  const kbLeft = Math.round(width * 0.028);
  const kbWidth = Math.round(width * 0.056);
  const hitX = kbLeft + kbWidth;
  const rightPad = Math.round(width * 0.022);
  const stageW = width - hitX - rightPad;

  drawPureVoidBackground(ctx, width, height, hitX + stageW * 0.14, height * 0.5, style, frame);

  const headerY = Math.round(height * 0.036);
  const kbTop = Math.round(height * 0.082);
  const drumRowY = height - Math.round(height * 0.052);
  const hasDrums = scene.activeLanes.includes('drums');
  const kbBottom = (hasDrums ? drumRowY : height) - Math.round(height * 0.038);

  const minMidi = scene.keyboardRange.minMidi;
  const maxMidi = scene.keyboardRange.maxMidi;
  const keyCount = Math.max(12, maxMidi - minMidi + 1);
  const rowH = (kbBottom - kbTop) / keyCount;

  const midiToCenterY = (midi: number): number => {
    const idxFromTop = maxMidi - midi;
    return kbTop + (idxFromTop + 0.5) * rowH;
  };

  // Look-ahead time shrinks in Chorus -> 2.25x faster Synthesia brick cascade!
  const lookAheadSec = clamp(6.1 / frame.pixelsPerSecondFactor, 2.4, 6.6);
  const timeToX = (t: number): number => hitX + ((t - frame.time) / lookAheadSec) * stageW;

  // Background speed stardust during Chorus
  if (frame.energy > 0.35) {
    const dustAlpha = clamp((frame.energy - 0.35) * 0.35, 0, 0.25);
    ctx.save();
    ctx.globalCompositeOperation = 'lighter';
    for (let i = 0; i < 28; i += 1) {
      const seed = i * 29.7;
      const speed = (0.12 + 0.22 * frame.pixelsPerSecondFactor) * (0.5 + 0.5 * pseudoRandom(seed));
      const u = 1 - ((frame.time * speed + pseudoRandom(seed + 4.1)) % 1);
      const dx = hitX + u * stageW;
      const dy = kbTop + pseudoRandom(seed + 8.3) * (kbBottom - kbTop);
      const len = 8 + 26 * frame.energy;
      ctx.strokeStyle = hexToRgba(i % 2 === 0 ? style.stemColors.vocals : style.accentColor, dustAlpha * Math.sin(u * Math.PI));
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(dx, dy);
      ctx.lineTo(dx + len, dy);
      ctx.stroke();
    }
    ctx.restore();
  }

  // Subtle octave guide hairlines across the dark stage ONLY at C octave keys (zero clutter!)
  for (let m = minMidi; m <= maxMidi; m += 1) {
    if (m % 12 === 0) {
      const cy = midiToCenterY(m);
      ctx.strokeStyle = 'rgba(220, 234, 252, 0.065)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(hitX, cy + rowH * 0.5);
      ctx.lineTo(width - rightPad, cy + rowH * 0.5);
      ctx.stroke();
    }
  }

  // Subtle scrolling bar downbeat threads
  for (const b of scene.bars) {
    if (b.startTime < frame.time) continue;
    if (b.startTime > frame.time + lookAheadSec) break;
    const bx = timeToX(b.startTime);
    ctx.strokeStyle = b.isDropBar
      ? hexToRgba(style.accentColor, 0.28)
      : 'rgba(210, 226, 248, 0.045)';
    ctx.lineWidth = b.isDropBar ? 1.6 : 1;
    ctx.beginPath();
    ctx.moveTo(bx, kbTop);
    ctx.lineTo(bx, drumRowY + 16);
    ctx.stroke();
  }

  // Collect currently active bricks touching the keyboard (startTime <= t <= endTime)
  const activeKeyColors = new Map<number, { color: string; energy: number; role: string }>();
  const activeRoles = { lead: false, harmony: false, bass: false, drums: frame.kickImpulse > 0.2 || frame.snareImpulse > 0.2 };

  // 1) Draw Uniform Geometric Rounded-Rectangle Note Bricks (clipped strictly to x >= hitX)
  ctx.save();
  ctx.beginPath();
  ctx.rect(hitX, kbTop - 8, stageW + rightPad, kbBottom - kbTop + 16);
  ctx.clip();

  const roleDrawOrder: Record<string, number> = { harmony: 0, bass: 1, lead: 2 };
  const visibleBricks = scene.pianoBricks
    .filter((b) => b.endTime >= frame.time - 0.02 && b.startTime <= frame.time + lookAheadSec + 0.05 && b.midi >= minMidi && b.midi <= maxMidi)
    .sort((a, b) => (roleDrawOrder[a.role] ?? 0) - (roleDrawOrder[b.role] ?? 0));

  for (const brick of visibleBricks) {
    const isPlaying = frame.time >= brick.startTime && frame.time <= brick.endTime;
    if (isPlaying) {
      if (brick.role === 'lead') activeRoles.lead = true;
      else if (brick.role === 'harmony') activeRoles.harmony = true;
      else if (brick.role === 'bass') activeRoles.bass = true;

      const prev = activeKeyColors.get(brick.midi);
      if (!prev || brick.role === 'lead' || brick.energy > prev.energy) {
        activeKeyColors.set(brick.midi, { color: brick.color, energy: brick.energy, role: brick.role });
      }
    }

    const rawX0 = timeToX(brick.startTime);
    const rawX1 = timeToX(brick.endTime);
    const x0 = Math.max(hitX, rawX0);
    const x1 = Math.min(width - rightPad, rawX1);
    const w = x1 - x0;
    if (w < 2.2) continue;

    const cy = midiToCenterY(brick.midi);
    const hScale = brick.role === 'lead' ? 0.84 : brick.role === 'bass' ? 0.82 : 0.66;
    const bh = Math.max(5.5, rowH * hScale);
    const by = cy - bh * 0.5;
    const radius = Math.min(5, bh * 0.40);

    // Smooth right-edge entrance fade
    const distRight = (width - rightPad - x0) / Math.max(1, stageW);
    const enterFade = clamp(distRight / 0.06, 0, 1);
    const baseAlpha = (brick.role === 'harmony' ? 0.54 : 0.86) * enterFade;

    ctx.save();
    if (isPlaying) {
      ctx.shadowColor = brick.color;
      ctx.shadowBlur = (12 + 16 * frame.energy) * style.bloomIntensity;
    }

    fillRoundedRectPath(ctx, x0, by, w, bh, radius);
    const grad = ctx.createLinearGradient(x0, by, x0, by + bh);
    if (isPlaying) {
      grad.addColorStop(0, mixHexToWhiteRgba(brick.color, 0.58, Math.min(0.98, baseAlpha + 0.14)));
      grad.addColorStop(0.5, mixHexToWhiteRgba(brick.color, 0.28, Math.min(0.96, baseAlpha + 0.12)));
      grad.addColorStop(1, hexToRgba(brick.color, Math.min(0.94, baseAlpha + 0.1)));
    } else {
      grad.addColorStop(0, mixHexToWhiteRgba(brick.color, 0.22, baseAlpha));
      grad.addColorStop(1, hexToRgba(brick.color, baseAlpha * 0.78));
    }
    ctx.fillStyle = grad;
    ctx.fill();

    ctx.shadowBlur = 0;
    ctx.strokeStyle = isPlaying
      ? '#ffffff'
      : mixHexToWhiteRgba(brick.color, 0.45, Math.min(0.95, baseAlpha * 1.15));
    ctx.lineWidth = isPlaying ? 1.7 : 1.1;
    ctx.stroke();

    // Bright contact cap right where an active brick meets the piano key
    if (isPlaying) {
      const capW = Math.min(w, 10 + 14 * frame.energy);
      const capGrad = ctx.createLinearGradient(hitX, 0, hitX + capW, 0);
      capGrad.addColorStop(0, 'rgba(255, 255, 255, 0.92)');
      capGrad.addColorStop(1, 'rgba(255, 255, 255, 0)');
      ctx.fillStyle = capGrad;
      ctx.fillRect(hitX, by + 1, capW, bh - 2);
    }
    ctx.restore();
  }
  ctx.restore();

  // 2) Draw Sleek Vertical Piano Keyboard on the Left (White Keys + Black Keys + Live Key Ignition)
  // Subtle vertical contact edge glow line along hitX
  ctx.save();
  ctx.strokeStyle = 'rgba(210, 228, 252, 0.22)';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(hitX, kbTop);
  ctx.lineTo(hitX, kbBottom);
  ctx.stroke();

  // Pass 1: White keys (and full-row background slots)
  for (let m = minMidi; m <= maxMidi; m += 1) {
    const isBlack = BLACK_KEY_MODS.has(m % 12);
    if (isBlack) continue;
    const cy = midiToCenterY(m);
    // White keys expand slightly into adjacent black-key half-space for authentic piano look
    const ky = cy - rowH * 0.72;
    const kh = rowH * 1.44;
    const active = activeKeyColors.get(m);

    fillRoundedRectPath(ctx, kbLeft, ky + 0.6, kbWidth - 1, kh - 1.2, 3);
    if (active) {
      ctx.save();
      ctx.shadowColor = active.color;
      ctx.shadowBlur = 16 * style.bloomIntensity;
      const kg = ctx.createLinearGradient(kbLeft, 0, hitX, 0);
      kg.addColorStop(0, hexToRgba(active.color, 0.72));
      kg.addColorStop(1, mixHexToWhiteRgba(active.color, 0.75, 0.98));
      ctx.fillStyle = kg;
      ctx.fill();
      ctx.restore();
    } else {
      ctx.fillStyle = 'rgba(214, 226, 244, 0.14)';
      ctx.fill();
      ctx.strokeStyle = 'rgba(15, 20, 32, 0.75)';
      ctx.lineWidth = 1;
      ctx.stroke();
    }

    // Label C2, C3, C4, C5 cleanly on C keys
    if (m % 12 === 0) {
      const octave = Math.floor(m / 12) - 1;
      ctx.font = `600 ${Math.max(9, Math.min(11, Math.round(rowH * 0.62)))}px ${fontMono}`;
      ctx.fillStyle = active ? '#071019' : 'rgba(218, 230, 246, 0.45)';
      ctx.textBaseline = 'middle';
      ctx.fillText(`C${octave}`, kbLeft + 7, cy + 0.5);
    }
  }

  // Pass 2: Black keys layered cleanly on top
  const blackW = Math.round(kbWidth * 0.62);
  for (let m = minMidi; m <= maxMidi; m += 1) {
    if (!BLACK_KEY_MODS.has(m % 12)) continue;
    const cy = midiToCenterY(m);
    const kh = Math.max(5, rowH * 0.88);
    const ky = cy - kh * 0.5;
    const active = activeKeyColors.get(m);

    fillRoundedRectPath(ctx, kbLeft, ky, blackW, kh, 2.5);
    if (active) {
      ctx.save();
      ctx.shadowColor = active.color;
      ctx.shadowBlur = 15 * style.bloomIntensity;
      ctx.fillStyle = mixHexToWhiteRgba(active.color, 0.52, 0.98);
      ctx.fill();
      ctx.restore();
    } else {
      ctx.fillStyle = '#070a12';
      ctx.fill();
      ctx.strokeStyle = 'rgba(200, 218, 242, 0.18)';
      ctx.lineWidth = 0.9;
      ctx.stroke();
    }
  }
  ctx.restore();

  // 3) Synthesia Key-Contact Particle Fountains & Horizontal Light Flares
  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  for (const [midi, active] of activeKeyColors.entries()) {
    const cy = midiToCenterY(midi);
    const flareR = (22 + 34 * frame.energy) * (0.6 + 0.5 * active.energy);
    const fg = ctx.createRadialGradient(hitX, cy, 0, hitX, cy, flareR);
    fg.addColorStop(0, '#ffffff');
    fg.addColorStop(0.32, hexToRgba(active.color, 0.72));
    fg.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = fg;
    ctx.beginPath();
    ctx.arc(hitX, cy, flareR, 0, Math.PI * 2);
    ctx.fill();

    // Deterministic clean geometric particle sparks shooting off the lit piano key
    const pCount = active.role === 'lead' ? Math.round(4 + 7 * frame.energy) : Math.round(2 + 4 * frame.energy);
    for (let p = 0; p < pCount; p += 1) {
      const seed = midi * 37.1 + p * 19.3;
      const cycle = (frame.time * (2.2 + 1.8 * frame.energy) + pseudoRandom(seed)) % 1;
      const life = 1 - cycle;
      const angle = (pseudoRandom(seed + 2.7) - 0.5) * 1.45;
      const dist = cycle * (28 + 64 * frame.energy) * (0.6 + 0.6 * pseudoRandom(seed + 5.4));
      const px = hitX + Math.cos(angle) * dist;
      const py = cy + Math.sin(angle) * dist;
      const sz = (1.6 + 2.2 * frame.energy) * life;
      ctx.fillStyle = p % 3 === 0 ? hexToRgba('#ffffff', life * 0.9) : hexToRgba(active.color, life * 0.85);
      ctx.fillRect(px - sz * 0.5, py - sz * 0.5, sz, sz);
    }
  }
  ctx.restore();

  // 4) Bottom Dedicated Geometric Percussion Rail (Drums: Kick = Circle, Snare = Diamond)
  if (hasDrums) {
    ctx.save();
    const drumPulse = Math.max(frame.kickImpulse, frame.snareImpulse);
    // Left Drums Badge aligned with Piano Keyboard
    fillRoundedRectPath(ctx, kbLeft, drumRowY - 14, kbWidth - 1, 28, 6);
    ctx.fillStyle = drumPulse > 0.2
      ? hexToRgba(style.drumColors.kick, 0.28 + 0.4 * drumPulse)
      : 'rgba(214, 226, 244, 0.08)';
    ctx.fill();
    ctx.strokeStyle = drumPulse > 0.2 ? style.drumColors.snare : 'rgba(214, 226, 244, 0.22)';
    ctx.lineWidth = 1.1;
    ctx.stroke();

    ctx.font = `700 11px ${fontMono}`;
    ctx.fillStyle = drumPulse > 0.15 ? '#ffffff' : 'rgba(220, 232, 248, 0.72)';
    ctx.textBaseline = 'middle';
    ctx.fillText('DRUMS', kbLeft + 14, drumRowY + 0.5);

    // Subtle rail line
    ctx.strokeStyle = 'rgba(220, 234, 252, 0.10)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(hitX, drumRowY);
    ctx.lineTo(width - rightPad, drumRowY);
    ctx.stroke();

    // Geometric Receptor Diamond at (hitX, drumRowY)
    const dScale = 1 + 0.42 * drumPulse * style.punchGain;
    drawDiamondPath(ctx, hitX, drumRowY, 8 * dScale);
    ctx.fillStyle = drumPulse > 0.25 ? '#ffffff' : style.drumColors.snare;
    ctx.fill();

    if (drumPulse > 0.08) {
      ctx.save();
      ctx.globalCompositeOperation = 'lighter';
      drawDiamondPath(ctx, hitX, drumRowY, 10 + (1 - drumPulse) * (32 + 24 * frame.energy));
      ctx.strokeStyle = hexToRgba(style.drumColors.kick, drumPulse * 0.75);
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.restore();
    }

    // Incoming geometric Drum Gems (strictly circles and diamonds)
    ctx.beginPath();
    ctx.rect(hitX, drumRowY - 24, stageW + rightPad, 48);
    ctx.clip();
    const dIdx0 = upperBoundTimes(scene.drumHits, frame.time - 0.01);
    for (let i = dIdx0; i < scene.drumHits.length; i += 1) {
      const hit = scene.drumHits[i];
      if (hit.time > frame.time + lookAheadSec) break;
      const x = timeToX(hit.time);
      const enter = clamp((width - rightPad - x) / (stageW * 0.06), 0, 1);
      if (hit.lane === 'kick') {
        ctx.beginPath();
        ctx.arc(x, drumRowY, 7.2, 0, Math.PI * 2);
        ctx.fillStyle = hexToRgba(style.drumColors.kick, 0.9 * enter);
        ctx.fill();
        ctx.strokeStyle = hexToRgba('#ffffff', 0.75 * enter);
        ctx.lineWidth = 1.3;
        ctx.stroke();
      } else if (hit.lane === 'snare') {
        drawDiamondPath(ctx, x, drumRowY, 8.2);
        ctx.fillStyle = hexToRgba(style.drumColors.snare, 0.92 * enter);
        ctx.fill();
        ctx.strokeStyle = hexToRgba('#ffffff', 0.8 * enter);
        ctx.lineWidth = 1.2;
        ctx.stroke();
      } else {
        drawDiamondPath(ctx, x, drumRowY, 3.6);
        ctx.fillStyle = hexToRgba(style.drumColors.hi_hat, 0.55 * enter);
        ctx.fill();
      }
    }
    ctx.restore();
  }

  // 5) Piano roll title and active instruments
  ctx.save();
  const displayTitle = scene.title.length > 48 ? `${scene.title.slice(0, 46)}…` : scene.title;
  ctx.font = `600 ${Math.round(height * 0.021)}px ${fontSans}`;
  ctx.fillStyle = 'rgba(242, 247, 255, 0.88)';
  ctx.textBaseline = 'middle';
  ctx.fillText(displayTitle, kbLeft, headerY);

  const legendItems: { label: string; color: string; active: boolean; diamond?: boolean }[] = [
    { label: 'Vocals', color: style.stemColors.vocals, active: activeRoles.lead },
    { label: scene.harmonyLabel, color: style.stemColors.other, active: activeRoles.harmony },
    { label: 'Bass', color: style.stemColors.bass, active: activeRoles.bass },
    { label: 'Drums', color: style.drumColors.snare, active: activeRoles.drums, diamond: true },
  ];

  ctx.font = `600 ${Math.round(height * 0.015)}px ${fontSans}`;
  let cursorRight = width - rightPad;
  for (let i = legendItems.length - 1; i >= 0; i -= 1) {
    if (!scene.activeLanes.includes(STAGE_LANE_KEYS[i])) continue;
    const item = legendItems[i];
    const tw = ctx.measureText(item.label).width;
    const itemW = tw + 24;
    const ix = cursorRight - itemW;

    ctx.fillStyle = item.active ? '#ffffff' : 'rgba(210, 224, 242, 0.52)';
    ctx.fillText(item.label, ix + 18, headerY);

    if (item.diamond) {
      drawDiamondPath(ctx, ix + 7, headerY, item.active ? 6.5 : 5.5);
    } else {
      fillRoundedRectPath(ctx, ix + 1, headerY - 5, 12, 10, 3.5);
    }
    ctx.fillStyle = item.active ? item.color : hexToRgba(item.color, 0.55);
    ctx.fill();

    cursorRight = ix - 22;
  }
  ctx.restore();

  drawDropShockwaves(ctx, hitX + 36, (kbTop + kbBottom) * 0.5, Math.hypot(width, height) * 0.52, style, frame);
}

type CrystalShape = 'orb' | 'prism' | 'cushion' | 'pulse' | 'star' | 'pearl';

interface PositionedGem {
  note: StageRhythmNote;
  shape: CrystalShape;
  radius: number;
  x: number;
  tailX: number;
  halfWidth: number;
}

/** Spread rapid attacks without shrinking the note heads or changing their hit times. */
export function layoutRhythmGems(
  notes: readonly StageRhythmNote[],
  time: number,
  windowSeconds: number,
  receptorX: number,
  highwayWidth: number,
  scale: number,
): PositionedGem[] {
  const result: PositionedGem[] = [];
  const previous: (PositionedGem | undefined)[] = [];
  const velocity = highwayWidth / windowSeconds;
  for (const note of notes) {
    if (note.startTime > time + windowSeconds) break;
    const release = note.kind === 'hold' ? note.endTime : note.startTime;
    if (release < time - 0.5) continue;
    const shape = note.laneKey === 'drums'
      ? note.drumKind === 'kick' ? 'pulse' : note.drumKind === 'snare' ? 'star' : 'pearl'
      : note.laneKey === 'harmony' ? 'prism' : note.laneKey === 'bass' ? 'cushion' : 'orb';
    const radius = (note.kind === 'hold' ? (note.startTime <= time ? 27.5 : 24.5)
      : shape === 'star' ? 30.5 : shape === 'pulse' ? 28.5 : shape === 'pearl' ? 9.8 : 26) * scale;
    const halfWidth = radius * (shape === 'prism' ? 1.14 : shape === 'star' ? 1.24 : shape === 'cushion' ? 0.92 : 1);
    const prior = previous[note.laneIndex];
    const gem: PositionedGem = {
      note, shape, radius, halfWidth,
      x: receptorX + Math.max(0, note.startTime - time) * velocity,
      tailX: receptorX + (note.endTime - time) * velocity,
    };
    previous[note.laneIndex] = gem;
    if (release < time) continue;
    if (prior) {
      const separation = prior.halfWidth + halfWidth + 8 * scale;
      const releasedAt = prior.note.kind === 'hold' ? prior.note.endTime : prior.note.startTime;
      if (releasedAt >= time) {
        gem.x = Math.max(gem.x, prior.x + separation);
        prior.tailX = Math.min(prior.tailX, gem.x - halfWidth - 6 * scale);
      } else if (note.startTime > time) {
        // Close any extra spacing continuously between the two attacks.
        const remaining = (note.startTime - time) / (note.startTime - releasedAt);
        gem.x = Math.max(gem.x, receptorX + separation * remaining);
      }
    }
    result.push(gem);
  }
  return result;
}

const STAGE_LANE_KEYS: readonly StageRhythmLaneKey[] = ['vocals', 'harmony', 'bass', 'drums'];

function laneForInstrument(instrument: string): StageRhythmLaneKey {
  if (instrument === 'vocals' || instrument === 'bass' || instrument === 'drums') return instrument;
  return 'harmony';
}

function layerFrame(
  scene: StageScene,
  frame: StageFrameState,
  active: ReadonlySet<StageRhythmLaneKey> | null,
  options?: StageRenderOptions,
): StageFrameState {
  if (!active) return frame;
  const songLanes = scene.activeLanes ?? STAGE_LANE_KEYS;
  if (options?.deconstructFullMix || (songLanes.length > 0 && songLanes.every((lane) => active.has(lane)))) {
    if (!options?.deconstructBanner) return frame;
    const elapsed = Math.max(0, options.deconstructElapsed ?? 1);
    return {
      ...frame,
      section: 'chorus',
      energy: Math.max(0.86, frame.energy),
      pixelsPerSecondFactor: Math.max(2.2, frame.pixelsPerSecondFactor),
      dropShockwave: Math.max(frame.dropShockwave, Math.max(0, 1 - elapsed / 1.2)),
    };
  }

  const stemLevels: StageFrameState['stemLevels'] = {};
  const ranked = scene.tracks
    .filter((track) => active.has(laneForInstrument(track.instrument)))
    .map((track) => ({ color: track.color, level: frame.stemLevels[track.instrument] ?? 0 }))
    .sort((a, b) => b.level - a.level);
  for (const track of scene.tracks) {
    stemLevels[track.instrument] = active.has(laneForInstrument(track.instrument))
      ? frame.stemLevels[track.instrument] ?? 0
      : 0;
  }
  const meanPower = ranked.reduce((sum, entry) => sum + entry.level * entry.level, 0)
    / Math.max(1, ranked.length);
  const energy = ranked.length ? clamp(0.10 + 0.63 * Math.sqrt(meanPower), 0, 0.78) : 0.04;
  const drums = active.has('drums');
  return {
    ...frame,
    section: 'groove',
    energy,
    pixelsPerSecondFactor: 1 + 0.55 * energy,
    kickImpulse: drums ? frame.kickImpulse : 0,
    snareImpulse: drums ? frame.snareImpulse : 0,
    hihatImpulse: drums ? frame.hihatImpulse : 0,
    dropShockwave: 0,
    buildupCharge: 0,
    primaryColors: [
      ranked[0]?.color ?? scene.style.accentColor,
      ranked[1]?.color ?? ranked[0]?.color ?? scene.style.chargeColor,
    ],
    stemLevels,
  };
}

const PAPER = '#fff6e6';
const SERIF = 'Georgia, Cambria, serif';
const HUMANIST = '"Segoe UI", "Microsoft YaHei", sans-serif';
const TAU = Math.PI * 2;

function tint(a: string, b: string, t: number): string {
  const target = hexToRgbTuple(b);
  return '#' + hexToRgbTuple(a).map((v, i) =>
    Math.round(v + (target[i] - v) * t).toString(16).padStart(2, '0')).join('');
}

function hasCanvasSurface(): boolean {
  return typeof document !== 'undefined' || typeof OffscreenCanvas !== 'undefined';
}

function imageDims(image?: HTMLImageElement | ImageBitmap): { width: number; height: number } {
  if (!image) return { width: 0, height: 0 };
  const w = 'naturalWidth' in image ? image.naturalWidth : image.width;
  const h = 'naturalHeight' in image ? image.naturalHeight : image.height;
  return { width: w || 0, height: h || 0 };
}

const mistSprites = new Map<string, HTMLCanvasElement | OffscreenCanvas>();

function getMistSprite(color: string): HTMLCanvasElement | OffscreenCanvas | null {
  if (!hasCanvasSurface()) return null;
  let sprite = mistSprites.get(color);
  if (sprite) return sprite;
  const size = 96;
  const half = size / 2;
  const s = surface(size, size);
  const g = s.createRadialGradient(half, half, 0, half, half, half);
  g.addColorStop(0, hexToRgba(color, 1));
  g.addColorStop(0.38, hexToRgba(color, 0.55));
  g.addColorStop(1, hexToRgba(color, 0));
  s.fillStyle = g;
  s.fillRect(0, 0, size, size);
  sprite = s.canvas as HTMLCanvasElement | OffscreenCanvas;
  if (mistSprites.size > 96) mistSprites.clear();
  mistSprites.set(color, sprite);
  return sprite;
}

/** A feathered pool of light, with elliptical falloff and no hard contour. */
function mist(
  ctx: CanvasRenderingContext2D, x: number, y: number, rx: number, ry: number, color: string, alpha: number,
): void {
  if (alpha <= 0 || rx <= 0 || ry <= 0) return;
  const sprite = getMistSprite(color);
  if (sprite) {
    const prevAlpha = ctx.globalAlpha;
    ctx.globalAlpha = prevAlpha * alpha;
    ctx.drawImage(sprite, x - rx, y - ry, rx * 2, ry * 2);
    ctx.globalAlpha = prevAlpha;
    return;
  }
  ctx.save();
  ctx.translate(x, y);
  ctx.scale(rx, ry);
  const g = ctx.createRadialGradient(0, 0, 0, 0, 0, 1);
  g.addColorStop(0, hexToRgba(color, alpha));
  g.addColorStop(0.38, hexToRgba(color, alpha * 0.55));
  g.addColorStop(1, hexToRgba(color, 0));
  ctx.fillStyle = g;
  ctx.fillRect(-1, -1, 2, 2);
  ctx.restore();
}

function surface(w: number, h: number): CanvasRenderingContext2D {
  if (typeof document === 'undefined' && typeof OffscreenCanvas !== 'undefined') {
    return new OffscreenCanvas(w, h).getContext('2d') as unknown as CanvasRenderingContext2D;
  }
  const el = document.createElement('canvas');
  el.width = w;
  el.height = h;
  return el.getContext('2d')!;
}

function cover(ctx: CanvasRenderingContext2D, image: HTMLImageElement | ImageBitmap, w: number, h: number): void {
  const dims = imageDims(image);
  if (!dims.width || !dims.height) return;
  const scale = Math.max(w / dims.width, h / dims.height);
  const iw = dims.width * scale;
  const ih = dims.height * scale;
  ctx.drawImage(image, (w - iw) / 2, (h - ih) / 2, iw, ih);
}

function measureImageLuminance(image?: HTMLImageElement | ImageBitmap): number {
  const dims = imageDims(image);
  if (!image || !dims.width || !dims.height) return 0.35;
  const sample = surface(32, 32);
  cover(sample, image, 32, 32);
  const data = sample.getImageData(0, 0, 32, 32).data;
  let sum = 0;
  let weight = 0;
  for (let i = 0; i < data.length; i += 4) {
    const a = data[i + 3] / 255;
    if (a <= 0.05) continue;
    sum += (0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2]) / 255 * a;
    weight += a;
  }
  return weight > 0 ? clamp(sum / weight, 0, 1) : 0.35;
}

/** Balance album artwork visibility with foreground score legibility across dark and bright covers. */
export function roomExposure(artLum: number, hasImage: boolean, hasVinyl: boolean) {
  const lum = clamp(artLum, 0, 1);
  if (!hasImage) {
    return { scrimAlpha: 0.65, vinylAlpha: 0.26, labelDim: 0, labelGain: 1 };
  }
  const scrimAlpha = hasVinyl
    ? clamp(0.50 + lum * 0.32, 0.52, 0.78)
    : clamp(0.42 + lum * 0.32, 0.44, 0.72);
  const vinylAlpha = clamp(0.38 - lum * 0.18, 0.22, 0.38);
  const labelDim = clamp((lum - 0.32) * 0.40, 0, 0.26);
  const labelGain = clamp(1.10 - lum * 0.35, 1, 1.09);
  return { scrimAlpha, vinylAlpha, labelDim, labelGain };
}

// Bake real concentric grooves, runout and a crisp center cover label. Keep
// the key light stationary in the room while the pressed record turns beneath it.
function pressRecord(
  scene: StageScene,
  image?: HTMLImageElement | ImageBitmap,
  exposure = roomExposure(0.35, !!image, true),
): HTMLCanvasElement | OffscreenCanvas {
  const disc = surface(1024, 1024);
  const { primary, secondary } = scene.atmosphere;
  disc.translate(512, 512);
  const circle = (radius: number) => {
    disc.beginPath();
    disc.arc(0, 0, radius, 0, TAU);
  };
  circle(508);
  disc.fillStyle = '#09090d';
  disc.fill();
  disc.lineWidth = 3;
  disc.strokeStyle = hexToRgba(primary, 0.82);
  disc.stroke();
  const sheen = disc.createConicGradient(0, 0, 0);
  for (const [p, c] of [
    [0, '#0a0a0f'], [0.105, '#7e6d63'], [0.145, '#342e2d'], [0.24, '#0b0b10'],
    [0.44, '#27242c'], [0.54, '#0b0b0f'], [0.595, '#686062'], [0.65, '#131319'],
    [0.77, '#342f36'], [0.92, '#16141a'], [1, '#0a0a0f'],
  ] as const) sheen.addColorStop(p, c);
  circle(501);
  disc.fillStyle = sheen;
  disc.fill();
  for (let i = 254; i < 500; i += 3) {
    circle(i);
    disc.lineWidth = 0.7 + pseudoRandom(i * 3);
    disc.strokeStyle = hexToRgba(secondary, 0.11 + 0.30 * pseudoRandom(i));
    disc.stroke();
  }
  for (const i of [245, 252, 304, 355, 417, 470, 497]) {
    circle(i);
    disc.strokeStyle = '#080608';
    disc.lineWidth = 4;
    disc.stroke();
    disc.strokeStyle = hexToRgba(primary, 0.48);
    disc.lineWidth = 1.15;
    disc.stroke();
  }
  disc.save();
  circle(238);
  disc.clip();
  disc.fillStyle = primary;
  disc.fill();
  if (image) {
    disc.translate(-238, -238);
    disc.filter = `saturate(0.94) brightness(${exposure.labelGain.toFixed(2)})`;
    cover(disc, image, 476, 476);
    disc.filter = 'none';
    if (exposure.labelDim > 0.005) {
      disc.fillStyle = `rgba(8, 10, 16, ${exposure.labelDim.toFixed(3)})`;
      disc.fillRect(0, 0, 476, 476);
    }
  } else {
    mist(disc, 50, 160, 360, 270, secondary, 1);
  }
  disc.restore();
  circle(238);
  disc.lineWidth = 2.2;
  disc.strokeStyle = hexToRgba(primary, 0.56);
  disc.stroke();
  circle(13);
  disc.fillStyle = '#080608';
  disc.fill();
  disc.lineWidth = 2.2;
  disc.strokeStyle = hexToRgba(primary, 0.85);
  disc.stroke();
  return disc.canvas;
}

function prepareRoom(scene: StageScene, image?: HTMLImageElement | ImageBitmap) {
  const { primary, secondary, base, vinyl } = scene.atmosphere;
  const artLum = measureImageLuminance(image);
  const exposure = roomExposure(artLum, !!image, vinyl);
  const wash = surface(512, 288);
  wash.fillStyle = base;
  wash.fillRect(0, 0, 512, 288);
  if (image) {
    wash.save();
    wash.translate(-48, -27);
    wash.filter = vinyl ? 'blur(15px) saturate(0.98)' : 'blur(7px) saturate(0.96)';
    cover(wash, image, 608, 342);
    wash.restore();
  }
  // The same cloudy projections give songs without artwork a moving palette.
  mist(wash, 124, 45, 193, 178, primary, image ? 0.16 : 0.65);
  mist(wash, 358, 214, 218, 154, secondary, image ? 0.14 : 0.58);
  const grain = surface(192, 192);
  const noise = grain.createImageData(192, 192);
  for (let i = 0; i < noise.data.length; i += 4) {
    noise.data[i] = noise.data[i + 1] = noise.data[i + 2] = 255 * pseudoRandom(i + 57);
    noise.data[i + 3] = 255;
  }
  grain.putImageData(noise, 0, 0);
  const vig = surface(512, 288);
  const vignette = vig.createRadialGradient(512 * 0.56, 288 * 0.48, 288 * 0.20, 512 * 0.56, 288 * 0.48, 512 * 0.64);
  vignette.addColorStop(0, 'rgba(8, 8, 12, 0.08)');
  vignette.addColorStop(0.64, 'rgba(9, 8, 13, 0.26)');
  vignette.addColorStop(1, 'rgba(7, 6, 11, 0.68)');
  vig.fillStyle = vignette;
  vig.fillRect(0, 0, 512, 288);
  // Fold subtle film grain into the baked vignette pass to save a full-frame pattern blit.
  vig.globalAlpha = 0.022;
  vig.fillStyle = grain.createPattern(grain.canvas, 'repeat')!;
  vig.fillRect(0, 0, 512, 288);
  vig.globalAlpha = 1;

  let sheen: HTMLCanvasElement | null = null;
  if (vinyl) {
    const sh = surface(512, 512);
    sh.translate(256, 256);
    sh.beginPath();
    sh.arc(0, 0, 256 * 0.99, 0, TAU);
    sh.arc(0, 0, 256 * 0.468, 0, TAU, true);
    sh.clip();
    const light = sh.createConicGradient(-0.32, 0, 0);
    for (const i of [0, 0.5]) {
      light.addColorStop(i, hexToRgba(primary, 0));
      light.addColorStop(i + 0.16, hexToRgba(primary, 0));
      light.addColorStop(i + 0.225, hexToRgba(primary, 0.15));
      light.addColorStop(i + 0.253, hexToRgba(primary, 0.045));
      light.addColorStop(i + 0.33, hexToRgba(primary, 0));
    }
    light.addColorStop(1, hexToRgba(primary, 0));
    sh.fillStyle = light;
    sh.fillRect(-256, -256, 512, 512);
    sheen = sh.canvas;
  }

  const backdrop = surface(320, 180);
  const scrimFill = hexToRgba(tint(base, '#07080d', 0.50), exposure.scrimAlpha);
  const glowA = image ? tint(primary, base, 0.34) : tint(primary, '#c35721', 0.55);
  const glowB = image ? tint(secondary, base, 0.30) : tint(secondary, '#26506b', 0.55);

  return {
    image,
    prebaked: null as PrebakedRoomAssets | null,
    wash: wash.canvas as HTMLCanvasElement | OffscreenCanvas | ImageBitmap,
    vignette: vig.canvas as HTMLCanvasElement | OffscreenCanvas | ImageBitmap,
    backdrop,
    cachedFrame: null as CanvasRenderingContext2D | null,
    cachedW: 0,
    cachedH: 0,
    cachedStaticKey: '',
    staticChrome: null as CanvasRenderingContext2D | null,
    staticChromeKey: '',
    lastFrameT: -1e9,
    scrimFill,
    glowA,
    glowB,
    sheen: sheen as HTMLCanvasElement | OffscreenCanvas | ImageBitmap | null,
    exposure,
    record: (vinyl ? pressRecord(scene, image, exposure) : null) as HTMLCanvasElement | OffscreenCanvas | ImageBitmap | null,
    scaledRecord: null as HTMLCanvasElement | OffscreenCanvas | ImageBitmap | null,
    scaledRecordSize: 0,
  };
}

/** Pre-bake heavy static room textures (blurred wash, vinyl disc, sheen, vignette) once for sharing across workers. */
export function prepareRoomAssets(
  scene: StageScene,
  image: HTMLImageElement | ImageBitmap | undefined,
  targetHeight = 720,
): PrebakedRoomAssets | null {
  if (!hasCanvasSurface()) return null;
  const prepared = prepareRoom(scene, image);
  let record = prepared.record;
  if (record) {
    const targetSize = Math.min(1024, Math.max(256, Math.ceil(targetHeight * 0.96)));
    if (targetSize < 960) {
      const sr = surface(targetSize, targetSize);
      sr.drawImage(record, 0, 0, targetSize, targetSize);
      record = sr.canvas;
    }
  }
  return {
    wash: prepared.wash,
    vignette: prepared.vignette,
    sheen: prepared.sheen,
    record,
    exposure: prepared.exposure,
  };
}

// A temporary style override can rebuild scene.atmosphere every frame.
// The style object stays stable for backgrounds without artwork.
const rooms = new WeakMap<StageScene['atmosphere'] | StageStyleProfile, ReturnType<typeof prepareRoom>>();

function drawRoom(
  ctx: CanvasRenderingContext2D, scene: StageScene, frame: StageFrameState,
  w: number, h: number, t: number, rush: number, image?: HTMLImageElement | ImageBitmap,
  bakeOverlay?: { key: string; draw: (fc: CanvasRenderingContext2D) => void },
  prebaked?: PrebakedRoomAssets,
): boolean {
  const { primary, secondary, base } = scene.atmosphere;
  ctx.save();
  // Non-DOM canvas consumers can still draw the light, score and lyrics.
  const cacheKey = image || scene.atmosphere.hasImage || prebaked ? scene.atmosphere : scene.style;
  let room = rooms.get(cacheKey);
  if (hasCanvasSurface() && prebaked && (!room || room.prebaked !== prebaked)) {
    const exp = prebaked.exposure;
    const targetSize = Math.min(1024, Math.max(256, Math.ceil(h * 0.96)));
    room = {
      image,
      prebaked,
      wash: prebaked.wash,
      vignette: prebaked.vignette,
      backdrop: surface(320, 180),
      cachedFrame: null,
      cachedW: 0,
      cachedH: 0,
      cachedStaticKey: '',
      staticChrome: null,
      staticChromeKey: '',
      lastFrameT: -1e9,
      scrimFill: hexToRgba(tint(base, '#07080d', 0.50), exp.scrimAlpha),
      glowA: scene.atmosphere.hasImage ? tint(primary, base, 0.34) : tint(primary, '#c35721', 0.55),
      glowB: scene.atmosphere.hasImage ? tint(secondary, base, 0.30) : tint(secondary, '#26506b', 0.55),
      sheen: prebaked.sheen,
      exposure: exp,
      record: prebaked.record,
      scaledRecord: prebaked.record,
      scaledRecordSize: prebaked.record ? targetSize : 0,
    };
    rooms.set(cacheKey, room);
  } else if (hasCanvasSurface() && !prebaked &&
      (!room || room.image !== image || !!room.record !== scene.atmosphere.vinyl)) {
    room = prepareRoom(scene, image);
    rooms.set(cacheKey, room);
  }
  const exposure = room?.exposure ?? roomExposure(0.35, !!image, scene.atmosphere.vinyl);
  const pulse = frame.energy * 0.6 + frame.downbeatImpulse * 0.13 + frame.kickImpulse * 0.12;
  const staticKey = bakeOverlay ? bakeOverlay.key : '';
  let bakedStatic = false;
  if (room) {
    // Bake 0 Hz static score chrome (icons, titles, staves, keybed) once per layout/mask.
    if (bakeOverlay && (room.staticChromeKey !== staticKey || !room.staticChrome || room.cachedW !== w || room.cachedH !== h)) {
      if (!room.staticChrome || room.staticChrome.canvas.width !== w || room.staticChrome.canvas.height !== h) {
        room.staticChrome = surface(w, h);
      } else {
        room.staticChrome.clearRect(0, 0, w, h);
      }
      room.staticChrome.save();
      bakeOverlay.draw(room.staticChrome);
      room.staticChrome.restore();
      room.staticChromeKey = staticKey;
    }
    // Composite slow-moving backdrop, spinning vinyl, ambient dust, top scrim, and cached
    // static chrome at ~5 Hz into a 1:1 cache so intermediate frames do one unscaled blit.
    if (!room.cachedFrame || room.cachedW !== w || room.cachedH !== h
        || room.cachedStaticKey !== staticKey || Math.abs(t - room.lastFrameT) >= 0.20) {
      room.lastFrameT = t;
      room.cachedStaticKey = staticKey;
      if (!room.cachedFrame || room.cachedW !== w || room.cachedH !== h) {
        room.cachedFrame = surface(w, h);
        room.cachedW = w;
        room.cachedH = h;
      }
      const bg = room.backdrop;
      const bw = bg.canvas.width;
      const bh = bg.canvas.height;
      const drift = Math.sin(t * 0.125);
      bg.globalAlpha = 1;
      bg.fillStyle = base;
      bg.fillRect(0, 0, bw, bh);
      bg.globalAlpha = 0.94;
      bg.drawImage(room.wash, bw * (-0.10 + 0.065 * drift), bh * (-0.10 + 0.07 * Math.cos(t * 0.19)), bw * 1.2, bh * 1.2);
      bg.globalAlpha = (image && !room.record ? 0.14 : 0.24) + 0.03 * Math.sin(t * 0.35);
      bg.drawImage(room.wash, bw * (-0.38 - 0.26 * drift), bh * (-0.42 + 0.27 * Math.sin(t * 0.11)), bw * 1.8, bh * 1.8);
      bg.globalAlpha = 1;
      bg.fillStyle = room.scrimFill;
      bg.fillRect(0, 0, bw, bh);
      mist(bg, bw * (0.28 + 0.09 * Math.cos(t * 0.21)), -bh * 0.05, bw * 0.34, bh * 0.95,
        room.glowA, 0.17 + rush * 0.055 + pulse * 0.038);
      mist(bg, bw * (0.51 + 0.12 * Math.cos(t * 0.14)), bh * 1.06, bw * 0.42, bh * 0.72,
        room.glowA, 0.13 + rush * 0.04);
      mist(bg, bw * (0.81 + 0.07 * Math.sin(t * 0.13)), bh * 0.74, bw * 0.45, bh * 0.87,
        room.glowB, 0.20);
      bg.drawImage(room.vignette, 0, 0, bw, bh);
      if (room.record) {
        const br = bh * (0.469 + 0.005 * Math.sin(t * 0.8) + 0.003 * pulse);
        mist(bg, bw * 0.754 - br * 0.14, bh * 0.512 + br * 0.1, br * 1.20, br * 1.14, '#050408', 0.44);
      }

      const fc = room.cachedFrame;
      fc.globalAlpha = 1;
      fc.drawImage(bg.canvas, 0, 0, w, h);
      if (room.record) {
        const r = h * (0.469 + 0.005 * Math.sin(t * 0.8) + 0.003 * pulse);
        const targetSize = Math.min(1024, Math.max(256, Math.ceil(h * 0.96)));
        if (!room.scaledRecord || Math.abs(room.scaledRecordSize - targetSize) > 24) {
          if (targetSize >= 960) {
            room.scaledRecord = room.record;
          } else {
            const sr = surface(targetSize, targetSize);
            sr.drawImage(room.record, 0, 0, targetSize, targetSize);
            room.scaledRecord = sr.canvas;
          }
          room.scaledRecordSize = targetSize;
        }
        fc.save();
        fc.translate(w * 0.754, h * 0.512);
        fc.save();
        fc.rotate(t * TAU / 90 - 0.25);
        fc.globalAlpha = clamp(exposure.vinylAlpha + pulse * 0.025, 0.21, 0.42);
        fc.drawImage(room.scaledRecord, -r, -r, r * 2, r * 2);
        fc.restore();
        if (room.sheen) {
          fc.drawImage(room.sheen, -r, -r, r * 2, r * 2);
        }
        fc.restore();
      }
      // Bake the 48 slow ambient dust motes into the 8 Hz room frame.
      for (let i = 0; i < 48; i++) {
        const seed = 36.3 * i + 0.71;
        const depth = pseudoRandom(seed);
        const near = i % 7 === 1;
        const u = (pseudoRandom(seed + 5) + t * 0.007 * (0.4 + depth)) % 1;
        const x = (1 - u) * w;
        const y = h * (pseudoRandom(seed + 12) + 0.042 * Math.sin(seed + t * 0.41));
        const a = Math.sin(u * Math.PI) * (0.64 + 0.36 * Math.sin(seed + t * 1.37));
        if (a < 0.03) continue;
        const r = h / 1080 * (near ? 22 + 56 * depth : 1.8 + 5.6 * depth);
        const c = i % 4 === 0 ? secondary : '#ffcb87';
        mist(fc, x, y, r, r, c, a * (near ? 0.12 : 0.49));
        if (near) mist(fc, x, y, r * 0.52, r * 0.52, c, a * 0.10);
      }
      const shadeH = 140 * Math.min(w / 1920, h / 1080);
      const shade = fc.createLinearGradient(0, 0, 0, shadeH);
      shade.addColorStop(0, 'rgba(10, 8, 14, 0.44)');
      shade.addColorStop(0.55, 'rgba(10, 8, 14, 0.22)');
      shade.addColorStop(1, 'rgba(10, 8, 14, 0)');
      fc.fillStyle = shade;
      fc.fillRect(0, 0, w, shadeH);
      if (bakeOverlay && room.staticChrome) {
        fc.drawImage(room.staticChrome.canvas, 0, 0);
      }
    }
    ctx.drawImage(room.cachedFrame.canvas, 0, 0);
    bakedStatic = !!bakeOverlay;
    // Keep fast chorus wind streaks animated at full frame rate.
    if (rush > 0.01) {
      for (let i = 48; i < 72; i++) {
        const seed = 36.3 * i + 0.71;
        const depth = pseudoRandom(seed);
        const near = i % 7 === 1;
        const u = (pseudoRandom(seed + 5) + t * 0.18 * (0.4 + depth)) % 1;
        const x = (1 - u) * w;
        const y = h * (pseudoRandom(seed + 12) + 0.042 * Math.sin(seed + t * 0.41));
        const a = Math.sin(u * Math.PI) * (0.64 + 0.36 * Math.sin(seed + t * 1.37)) * rush;
        if (a < 0.03) continue;
        const r = h / 1080 * (near ? 22 + 56 * depth : 1.8 + 5.6 * depth);
        const c = i % 4 === 0 ? secondary : '#ffcb87';
        mist(ctx, x, y, r * 1.8, r, c, a * (near ? 0.12 : 0.49));
        if (near) mist(ctx, x, y, r * 0.52, r * 0.52, c, a * 0.10);
      }
    }
  } else {
    ctx.fillStyle = base;
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = hexToRgba(tint(base, '#07080d', 0.50), exposure.scrimAlpha);
    ctx.fillRect(0, 0, w, h);
    const glowA = image ? tint(primary, base, 0.34) : tint(primary, '#c35721', 0.55);
    const glowB = image ? tint(secondary, base, 0.30) : tint(secondary, '#26506b', 0.55);
    mist(ctx, w * (0.28 + 0.09 * Math.cos(t * 0.21)), -h * 0.05, w * 0.34, h * 0.95,
      glowA, 0.17 + rush * 0.055 + pulse * 0.038);
    mist(ctx, w * (0.51 + 0.12 * Math.cos(t * 0.14)), h * 1.06, w * 0.42, h * 0.72,
      glowA, 0.13 + rush * 0.04);
    mist(ctx, w * (0.81 + 0.07 * Math.sin(t * 0.13)), h * 0.74, w * 0.45, h * 0.87,
      glowB, 0.20);
    const vignette = ctx.createRadialGradient(w * 0.56, h * 0.48, h * 0.20, w * 0.56, h * 0.48, w * 0.64);
    vignette.addColorStop(0, 'rgba(8, 8, 12, 0.08)');
    vignette.addColorStop(0.64, 'rgba(9, 8, 13, 0.26)');
    vignette.addColorStop(1, 'rgba(7, 6, 11, 0.68)');
    ctx.fillStyle = vignette;
    ctx.fillRect(0, 0, w, h);
    for (let i = 0; i < 72; i++) {
      const seed = 36.3 * i + 0.71;
      const depth = pseudoRandom(seed);
      const near = i % 7 === 1;
      const wind = i >= 48;
      const u = (pseudoRandom(seed + 5) + t * (wind ? 0.18 : 0.007) * (0.4 + depth)) % 1;
      const x = (1 - u) * w;
      const y = h * (pseudoRandom(seed + 12) + 0.042 * Math.sin(seed + t * 0.41));
      const a = Math.sin(u * Math.PI) * (0.64 + 0.36 * Math.sin(seed + t * 1.37)) * (wind ? rush : 1);
      if (a < 0.03) continue;
      const r = h / 1080 * (near ? 22 + 56 * depth : 1.8 + 5.6 * depth);
      const c = i % 4 === 0 ? secondary : '#ffcb87';
      mist(ctx, x, y, r * (wind ? 1.8 : 1), r, c, a * (near ? 0.12 : 0.49));
      if (near) mist(ctx, x, y, r * 0.52, r * 0.52, c, a * 0.10);
    }
  }
  ctx.restore();
  return bakedStatic;
}

function smooth(x: number): number {
  const k = x >= 1 ? 1 : clamp(x, 0, 1);
  return k * k * (3 - 2 * k);
}

const CORAL = '#F06449';
const LIGHT_CORAL = '#FFB39F';
const LABELS = { vocals: 'Vocals', bass: 'Bass', drums: 'Drums' } as const;
const VOICES: readonly StageVoice[] = ['vocals', 'harmony', 'bass'];

function laneTitle(scene: StageScene, key: StageRhythmLaneKey) {
  return key === 'harmony' ? scene.harmonyLabel : LABELS[key];
}

function pigments(expanded: boolean) {
  return { vocals: '#F7D69B', harmony: expanded ? '#F6D294' : '#F0A88D', bass: '#9BC9E8', drums: PAPER };
}

const EXPANDED_INSTRUMENT_COLORS: Partial<Record<StageInstrumentTag, string>> = {
  piano: '#F6D294',
  keys: '#EAC489',
  violin: '#EE937C',
  strings: '#EE937C',
  cello: '#8AC0DE',
  bass: '#9BC9E8',
  guitar: '#E8A074',
  synth: '#ABB8E8',
  brass: '#E5B86B',
  winds: '#8ECBB9',
  vocals: '#F7D69B',
  harmony: '#F6D294',
};

function noteColor(note: VoiceNote, colors: Pigments, expanded: boolean): string {
  if (expanded && note.instrumentTag && EXPANDED_INSTRUMENT_COLORS[note.instrumentTag]) {
    return EXPANDED_INSTRUMENT_COLORS[note.instrumentTag]!;
  }
  return colors[note.lane];
}

export function editorialLayout(lanes: readonly StageRhythmLaneKey[], width: number, height: number) {
  const u = Math.min(width / 1920, height / 1080);
  const expanded = !lanes.includes('drums') && !lanes.includes('vocals') && lanes.length > 0;
  const visible = STAGE_LANE_KEYS.filter(lane => lanes.includes(lane));
  const keyTop = height - (expanded ? 185 : 120) * u;
  const keyBottom = height - (expanded ? 60 : 32) * u;
  const waterfallTop = expanded ? 182 * u : keyTop - 159 * u;
  const left = width * 0.149;
  const right = width * 0.969;
  const receptorX = left + 0.175 * (right - left);
  const top = 112 * u;
  const bottom = waterfallTop - 26 * u;
  const rowHeight = (bottom - top) / Math.max(1, visible.length);
  const rows = STAGE_LANE_KEYS.map(lane => {
    const index = visible.indexOf(lane);
    if (expanded || index < 0) return 0;
    const textSpace = lane === 'harmony' || lane === 'vocals' ? 27 : 0;
    return top + (index + 0.5) * rowHeight + textSpace * u;
  });
  const staffHeight = Math.min(82 * u, rowHeight * 0.44);
  return { u, expanded, left, right, receptorX, top, bottom, rows, staffHeight, waterfallTop, keyTop, keyBottom,
    lyricY: rows[0] - 80 * u, chordY: expanded ? 143 * u : rows[1] - 80 * u,
    keyLeft: width * 0.031, keyRight: right };
}

type ScoreLayout = ReturnType<typeof editorialLayout>;
type Pigments = ReturnType<typeof pigments>;

const CHORUS_SPEED = 2 / 1.4;

/** Integral of the velocity ramp. Evaluating both ends of the interval
 * keeps the cursor exact and prevents previews moving backwards at a drop. */
export function scoreClock(time: number, drop: number, speed = CHORUS_SPEED): number {
  const ramp = 1.8;
  const q = (time - drop) / ramp + 0.78;
  if (q <= 0) return time;
  return time + (speed - 1) * ramp * (q >= 1 ? q - 0.5 : q ** 3 * (1 - 0.5 * q));
}

export function scoreMotion(scene: StageScene, frame: StageFrameState, options?: StageRenderOptions) {
  const time = frame.time;
  const span = 2 * scene.barSeconds;
  const soloWaterfall = !scene.activeLanes.includes('drums') && !scene.activeLanes.includes('vocals') && scene.activeLanes.length > 0;
  const verticalRush = soloWaterfall ? 1.45 : 2.3;
  if (options?.deconstructBanner) {
    const verticalSpeed = options.deconstructFullMix ? (soloWaterfall ? 1.25 : 1.42) : 1;
    return { horizontal: (at: number) => (at - time) / span,
      distance: (at: number) => (at - time) * verticalSpeed, rush: (verticalSpeed - 1) / 1.3 };
  }
  const drop = options?.showcaseDrop ?? scene.dropTimes.find(d => d >= time - 12 && d <= time + 8);
  if (drop === undefined) {
    const chorus = frame.section === 'chorus';
    return { horizontal: (at: number) => (at - time) * (chorus ? CHORUS_SPEED : 1) / span,
      distance: (at: number) => (at - time) * (chorus ? verticalRush : 1), rush: chorus ? 1 : 0 };
  }
  const origin = scoreClock(time, drop);
  const verticalOrigin = scoreClock(time, drop, verticalRush);
  return {
    horizontal: (at: number) => (scoreClock(at, drop) - origin) / span,
    distance: (at: number) => scoreClock(at, drop, verticalRush) - verticalOrigin,
    rush: smooth((time - drop) / 1.8 + 0.78),
  };
}

type Motion = ReturnType<typeof scoreMotion>;

/** One short intertitle, with the layer entry taking priority over any
 * producer cue in the source section that is being looped. */
export function stageSubtitle(scene: StageScene, time: number, options?: StageRenderOptions) {
  let text: string;
  let age: number;
  let duration = 2.25;
  if (options?.deconstructBanner) {
    text = options.deconstructBanner.replace(/^\d+\/\d+\s*·\s*/, '');
    age = options.deconstructElapsed ?? 1;
  } else {
    const cues = scene.arrangementCues;
    const i = upperBoundTimes(cues, time) - 1;
    if (i < 0) return null;
    text = cues[i].label;
    age = time - cues[i].time;
    if (cues[i + 1]) duration = Math.min(duration, cues[i + 1].time - cues[i].time);
  }
  if (age <= 0 || age >= duration) return null;
  const alpha = smooth(Math.min(age / 0.25, (duration - age) / 0.46)) * (options?.handoffVisibility ?? 1);
  return alpha > 0.001 ? { text, alpha } : null;
}

function triangle(ctx: CanvasRenderingContext2D, x: number, y: number, half: number, color: string) {
  ctx.beginPath();
  ctx.moveTo(x - half, y);
  ctx.lineTo(x + half, y);
  ctx.lineTo(x, y + half * 1.08);
  ctx.closePath();
  ctx.fillStyle = color;
  ctx.fill();
}

function nearestBeatTime(beats: readonly number[], target: number): number | null {
  if (!beats.length) return null;
  let lo = 0;
  let hi = beats.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (beats[mid] <= target) lo = mid + 1;
    else hi = mid;
  }
  const before = lo > 0 ? beats[lo - 1] : undefined;
  const after = lo < beats.length ? beats[lo] : undefined;
  if (before === undefined) return after ?? null;
  if (after === undefined) return before;
  return Math.abs(target - before) <= Math.abs(after - target) ? before : after;
}

/** Return the exact timestamps of beats 1..meter inside a measure, snapping to measured beats when present. */
export function measureBeats(
  bar: { start: number; end: number },
  beats: readonly number[],
  meter: number,
): number[] {
  const count = Math.max(1, Math.round(meter));
  const span = Math.max(0.05, bar.end - bar.start);
  const step = span / count;
  const tolerance = Math.max(0.025, Math.min(0.18, step * 0.38));
  const anchors = [bar.start];
  for (let k = 1; k < count; k += 1) {
    const target = bar.start + step * k;
    const measured = nearestBeatTime(beats, target);
    const minT = anchors[k - 1] + step * 0.28;
    const maxT = bar.end - step * (count - k) * 0.28;
    anchors.push(measured !== null && measured >= minT && measured <= maxT && Math.abs(measured - target) <= tolerance
      ? measured
      : target);
  }
  return anchors;
}

/** Return the active 1-based beat index and normalized phase locked to the visible measure grid. */
export function liveBeatState(scene: StageScene, time: number): { beat: number; phase: number } {
  const measures = scene.measures;
  let active = measures[0];
  let lo = 0;
  let hi = measures.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (measures[mid].start <= time) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0) active = measures[lo - 1];
  if (!active || active.end <= active.start) {
    return { beat: 1, phase: 0 };
  }
  const anchors = measureBeats(active, scene.beats, scene.meter);
  let idx = 0;
  for (let i = 1; i < anchors.length; i += 1) {
    if (anchors[i] <= time + 1e-4) idx = i;
    else break;
  }
  const start = anchors[idx];
  const end = anchors[idx + 1] ?? active.end;
  const phase = clamp((time - start) / Math.max(0.06, end - start), 0, 1);
  return { beat: idx + 1, phase };
}

/** Draw a minimalist vector instrument icon in the lane's signature color. */
function drawInstrumentIcon(
  ctx: CanvasRenderingContext2D,
  label: string,
  cx: number,
  cy: number,
  size: number,
  color: string,
): void {
  const s = size * 0.5;
  ctx.save();
  ctx.translate(cx, cy);
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  if (label === 'Vocals') {
    // Sleek studio condenser microphone
    fillRoundedRectPath(ctx, -s * 0.34, -s * 0.88, s * 0.68, s * 1.02, s * 0.34);
    ctx.fill();
    ctx.lineWidth = Math.max(1.4, size * 0.085);
    ctx.beginPath();
    ctx.arc(0, -s * 0.24, s * 0.56, 0.12 * Math.PI, 0.88 * Math.PI);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(0, s * 0.32);
    ctx.lineTo(0, s * 0.78);
    ctx.moveTo(-s * 0.36, s * 0.78);
    ctx.lineTo(s * 0.36, s * 0.78);
    ctx.stroke();
  } else if (label === 'Guitar') {
    // Tilted acoustic/electric guitar silhouette
    ctx.rotate(-Math.PI * 0.23);
    ctx.beginPath();
    ctx.arc(-s * 0.30, s * 0.17, s * 0.48, 0, TAU);
    ctx.arc(s * 0.12, s * 0.04, s * 0.33, 0, TAU);
    ctx.fill();
    ctx.lineWidth = Math.max(2.0, size * 0.13);
    ctx.beginPath();
    ctx.moveTo(s * 0.26, -s * 0.04);
    ctx.lineTo(s * 0.90, -s * 0.35);
    ctx.stroke();
    // Dark sound hole dot + headstock tip
    ctx.fillStyle = '#120e16';
    ctx.beginPath();
    ctx.arc(-s * 0.18, s * 0.12, s * 0.14, 0, TAU);
    ctx.fill();
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(s * 0.92, -s * 0.36, s * 0.14, 0, TAU);
    ctx.fill();
  } else if (label === 'Piano' || label === 'Keys') {
    // Minimalist grand piano keybed (white keys + 2 recessed black keys)
    const w = s * 1.62;
    const h = s * 1.24;
    ctx.lineWidth = Math.max(1.5, size * 0.08);
    fillRoundedRectPath(ctx, -w / 2, -h / 2, w, h, s * 0.18);
    ctx.fill();
    // Dark key slits & upper black keys cut cleanly into the colored keybed
    ctx.fillStyle = '#14111a';
    const kw = w / 3;
    ctx.fillRect(-w / 2 + kw - s * 0.04, -h / 2, s * 0.08, h);
    ctx.fillRect(-w / 2 + kw * 2 - s * 0.04, -h / 2, s * 0.08, h);
    fillRoundedRectPath(ctx, -w / 2 + kw - s * 0.17, -h / 2, s * 0.34, h * 0.58, s * 0.06);
    ctx.fill();
    fillRoundedRectPath(ctx, -w / 2 + kw * 2 - s * 0.17, -h / 2, s * 0.34, h * 0.58, s * 0.06);
    ctx.fill();
  } else if (label === 'Synth') {
    // Crisp synthesizer wave icon
    ctx.lineWidth = Math.max(1.8, size * 0.10);
    ctx.beginPath();
    ctx.moveTo(-s * 0.84, s * 0.16);
    ctx.lineTo(-s * 0.42, -s * 0.56);
    ctx.lineTo(s * 0.02, s * 0.56);
    ctx.lineTo(s * 0.44, -s * 0.56);
    ctx.lineTo(s * 0.84, s * 0.16);
    ctx.stroke();
    for (const px of [-s * 0.84, s * 0.84]) {
      ctx.beginPath();
      ctx.arc(px, s * 0.16, s * 0.14, 0, TAU);
      ctx.fill();
    }
  } else if (label === 'Violin' || label === 'Strings') {
    // Tilted violin body with f-hole accent and sleek diagonal bow
    ctx.rotate(-Math.PI * 0.22);
    ctx.beginPath();
    ctx.arc(-s * 0.30, s * 0.14, s * 0.42, 0, TAU);
    ctx.arc(s * 0.14, s * 0.04, s * 0.30, 0, TAU);
    ctx.fill();
    ctx.lineWidth = Math.max(1.8, size * 0.11);
    ctx.beginPath();
    ctx.moveTo(s * 0.28, -s * 0.02);
    ctx.lineTo(s * 0.86, -s * 0.26);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(s * 0.90, -s * 0.28, s * 0.11, 0, TAU);
    ctx.fill();
    ctx.strokeStyle = '#14111a';
    ctx.lineWidth = Math.max(1.1, size * 0.06);
    ctx.beginPath();
    ctx.moveTo(-s * 0.18, s * 0.02);
    ctx.lineTo(-s * 0.14, s * 0.26);
    ctx.stroke();
    ctx.strokeStyle = color;
    ctx.lineWidth = Math.max(1.3, size * 0.065);
    ctx.beginPath();
    ctx.moveTo(-s * 0.72, -s * 0.56);
    ctx.lineTo(s * 0.58, s * 0.68);
    ctx.stroke();
  } else if (label === 'Cello') {
    // Upright cello body with signature endpin foot and angled bow
    ctx.beginPath();
    ctx.ellipse(0, s * 0.16, s * 0.44, s * 0.38, 0, 0, TAU);
    ctx.ellipse(0, -s * 0.22, s * 0.30, s * 0.26, 0, 0, TAU);
    ctx.fill();
    ctx.lineWidth = Math.max(1.7, size * 0.10);
    ctx.beginPath();
    ctx.moveTo(0, -s * 0.44);
    ctx.lineTo(0, -s * 0.88);
    ctx.moveTo(0, s * 0.52);
    ctx.lineTo(0, s * 0.88);
    ctx.stroke();
    ctx.fillStyle = '#14111a';
    ctx.fillRect(-s * 0.14, s * 0.06, s * 0.28, s * 0.09);
    ctx.lineWidth = Math.max(1.3, size * 0.065);
    ctx.beginPath();
    ctx.moveTo(-s * 0.72, s * 0.42);
    ctx.lineTo(s * 0.72, -s * 0.18);
    ctx.stroke();
  } else if (label === 'Brass') {
    // Horizontal trumpet with flared bell and vertical valves
    ctx.lineWidth = Math.max(1.7, size * 0.10);
    ctx.beginPath();
    ctx.moveTo(-s * 0.82, s * 0.08);
    ctx.lineTo(s * 0.40, s * 0.08);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(s * 0.32, s * 0.02);
    ctx.lineTo(s * 0.86, -s * 0.42);
    ctx.lineTo(s * 0.86, s * 0.54);
    ctx.lineTo(s * 0.32, s * 0.14);
    ctx.closePath();
    ctx.fill();
    fillRoundedRectPath(ctx, -s * 0.36, -s * 0.28, s * 0.46, s * 0.56, s * 0.12);
    ctx.fill();
    ctx.strokeStyle = '#14111a';
    ctx.lineWidth = Math.max(1.1, size * 0.06);
    ctx.beginPath();
    ctx.moveTo(-s * 0.20, -s * 0.24);
    ctx.lineTo(-s * 0.20, s * 0.24);
    ctx.moveTo(-s * 0.04, -s * 0.24);
    ctx.lineTo(-s * 0.04, s * 0.24);
    ctx.stroke();
  } else if (label === 'Winds') {
    // Sleek diagonal clarinet / flute silhouette with tone-hole dots
    ctx.rotate(-Math.PI * 0.24);
    fillRoundedRectPath(ctx, -s * 0.84, -s * 0.14, s * 1.48, s * 0.28, s * 0.12);
    ctx.fill();
    ctx.beginPath();
    ctx.moveTo(s * 0.54, -s * 0.14);
    ctx.lineTo(s * 0.88, -s * 0.34);
    ctx.lineTo(s * 0.88, s * 0.34);
    ctx.lineTo(s * 0.54, s * 0.14);
    ctx.closePath();
    ctx.fill();
    ctx.fillStyle = '#14111a';
    for (const dx of [-s * 0.38, -s * 0.08, s * 0.22]) {
      ctx.beginPath();
      ctx.arc(dx, 0, s * 0.075, 0, TAU);
      ctx.fill();
    }
  } else if (label === 'Bass') {
    // Classic bass clef (F-clef) with twin dots — distinct from Guitar & iconic for piano/rock
    ctx.lineWidth = Math.max(1.8, size * 0.11);
    ctx.beginPath();
    ctx.arc(-s * 0.24, -s * 0.26, s * 0.18, 0, TAU);
    ctx.fill();
    ctx.beginPath();
    ctx.moveTo(-s * 0.28, -s * 0.34);
    ctx.bezierCurveTo(-s * 0.34, -s * 0.84, s * 0.42, -s * 0.84, s * 0.36, -s * 0.14);
    ctx.bezierCurveTo(s * 0.32, s * 0.34, -s * 0.12, s * 0.62, -s * 0.54, s * 0.78);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(s * 0.66, -s * 0.32, s * 0.12, 0, TAU);
    ctx.arc(s * 0.66, s * 0.12, s * 0.12, 0, TAU);
    ctx.fill();
  } else if (label === 'Drums') {
    // Snare drum body + crossed drumsticks
    ctx.lineWidth = Math.max(1.5, size * 0.085);
    ctx.beginPath();
    ctx.moveTo(-s * 0.66, -s * 0.76);
    ctx.lineTo(s * 0.56, -s * 0.16);
    ctx.moveTo(s * 0.66, -s * 0.76);
    ctx.lineTo(-s * 0.56, -s * 0.16);
    ctx.stroke();
    fillRoundedRectPath(ctx, -s * 0.68, -s * 0.06, s * 1.36, s * 0.82, s * 0.22);
    ctx.fill();
    ctx.strokeStyle = '#14111a';
    ctx.lineWidth = Math.max(1.2, size * 0.065);
    ctx.beginPath();
    ctx.moveTo(-s * 0.62, s * 0.16);
    ctx.lineTo(s * 0.62, s * 0.16);
    ctx.moveTo(-s * 0.36, s * 0.18);
    ctx.lineTo(-s * 0.16, s * 0.70);
    ctx.moveTo(s * 0.36, s * 0.18);
    ctx.lineTo(s * 0.16, s * 0.70);
    ctx.stroke();
  } else {
    // Harmony: clean beamed eighth-note pair
    ctx.lineWidth = Math.max(1.6, size * 0.095);
    ctx.beginPath();
    ctx.ellipse(-s * 0.44, s * 0.48, s * 0.26, s * 0.19, -0.35, 0, TAU);
    ctx.ellipse(s * 0.34, s * 0.34, s * 0.26, s * 0.19, -0.35, 0, TAU);
    ctx.fill();
    ctx.beginPath();
    ctx.moveTo(-s * 0.21, s * 0.42);
    ctx.lineTo(-s * 0.21, -s * 0.52);
    ctx.lineTo(s * 0.57, -s * 0.70);
    ctx.lineTo(s * 0.57, s * 0.28);
    ctx.stroke();
  }
  ctx.restore();
}

const textWidthCache = new Map<string, number>();

function measureTextWidth(ctx: CanvasRenderingContext2D, text: string): number {
  const key = `${ctx.font}\0${ctx.letterSpacing || ''}\0${text}`;
  const cached = textWidthCache.get(key);
  if (cached !== undefined) return cached;
  const w = ctx.measureText(text).width;
  if (textWidthCache.size > 1024) textWidthCache.clear();
  textWidthCache.set(key, w);
  return w;
}

function drawHeader(
  ctx: CanvasRenderingContext2D, scene: StageScene, frame: StageFrameState, layout: ScoreLayout,
  active: (lane: StageRhythmLaneKey) => boolean, colors: Pigments, options?: StageRenderOptions,
) {
  const { u, keyLeft, right, expanded } = layout;
  const width = right + keyLeft;
  const cy = 48 * u;
  ctx.save();
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'left';
  ctx.font = `600 ${37 * u}px ${HUMANIST}`;
  ctx.fillStyle = LIGHT_CORAL;
  const meter = `${scene.meter}/4`;
  ctx.fillText(meter, keyLeft, cy);
  let headerCursor = keyLeft + measureTextWidth(ctx, meter);
  if (scene.key) {
    const marker = headerCursor + 18 * u;
    ctx.fillStyle = CORAL;
    ctx.beginPath();
    ctx.arc(marker, cy, 4 * u, 0, TAU);
    ctx.fill();
    ctx.font = `italic ${41 * u}px ${SERIF}`;
    ctx.fillStyle = PAPER;
    const keyX = marker + 20 * u;
    ctx.fillText(scene.key.label, keyX, cy, 174 * u);
    headerCursor = keyX + Math.min(174 * u, measureTextWidth(ctx, scene.key.label));
  }
  if (Number.isFinite(scene.bpm) && scene.bpm > 0) {
    const bpmDot = headerCursor + 18 * u;
    ctx.fillStyle = 'rgba(255, 244, 228, 0.44)';
    ctx.beginPath();
    ctx.arc(bpmDot, cy, 3.2 * u, 0, TAU);
    ctx.fill();
    ctx.font = `500 ${29 * u}px ${HUMANIST}`;
    ctx.fillStyle = 'rgba(255, 244, 228, 0.78)';
    ctx.fillText(`${Math.round(scene.bpm)} BPM`, bpmDot + 16 * u, cy + 1 * u, 150 * u);
  }

  // Minimalist live beat-pulse bar tucked beneath the meter signature.
  const pulseState = liveBeatState(scene, frame.time);
  const segW = 24 * u;
  const segH = 4.6 * u;
  const segGap = 8 * u;
  const segY = 82 * u;
  for (let b = 1; b <= scene.meter; b += 1) {
    const sx = keyLeft + (b - 1) * (segW + segGap);
    const isNow = b === pulseState.beat;
    const hitGlow = isNow ? Math.pow(1 - pulseState.phase, 1.45) : 0;
    const accent = b === 1 ? CORAL : '#F7DCAA';
    if (hitGlow > 0.05) {
      mist(ctx, sx + segW / 2, segY + segH / 2, segW * 0.95, 16 * u, accent, hitGlow * 0.42);
    }
    fillRoundedRectPath(ctx, sx, segY, segW, segH, 2.3 * u);
    ctx.fillStyle = isNow
      ? tint(accent, PAPER, hitGlow * 0.35)
      : b === 1
        ? 'rgba(240, 100, 73, 0.30)'
        : 'rgba(255, 244, 228, 0.22)';
    ctx.fill();
  }

  const cue = stageSubtitle(scene, frame.time, options);
  if (cue) {
    ctx.save();
    ctx.textAlign = 'center';
    ctx.font = `500 ${40 * u}px ${SERIF}`;
    ctx.letterSpacing = 3.4 * u + 'px';
    const half = Math.min(ctx.measureText(cue.text).width / 2, width * 0.175);
    ctx.globalAlpha = cue.alpha;
    ctx.fillStyle = PAPER;
    ctx.fillText(cue.text, width / 2, cy + 6 * (1 - cue.alpha) * u, half * 2);
    for (const sign of [-1, 1]) {
      const x = width / 2 + sign * (half + 28 * u);
      const to = x + sign * 144 * u;
      const line = ctx.createLinearGradient(x, cy, to, cy);
      line.addColorStop(0, 'rgba(255,239,208,0.64)');
      line.addColorStop(1, 'rgba(255,239,208,0)');
      ctx.fillStyle = line;
      ctx.fillRect(x, cy, to - x, 1.4 * u);
    }
    ctx.restore();
  }
  if (expanded) {
    ctx.font = `500 ${31 * u}px ${SERIF}`;
    ctx.textAlign = 'right';
    let edge = right;
    const stemSet = options?.activeAudioStems ? new Set(options.activeAudioStems) : null;
    if (scene.detectedInstruments.length >= 2) {
      const displayOrder: StageInstrumentTag[] = ['cello', 'bass', 'violin', 'strings', 'winds', 'brass', 'synth', 'guitar', 'keys', 'piano'];
      const totalNotes = scene.detectedInstruments.reduce((sum, item) => sum + item.noteCount, 0);
      const minShare = Math.max(1, totalNotes * 0.03);
      const items = [...scene.detectedInstruments]
        .filter((item) => item.id !== 'vocals' && item.noteCount >= minShare)
        .sort((a, b) => displayOrder.indexOf(a.id) - displayOrder.indexOf(b.id))
        .slice(0, 4);
      for (const item of items) {
        const col = EXPANDED_INSTRUMENT_COLORS[item.id] ?? colors.harmony;
        const isLit = stemSet ? stemSet.has(item.audioStem) : active(item.id === 'bass' || item.id === 'cello' ? 'bass' : 'harmony');
        ctx.globalAlpha = isLit ? 1 : 0.44;
        ctx.fillStyle = col;
        ctx.fillText(item.label, edge, cy, 145 * u);
        edge -= Math.min(145 * u, ctx.measureText(item.label).width) + 22 * u;
        drawInstrumentIcon(ctx, item.label, edge - 14 * u, cy, 32 * u, col);
        edge -= 62 * u;
      }
    } else {
      for (const key of ['bass', 'harmony'] as const) {
        if (!scene.activeLanes.includes(key)) continue;
        const label = laneTitle(scene, key);
        ctx.globalAlpha = active(key) ? 1 : 0.46;
        ctx.fillStyle = colors[key];
        ctx.fillText(label, edge, cy, 145 * u);
        edge -= Math.min(145 * u, ctx.measureText(label).width) + 22 * u;
        drawInstrumentIcon(ctx, label, edge - 14 * u, cy, 32 * u, colors[key]);
        edge -= 62 * u;
      }
    }
    ctx.globalAlpha = 1;
  }
  ctx.restore();
}

export interface PianoKey {
  midi: number;
  center: number;
  width: number;
  black: boolean;
}

/** Compute a strictly non-overlapping horizontal waterfall channel aligned to each piano key. */
export function waterfallKeyChannel(key: PianoKey, whiteUnit: number): { left: number; width: number } {
  if (key.black) {
    const width = whiteUnit * 0.45;
    return { left: key.center - width / 2, width };
  }
  const pc = key.midi % 12;
  // C and F have a black key only on the right (except top C7); E and B only on the left.
  if ((pc === 0 && key.midi < 96) || pc === 5) {
    const width = whiteUnit * 0.54;
    return { left: key.center - whiteUnit * 0.31, width };
  }
  if (pc === 4 || pc === 11) {
    const width = whiteUnit * 0.54;
    return { left: key.center - whiteUnit * 0.23, width };
  }
  const width = key.midi === 96 ? whiteUnit * 0.54 : whiteUnit * 0.48;
  return { left: key.center - width / 2, width };
}

const keyboardGeomCache = new Map<string, PianoKey[]>();

/** Thirty-six natural keys and the twenty-five accidentals between them. */
export function keyboardGeometry(left: number, right: number): PianoKey[] {
  const key = `${left.toFixed(2)}:${right.toFixed(2)}`;
  const cached = keyboardGeomCache.get(key);
  if (cached) return cached;
  const unit = (right - left) / 36;
  let white = 0;
  const geom = Array.from({ length: 61 }, (_, i) => {
    const midi = i + 36;
    const black = BLACK_KEY_MODS.has(midi % 12);
    const center = left + (black ? white : white++ + 0.5) * unit;
    return { midi, center, black, width: unit * (black ? 0.59 : 1) };
  });
  if (keyboardGeomCache.size > 16) keyboardGeomCache.clear();
  keyboardGeomCache.set(key, geom);
  return geom;
}

function keyboardPitch(scene: StageScene, note: VoiceNote): number {
  let midi = note.midi + scene.score.voices[note.lane].keyboardOffset;
  while (midi < 36) midi += 12;
  while (midi > 96) midi -= 12;
  return midi;
}

const unisonCache = new WeakMap<StageScene['score'], Map<VoiceNote, StageVoice[]>>();

/** Assign stable columns for an entire overlapping group, including notes
 * outside the current viewport. Bars must not jump sideways on release. */
function unisons(scene: StageScene): Map<VoiceNote, StageVoice[]> {
  const cached = unisonCache.get(scene.score);
  if (cached) return cached;
  const shared = new Map<VoiceNote, StageVoice[]>();
  const groups = new Map<number, { notes: VoiceNote[]; end: number }>();
  const flush = (notes: VoiceNote[]) => {
    if (notes.length < 2) return;
    const parts = VOICES.filter(lane => notes.some(note => note.lane === lane));
    for (const note of notes) shared.set(note, parts);
  };
  for (const note of scene.score.notes) {
    const pitch = keyboardPitch(scene, note);
    let group = groups.get(pitch);
    if (!group || note.startTime >= group.end) {
      if (group) flush(group.notes);
      group = { notes: [], end: note.endTime };
      groups.set(pitch, group);
    }
    group.notes.push(note);
    group.end = Math.max(group.end, note.endTime);
  }
  for (const group of groups.values()) flush(group.notes);
  unisonCache.set(scene.score, shared);
  return shared;
}

function waterfallSpeed(layout: ScoreLayout) {
  return (layout.keyTop - layout.waterfallTop) / (layout.expanded ? 3.2 : 2.10);
}

const dashedLineSprites = new Map<string, HTMLCanvasElement | OffscreenCanvas>();

function getDashedLineSprite(expanded: boolean, len: number, isHalfBar: boolean, u: number): HTMLCanvasElement | OffscreenCanvas | null {
  if (!hasCanvasSurface()) return null;
  const span = Math.max(2, Math.ceil(len));
  const thickness = Math.max(2, Math.ceil((isHalfBar ? 1.45 : 1.1) * u) + 1);
  const key = `${expanded ? 1 : 0}:${span}:${isHalfBar ? 1 : 0}:${u.toFixed(3)}`;
  let sprite = dashedLineSprites.get(key);
  if (sprite) return sprite;
  const s = surface(expanded ? span : thickness, expanded ? thickness : span);
  s.strokeStyle = '#fff3df';
  s.lineWidth = (isHalfBar ? 1.45 : 1.1) * u;
  s.setLineDash(isHalfBar ? [10 * u, 8 * u] : [4 * u, 9 * u]);
  s.beginPath();
  if (expanded) {
    s.moveTo(0, thickness / 2);
    s.lineTo(span, thickness / 2);
  } else {
    s.moveTo(thickness / 2, 0);
    s.lineTo(thickness / 2, span);
  }
  s.stroke();
  sprite = s.canvas;
  if (dashedLineSprites.size > 16) dashedLineSprites.clear();
  dashedLineSprites.set(key, sprite);
  return sprite;
}

/** The measure and beat grid is independent of percussion. In the piano view it
 * shares the exact position transform of the descending note heads. */
function drawMeasures(
  ctx: CanvasRenderingContext2D, scene: StageScene, layout: ScoreLayout, time: number,
  project: (at: number) => number, visibility: number,
) {
  const { expanded, u } = layout;
  const x = expanded ? layout.keyLeft : layout.left;
  const y = expanded ? layout.waterfallTop : layout.top;
  const w = layout.right - x;
  const h = (expanded ? layout.keyTop : layout.bottom) - y;
  const min = expanded ? y : x;
  const max = min + (expanded ? h : w);

  ctx.save();
  ctx.beginPath();
  ctx.rect(x, y, w, h);
  ctx.clip();
  ctx.globalAlpha = visibility;
  const stripe = (from: number, size: number) => {
    if (expanded) ctx.fillRect(x, from, w, size);
    else ctx.fillRect(from, y, size, h);
  };
  const minStartTime = time - 4 * scene.barSeconds;
  let barIdx = 0;
  {
    let lo = 0;
    let hi = scene.measures.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (scene.measures[mid].end < minStartTime) lo = mid + 1;
      else hi = mid;
    }
    barIdx = lo;
  }
  for (; barIdx < scene.measures.length; barIdx += 1) {
    const bar = scene.measures[barIdx];
    const a = project(bar.start);
    const b = project(bar.end);
    if (Math.max(a, b) < min) {
      if (expanded) break;
      continue;
    }
    if (Math.min(a, b) > max) {
      if (!expanded) break;
      continue;
    }
    if (bar.even) {
      ctx.fillStyle = 'rgba(255,246,232,0.055)';
      stripe(Math.min(a, b), Math.abs(b - a));
    }
    const beats = measureBeats(bar, scene.beats, scene.meter);
    for (let bi = 0; bi < beats.length; bi += 1) {
      const beatTime = beats[bi];
      const pos = bi === 0 ? a : project(beatTime);
      if (pos < min || pos > max) continue;
      const isDownbeat = bi === 0;
      const isHalfBar = scene.meter === 4 && bi === 2;
      const glint = smooth(1 - Math.abs(time - beatTime) / (isDownbeat ? 0.24 : 0.16));

      if (isDownbeat) {
        if (glint > 0) {
          const radius = 24 * u;
          const light = expanded ? ctx.createLinearGradient(0, pos - radius, 0, pos + radius)
            : ctx.createLinearGradient(pos - radius, 0, pos + radius, 0);
          light.addColorStop(0, 'rgba(255,224,185,0)');
          light.addColorStop(0.5, hexToRgba('#ffe6bd', glint * 0.20));
          light.addColorStop(1, 'rgba(255,224,185,0)');
          ctx.fillStyle = light;
          stripe(pos - radius, 2 * radius);
        }
        // Subtle halo around beat one while keeping the crisp 1.25px core barline exact.
        ctx.fillStyle = hexToRgba('#ffe9c8', 0.12 + 0.18 * glint);
        stripe(pos - 2.2 * u, 4.4 * u);
        const width = Math.max(1, 1.25 * u);
        ctx.fillStyle = hexToRgba('#fff4e4', 0.34 + 0.38 * glint);
        stripe(pos - width / 2, width);
      } else {
        const beatAlpha = ((isHalfBar ? 0.21 : 0.13) + glint * (isHalfBar ? 0.24 : 0.18)) * visibility;
        const dashSprite = getDashedLineSprite(expanded, expanded ? w : h, isHalfBar, u);
        if (dashSprite) {
          ctx.globalAlpha = beatAlpha;
          if (expanded) ctx.drawImage(dashSprite, x, pos - dashSprite.height / 2);
          else ctx.drawImage(dashSprite, pos - dashSprite.width / 2, y);
          ctx.globalAlpha = visibility;
        } else {
          ctx.save();
          ctx.beginPath();
          if (expanded) {
            ctx.moveTo(x, pos);
            ctx.lineTo(x + w, pos);
          } else {
            ctx.moveTo(pos, y);
            ctx.lineTo(pos, y + h);
          }
          ctx.setLineDash(isHalfBar ? [10 * u, 8 * u] : [4 * u, 9 * u]);
          ctx.lineWidth = (isHalfBar ? 1.45 : 1.1) * u;
          ctx.strokeStyle = hexToRgba('#fff3df', (isHalfBar ? 0.21 : 0.13) + glint * (isHalfBar ? 0.24 : 0.18));
          ctx.stroke();
          ctx.restore();
        }
      }
    }
  }
  ctx.restore();
}

const noteMaxEndCache = new WeakMap<StageScene['score'], Float64Array>();

function noteStartIndex(scene: StageScene, time: number): number {
  const notes = scene.score.notes;
  let maxEnds = noteMaxEndCache.get(scene.score);
  if (!maxEnds || maxEnds.length !== notes.length) {
    maxEnds = new Float64Array(notes.length);
    let running = -Infinity;
    for (let i = 0; i < notes.length; i += 1) {
      if (notes[i].endTime > running) running = notes[i].endTime;
      maxEnds[i] = running;
    }
    noteMaxEndCache.set(scene.score, maxEnds);
  }
  let lo = 0;
  let hi = notes.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (maxEnds[mid] <= time) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

export function projectWaterfall(
  scene: StageScene, time: number, layout: ScoreLayout, keys: readonly PianoKey[],
  active: (key: StageRhythmLaneKey) => boolean, distance: Motion['distance'],
  activeAudioStems?: readonly string[],
) {
  const { keyTop, waterfallTop } = layout;
  const speed = waterfallSpeed(layout);
  const stemSet = activeAudioStems ? new Set(activeAudioStems) : null;
  const result: { note: VoiceNote; key: PianoKey; top: number; bottom: number; held: boolean }[] = [];
  const notes = scene.score.notes;
  for (let i = noteStartIndex(scene, time); i < notes.length; i += 1) {
    const note = notes[i];
    const enabled = stemSet
      ? stemSet.has(note.audioStem ?? (note.lane === 'bass' ? 'bass' : 'other'))
      : active(note.lane);
    if (note.endTime <= time || !enabled) continue;
    const bottom = keyTop - Math.max(0, distance(note.startTime)) * speed;
    if (bottom <= waterfallTop) break;
    const top = Math.max(waterfallTop, keyTop - distance(note.endTime) * speed);
    result.push({ note, key: keys[keyboardPitch(scene, note) - 36], top, bottom, held: note.startTime <= time });
  }
  return result;
}

const keybedCache = new Map<string, { canvas: HTMLCanvasElement | OffscreenCanvas; x: number; y: number; w: number; h: number }>();

function getBakedKeybed(keys: PianoKey[], layout: ScoreLayout) {
  if (!hasCanvasSurface()) return null;
  const { keyTop: y, keyBottom, keyLeft, keyRight, u, expanded } = layout;
  const height = keyBottom - y;
  const gap = 1.65 * u;
  const bx = Math.floor(keyLeft - gap);
  const by = Math.floor(y);
  const bw = Math.ceil(keyRight - keyLeft + gap * 2) + 2;
  const bh = Math.ceil(height + gap) + 2;
  const cacheKey = `${bx}:${by}:${bw}:${bh}:${u.toFixed(4)}:${expanded ? 1 : 0}`;
  let entry = keybedCache.get(cacheKey);
  if (entry) return entry;
  const s = surface(bw, bh);
  s.translate(-bx, -by);
  s.fillStyle = '#110f13';
  s.fillRect(keyLeft - gap, y, keyRight - keyLeft + gap * 2, height + gap);
  for (const black of [false, true]) {
    const h = height * (black ? 0.61 : 1);
    const paint = s.createLinearGradient(0, y, 0, y + h);
    paint.addColorStop(0, black ? '#09090c' : '#928f88');
    paint.addColorStop(0.17, black ? '#211d23' : '#d8d4c9');
    paint.addColorStop(0.92, black ? '#2b272c' : '#e8e2d6');
    paint.addColorStop(1, black ? '#0b090c' : '#a6a098');
    s.fillStyle = paint;
    for (const key of keys) {
      if (key.black !== black) continue;
      const x = key.center - key.width / 2 + gap / 2;
      const w = key.width - gap;
      fillRoundedRectPath(s, x, y, w, h, 3 * u);
      s.fill();
    }
  }
  s.font = `600 ${(expanded ? 21 : 19) * u}px ${HUMANIST}`;
  s.textAlign = 'center';
  s.textBaseline = 'middle';
  s.fillStyle = '#100e14';
  for (const key of keys) {
    if (key.midi % 12 === 0) s.fillText('C' + (key.midi / 12 - 1), key.center, keyBottom - 0.203 * height);
  }
  entry = { canvas: s.canvas, x: bx, y: by, w: bw, h: bh };
  if (keybedCache.size > 8) keybedCache.clear();
  keybedCache.set(cacheKey, entry);
  return entry;
}

function drawKeyboard(
  ctx: CanvasRenderingContext2D, keys: PianoKey[], layout: ScoreLayout,
  held: Map<number, string[]>, visibility: number, skipBaseKeybed = false,
) {
  const { keyTop: y, keyBottom, keyLeft, keyRight, u, expanded } = layout;
  const height = keyBottom - y;
  const gap = 1.65 * u;
  const baked = skipBaseKeybed ? { canvas: null, x: 0, y: 0 } : getBakedKeybed(keys, layout);
  ctx.save();
  if (baked) {
    if (baked.canvas) {
      ctx.drawImage(baked.canvas, baked.x, baked.y);
    }
    if (held.size > 0) {
      const whiteH = height;
      const blackH = height * 0.61;
      const redrawBlacks = new Set<number>();
      let redrawLabelC = false;
      ctx.globalAlpha = visibility;
      for (const [midi, heldColors] of held.entries()) {
        const idx = midi - 36;
        const key = keys[idx];
        if (!key || key.black) continue;
        const x = key.center - key.width / 2 + gap / 2;
        const w = key.width - gap;
        for (const [i, col] of heldColors.entries()) {
          const slice = w / heldColors.length;
          ctx.fillStyle = tint(col, '#411e10', 0.055);
          ctx.fillRect(x + i * slice, y, slice, whiteH - 3 * u);
          ctx.fillStyle = col;
          ctx.fillRect(x + i * slice, y, slice, whiteH * 0.76);
          ctx.fillStyle = PAPER;
          ctx.fillRect(x + i * slice, y, slice, 3 * u);
        }
        if (idx > 0 && keys[idx - 1].black) redrawBlacks.add(idx - 1);
        if (idx + 1 < keys.length && keys[idx + 1].black) redrawBlacks.add(idx + 1);
        if (key.midi % 12 === 0) redrawLabelC = true;
      }
      ctx.globalAlpha = 1;
      if (redrawBlacks.size > 0) {
        const blackPaint = ctx.createLinearGradient(0, y, 0, y + blackH);
        blackPaint.addColorStop(0, '#09090c');
        blackPaint.addColorStop(0.17, '#211d23');
        blackPaint.addColorStop(0.92, '#2b272c');
        blackPaint.addColorStop(1, '#0b090c');
        ctx.fillStyle = blackPaint;
        for (const idx of redrawBlacks) {
          const key = keys[idx];
          const x = key.center - key.width / 2 + gap / 2;
          const w = key.width - gap;
          fillRoundedRectPath(ctx, x, y, w, blackH, 3 * u);
          ctx.fill();
        }
      }
      ctx.globalAlpha = visibility;
      for (const [midi, heldColors] of held.entries()) {
        const key = keys[midi - 36];
        if (!key || !key.black) continue;
        const x = key.center - key.width / 2 + gap / 2;
        const w = key.width - gap;
        for (const [i, col] of heldColors.entries()) {
          const slice = w / heldColors.length;
          ctx.fillStyle = tint(col, '#411e10', 0.055);
          ctx.fillRect(x + i * slice, y, slice, blackH - 3 * u);
          ctx.fillStyle = col;
          ctx.fillRect(x + i * slice, y, slice, blackH * 0.76);
          ctx.fillStyle = PAPER;
          ctx.fillRect(x + i * slice, y, slice, 3 * u);
        }
      }
      ctx.globalAlpha = 1;
      if (redrawLabelC) {
        ctx.font = `600 ${(expanded ? 21 : 19) * u}px ${HUMANIST}`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillStyle = '#100e14';
        for (const midi of held.keys()) {
          if (midi % 12 === 0) {
            const key = keys[midi - 36];
            if (key) ctx.fillText('C' + (key.midi / 12 - 1), key.center, keyBottom - 0.203 * height);
          }
        }
      }
    }
    ctx.restore();
    return;
  }
  ctx.fillStyle = '#110f13';
  ctx.fillRect(keyLeft - gap, y, keyRight - keyLeft + gap * 2, height + gap);
  for (const black of [false, true]) {
    const h = height * (black ? 0.61 : 1);
    const paint = ctx.createLinearGradient(0, y, 0, y + h);
    paint.addColorStop(0, black ? '#09090c' : '#928f88');
    paint.addColorStop(0.17, black ? '#211d23' : '#d8d4c9');
    paint.addColorStop(0.92, black ? '#2b272c' : '#e8e2d6');
    paint.addColorStop(1, black ? '#0b090c' : '#a6a098');
    for (const key of keys) {
      if (key.black !== black) continue;
      const x = key.center - key.width / 2 + gap / 2;
      const w = key.width - gap;
      ctx.fillStyle = paint;
      fillRoundedRectPath(ctx, x, y, w, h, 3 * u);
      ctx.fill();
      const heldColors = held.get(key.midi);
      if (heldColors) {
        ctx.globalAlpha = visibility;
        for (const [i, col] of heldColors.entries()) {
          const slice = w / heldColors.length;
          ctx.fillStyle = tint(col, '#411e10', 0.055);
          ctx.fillRect(x + i * slice, y, slice, h - 3 * u);
          ctx.fillStyle = col;
          ctx.fillRect(x + i * slice, y, slice, h * 0.76);
          ctx.fillStyle = PAPER;
          ctx.fillRect(x + i * slice, y, slice, 3 * u);
        }
        ctx.globalAlpha = 1;
      }
    }
  }
  ctx.font = `600 ${(expanded ? 21 : 19) * u}px ${HUMANIST}`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#100e14';
  for (const key of keys) {
    if (key.midi % 12 === 0) ctx.fillText('C' + (key.midi / 12 - 1), key.center, keyBottom - 0.203 * height);
  }
  ctx.restore();
}

function drawWaterfall(
  ctx: CanvasRenderingContext2D, scene: StageScene, time: number, layout: ScoreLayout,
  active: (lane: StageRhythmLaneKey) => boolean, colors: Pigments, motion: Motion, opacity: number,
  activeAudioStems?: readonly string[], staticBaked = false,
) {
  const { keyLeft, keyRight, waterfallTop, keyTop, u, expanded } = layout;
  const keys = keyboardGeometry(keyLeft, keyRight);
  const held = new Map<number, string[]>();
  const projected = projectWaterfall(scene, time, layout, keys, active, motion.distance, activeAudioStems);
  const sharedKeys = unisons(scene);
  ctx.save();
  if (!staticBaked) {
    const bedTop = expanded ? Math.max(waterfallTop, keyTop - 165 * u) : waterfallTop;
    const bed = ctx.createLinearGradient(0, bedTop, 0, keyTop);
    bed.addColorStop(0, 'rgba(9,7,13,0)');
    bed.addColorStop(1, expanded ? 'rgba(9,7,13,0.34)' : 'rgba(9,7,13,0.42)');
    ctx.fillStyle = bed;
    ctx.fillRect(keyLeft, bedTop, keyRight - keyLeft, keyTop - bedTop);
  }
  if (expanded) {
    const speed = waterfallSpeed(layout);
    drawMeasures(ctx, scene, layout, time, at => keyTop - motion.distance(at) * speed, opacity);
  }
  if (!staticBaked) {
    const guide = ctx.createLinearGradient(0, waterfallTop, 0, keyTop);
    guide.addColorStop(0, 'rgba(248,233,206,0)');
    guide.addColorStop(1, 'rgba(248,233,206,0.16)');
    ctx.fillStyle = guide;
    for (const k of keys) {
      if (k.midi % 12 === 0) {
        ctx.fillRect(k.center - 0.6 * u, waterfallTop, 1.2 * u, keyTop - waterfallTop);
      }
    }
  }
  // Capped note heads touch the strike surface on the same frame as the
  // horizontal cursor. Each key owns a strictly non-overlapping lane channel.
  for (const item of projected) {
    const { key, note, top, bottom } = item;
    const voices = expanded ? [note.lane] : (sharedKeys.get(note)?.filter(active) ?? [note.lane]);
    const channel = waterfallKeyChannel(key, keys[0].width);
    const w = channel.width / voices.length;
    const x = channel.left + w * Math.max(0, voices.indexOf(note.lane));
    const color = noteColor(note, colors, expanded);
    const h = bottom - top;
    const fade = smooth((bottom - waterfallTop) / ((expanded ? 66 : 36) * u));
    const barX = x + 0.9 * u;
    const barW = Math.max(3 * u, w - 1.8 * u);
    const barH = Math.max(2 * u, h - u);
    const radius = Math.min(barH / 3, barW / 2.6, 8 * u);
    ctx.globalAlpha = fade * opacity;
    // Crisp dark rim + solid tinted bar body avoids expensive per-bar gradients and path strokes.
    const rimPad = 1.0 * u;
    ctx.fillStyle = 'rgba(8, 6, 12, 0.72)';
    fillRoundedRectPath(ctx, barX - rimPad, top - rimPad, barW + rimPad * 2, barH + rimPad * 2, radius + rimPad * 0.5);
    ctx.fill();
    ctx.fillStyle = item.held ? tint(color, PAPER, 0.24) : color;
    fillRoundedRectPath(ctx, barX, top, barW, barH, radius);
    ctx.fill();
    if (barH > 10 * u) {
      ctx.fillStyle = hexToRgba(PAPER, item.held ? 0.52 : 0.28);
      ctx.fillRect(barX + 2.2 * u, bottom - 4.8 * u, Math.max(0, barW - 4.4 * u), 3.1 * u);
    }
    if (expanded && note.accent && h > 8 * u) {
      ctx.fillStyle = CORAL;
      const capH = Math.min(11 * u, h * 0.48);
      ctx.fillRect(barX + 0.8 * u, bottom - capH - 1 * u, Math.max(1, barW - 1.6 * u), Math.min(8.5 * u, capH * 0.82));
    }
    if (item.held && opacity > 0.01) {
      const pressed = held.get(key.midi) ?? [];
      if (!pressed.includes(color)) pressed.push(color);
      held.set(key.midi, pressed);
      mist(ctx, key.center, keyTop, 68 * u, 38 * u, color, 0.54);
    }
  }
  ctx.restore();
  drawKeyboard(ctx, keys, layout, held, opacity, staticBaked);
}

function drawVoiceLine(
  ctx: CanvasRenderingContext2D, scene: StageScene, lane: StageVoice, y: number, layout: ScoreLayout,
  color: string, time: number, position: (t: number) => number, visibility: number,
) {
  const { left, right, receptorX, staffHeight, u } = layout;
  const { steps, low, high } = scene.score.voices[lane];
  const pitchY = (midi: number) => y + (0.5 - clamp((midi - low) / (high - low), 0, 1)) * staffHeight * 1.06;
  ctx.save();
  ctx.beginPath();
  ctx.rect(left, y - staffHeight * 0.68, right - left, staffHeight * 1.36);
  ctx.clip();
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  const visible: VoiceNote[] = [];
  {
    let lo = 0;
    let hi = steps.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (position(steps[mid].endTime) < left - 150 * u) lo = mid + 1;
      else hi = mid;
    }
    for (let i = lo; i < steps.length; i += 1) {
      const n = steps[i];
      if (position(n.startTime) > right + 150 * u) break;
      if (position(n.endTime) >= left - 150 * u) visible.push(n);
    }
  }
  ctx.beginPath();
  let previous: VoiceNote | undefined;
  for (const note of visible) {
    const x = position(note.startTime);
    const level = pitchY(note.midi);
    if (previous && note.startTime - previous.endTime <= 0.16) {
      ctx.lineTo(x, pitchY(previous.midi));
      ctx.lineTo(x, level);
    } else {
      ctx.moveTo(x, level);
    }
    ctx.lineTo(position(note.endTime), level);
    previous = note;
  }
  const stroke = ctx.createLinearGradient(left, 0, right, 0);
  const now = (receptorX - left) / (right - left);
  stroke.addColorStop(0, hexToRgba(color, 0.08));
  stroke.addColorStop(now * 0.84, hexToRgba(color, 0.44));
  stroke.addColorStop(now, hexToRgba(color, 0.52));
  stroke.addColorStop(now + 0.001, color);
  stroke.addColorStop(0.96, color);
  stroke.addColorStop(1, hexToRgba(color, 0.12));
  ctx.globalAlpha = visibility;
  ctx.lineWidth = 16 * u;
  ctx.strokeStyle = 'rgba(8, 6, 12, 0.74)';
  ctx.stroke();
  ctx.lineWidth = 9.6 * u;
  ctx.strokeStyle = stroke;
  ctx.stroke();
  const sounding = visible.find(note => note.startTime <= time && note.endTime > time);
  if (sounding) {
    const yy = pitchY(sounding.midi);
    const end = Math.min(right, position(sounding.endTime));
    mist(ctx, receptorX, yy, 36 * u, 28 * u, color, 0.46);
    ctx.strokeStyle = tint(color, PAPER, 0.70);
    ctx.lineWidth = 13 * u;
    ctx.beginPath();
    ctx.moveTo(receptorX, yy);
    ctx.lineTo(end, yy);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(receptorX, yy, 7.6 * u, 0, TAU);
    ctx.fillStyle = PAPER;
    ctx.fill();
    ctx.lineWidth = 2.4 * u;
    ctx.strokeStyle = color;
    ctx.stroke();
  }
  ctx.restore();
}

function drawBeatGrid(
  ctx: CanvasRenderingContext2D, scene: StageScene, time: number, y: number, layout: ScoreLayout,
  position: (t: number) => number, visibility: number,
) {
  const { left, right, u } = layout;
  ctx.save();
  ctx.beginPath();
  ctx.rect(left, y - 64 * u, right - left, 128 * u);
  ctx.clip();
  const last = { kick: -Infinity, snare: -Infinity, hi_hat: -Infinity };
  let grooveIdx = 0;
  {
    let lo = 0;
    let hi = scene.grooves.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (position(scene.grooves[mid].end) < left - 70 * u) lo = mid + 1;
      else hi = mid;
    }
    grooveIdx = lo;
  }
  for (; grooveIdx < scene.grooves.length; grooveIdx += 1) {
    const bar = scene.grooves[grooveIdx];
    if (position(bar.start) > right + 70 * u) break;
    if (position(bar.end) < left - 70 * u) continue;
    for (const [i, t] of bar.edges.slice(0, -1).entries()) {
      if (i === 0) continue; // Beat one is already drawn across all staves.
      const height = i % 2 === 0 ? 84 : 34;
      ctx.fillStyle = hexToRgba(PAPER, i % 2 === 0 ? 0.22 : 0.12);
      ctx.fillRect(position(t) - 0.8 * u, y - height / 2 * u, 1.6 * u, height * u);
    }
    for (const hit of bar.hits) {
      const x = position(hit.time);
      const hat = hit.kind === 'hi_hat';
      const kick = hit.kind === 'kick';
      if (x - last[hit.kind] < (hat ? 14 : kick ? 31 : 14) * u) continue;
      last[hit.kind] = x;
      const age = time - hit.time;
      const level = y + (hat ? -35 : kick ? 33 : 0) * u;
      const pulse = age >= 0 && age < 0.16 ? 1 - age / 0.16 : 0;
      if (pulse > 0.05) {
        mist(ctx, x, level, (kick ? 44 : hat ? 22 : 36) * u, (kick ? 44 : hat ? 22 : 42) * u,
          hit.accent ? CORAL : PAPER, pulse * 0.45 * visibility);
      }
      ctx.globalAlpha = visibility * (age > 0 ? 0.38 + 0.62 * pulse : 1);
      ctx.fillStyle = hit.accent ? CORAL : hat ? '#ebe0cf' : PAPER;
      ctx.beginPath();
      if (hat || kick) {
        ctx.arc(x, level, (hat ? 6.5 : 15.2) * (1 + 0.24 * pulse) * u, 0, TAU);
      } else {
        const bw = 11.5 * (1 + 0.18 * pulse) * u;
        const bh = 42 * (1 + 0.14 * pulse) * u;
        fillRoundedRectPath(ctx, x - bw / 2, level - bh / 2, bw, bh, 4.5 * u);
      }
      ctx.fill();
      if (hit.accent) {
        ctx.strokeStyle = LIGHT_CORAL;
        ctx.lineWidth = 2.0 * u;
        ctx.stroke();
      } else {
        ctx.strokeStyle = 'rgba(8, 6, 12, 0.62)';
        ctx.lineWidth = 1.6 * u;
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;
  }
  ctx.restore();
}

export function chordInk(chord: StageChordSegment, time: number) {
  if (time >= chord.endTime) return null;
  if (time < chord.startTime) return { color: '#D6C9B8', alpha: 0.52, underline: null };
  const special = chord.isBorrowed || chord.isPivot;
  return { color: special ? LIGHT_CORAL : '#FFF6E5', alpha: 1, underline: special ? CORAL : '#F5CB8E' };
}

function drawChordRail(
  ctx: CanvasRenderingContext2D, scene: StageScene, layout: ScoreLayout, time: number,
  position: (t: number) => number, visibility: number,
) {
  const { u, right, receptorX, expanded, chordY: y } = layout;
  ctx.save();
  ctx.font = `500 ${(expanded ? 41 : 36) * u}px ${SERIF}`;
  ctx.letterSpacing = 1.25 * u + 'px';
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'left';
  const origin = expanded ? layout.keyLeft + (right - layout.keyLeft) * 0.25 : receptorX + 17 * u;
  let cursor = origin;
  let chordIdx = 0;
  {
    let lo = 0;
    let hi = scene.chords.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (scene.chords[mid].endTime <= time) lo = mid + 1;
      else hi = mid;
    }
    chordIdx = lo;
  }
  for (; chordIdx < scene.chords.length; chordIdx += 1) {
    const chord = scene.chords[chordIdx];
    const ink = chordInk(chord, time);
    if (!ink) continue;
    const text = `${chord.roman} · ${chord.symbol}`;
    const span = Math.min(320 * u, measureTextWidth(ctx, text));
    const x = Math.max(cursor, origin + Math.max(0, position(chord.startTime) - receptorX) * (expanded ? 0.61 : 1));
    const limit = expanded ? right - (right - layout.keyLeft) * 0.16 : right;
    if (x + span > limit) break;
    const alpha = ink.alpha * smooth((limit - x - span) / (60 * u));
    cursor = x + span + 47 * u;
    if (alpha < 0.01) continue;
    ctx.globalAlpha = alpha * visibility;
    mist(ctx, x + span / 2, y, span * 0.82 + 62 * u, 49 * u, '#0a070a', 0.62);
    ctx.fillStyle = ink.color;
    ctx.fillText(text, x, y, span);
    if (ink.underline) {
      ctx.fillStyle = ink.underline;
      ctx.fillRect(x, y + (expanded ? 24 : 22) * u, span, 3.6 * u);
    }
  }
  ctx.restore();
}

function drawSungLine(
  ctx: CanvasRenderingContext2D, scene: StageScene, layout: ScoreLayout, time: number, visibility: number,
) {
  const { u, receptorX, right, lyricY: y } = layout;
  const origin = receptorX + 17 * u;
  ctx.save();
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.font = `600 ${46 * u}px ${HUMANIST}`;
  const words: StageScene['lyricWords'] = [];
  {
    const all = scene.lyricWords;
    let lo = 0;
    let hi = all.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (all[mid].endTime <= time - 0.18) lo = mid + 1;
      else hi = mid;
    }
    for (let i = lo; i < all.length; i += 1) {
      const w = all[i];
      if (w.startTime >= time + 3.35) break;
      if (w.endTime > time - 0.18) words.push(w);
    }
  }
  // Keep adjacent words together, but do not preview another line across a breath.
  const breath = words.findIndex((w, i) => i > 0 && w.startTime - words[i - 1].endTime > 0.4);
  if (breath > 0) words.length = breath;
  let cursor = origin;
  for (const [i, word] of words.entries()) {
    const start = word.startTime;
    const active = time >= start && time <= word.endTime;
    const span = Math.min(measureTextWidth(ctx, word.text), (right - origin) * 0.90);
    const untilNext = (words[i + 1]?.startTime ?? Infinity) - time;
    const release = Math.min(untilNext, word.endTime - time + 0.18);
    const hold = smooth(release / Math.min(0.21, Math.max(0.07, word.endTime - start)));
    const enter = smooth((time + 3.35 - start) / 0.38);
    const x = Math.max(cursor, origin + Math.max(0, start - time) * 89 * u);
    const alpha = smooth(2 * hold - 1) * enter * smooth((right - x - span) / (30 * u));
    cursor = x + (span + 21 * u) * smooth(hold * 2);
    if (alpha <= 0.01) continue;
    ctx.globalAlpha = alpha * visibility;
    mist(ctx, x + span / 2, y, span * 0.87 + 58 * u, 48 * u, '#0f0a0d', 0.57);
    ctx.fillStyle = active ? '#ffdf9e' : '#f4e8d9';
    ctx.fillText(word.text, x, y, span);
    if (active) {
      const elapsed = clamp((time - start) / Math.max(0.06, word.endTime - start), 0, 1);
      ctx.fillStyle = '#f5cc8b';
      ctx.fillRect(x, y + 30 * u, span * elapsed, 3.5 * u);
    }
  }
  ctx.restore();
}

const bandLabelCache = new Map<string, HTMLCanvasElement | OffscreenCanvas>();

function getBakedBandLabels(
  scene: StageScene, layout: ScoreLayout, active: (lane: StageRhythmLaneKey) => boolean,
  colors: Pigments, h: number,
): HTMLCanvasElement | OffscreenCanvas | null {
  if (!hasCanvasSurface()) return null;
  const { u, rows, left } = layout;
  const gutterW = Math.max(1, Math.ceil(left));
  const maskKey = scene.activeLanes.map((l) => `${l}:${active(l) ? 1 : 0}`).join(',');
  const cacheKey = `${gutterW}:${h}:${scene.harmonyLabel}:${maskKey}:${colors.vocals}:${colors.harmony}:${colors.bass}`;
  let cached = bandLabelCache.get(cacheKey);
  if (cached) return cached;
  const s = surface(gutterW, h);
  s.textAlign = 'left';
  s.textBaseline = 'middle';
  for (const lane of scene.activeLanes) {
    const index = STAGE_LANE_KEYS.indexOf(lane);
    const y = rows[index];
    const color = colors[lane];
    const playing = active(lane);
    s.save();
    s.globalAlpha = playing ? 1 : 0.42;
    const title = laneTitle(scene, lane);
    drawInstrumentIcon(s, title, layout.keyLeft + 18 * u, y, 36 * u, color);
    s.font = `500 ${43 * u}px ${SERIF}`;
    s.letterSpacing = 0.65 * u + 'px';
    s.fillStyle = playing ? PAPER : '#eadbce';
    const labelX = layout.keyLeft + 48 * u;
    s.fillText(title, labelX, y, left - labelX - 24 * u);
    s.restore();
  }
  cached = s.canvas;
  if (bandLabelCache.size > 16) bandLabelCache.clear();
  bandLabelCache.set(cacheKey, cached);
  return cached;
}

function drawBand(
  ctx: CanvasRenderingContext2D, scene: StageScene, frame: StageFrameState, layout: ScoreLayout,
  active: (lane: StageRhythmLaneKey) => boolean, colors: Pigments, position: (t: number) => number,
  visibility: number, _w: number, h: number, staticBaked = false,
) {
  const { u, rows, left, right, staffHeight, top, bottom, receptorX } = layout;
  ctx.save();
  const labels = staticBaked ? null : getBakedBandLabels(scene, layout, active, colors, h);
  if (labels) {
    ctx.drawImage(labels, 0, 0);
  } else if (!staticBaked) {
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
  }
  for (const lane of scene.activeLanes) {
    const index = STAGE_LANE_KEYS.indexOf(lane);
    const y = rows[index];
    const color = colors[lane];
    const playing = active(lane);
    const drums = lane === 'drums';
    if (!staticBaked) {
      ctx.save();
      ctx.globalAlpha = playing ? 1 : 0.42;
      if (!labels) {
        const title = laneTitle(scene, lane);
        drawInstrumentIcon(ctx, title, layout.keyLeft + 18 * u, y, 36 * u, color);
        ctx.font = `500 ${43 * u}px ${SERIF}`;
        ctx.letterSpacing = 0.65 * u + 'px';
        ctx.fillStyle = playing ? PAPER : '#eadbce';
        const labelX = layout.keyLeft + 48 * u;
        ctx.fillText(title, labelX, y, left - labelX - 24 * u);
      }
      const lines = drums ? [-1, 0, 1] : [-2, -1, 0, 1, 2];
      for (const i of lines) {
        const lineY = y + i * (drums ? 31 * u : staffHeight / 4);
        ctx.fillStyle = hexToRgba(PAPER, i === 0 ? 0.20 : 0.125);
        ctx.fillRect(left, lineY - 0.65 * u, right - left, 1.3 * u);
      }
      ctx.restore();
    }
    if (!playing || visibility < 0.001) continue;
    if (drums) drawBeatGrid(ctx, scene, frame.time, y, layout, position, visibility);
    else drawVoiceLine(ctx, scene, lane, y, layout, color, frame.time, position, visibility);
  }
  const cursorGlow = ctx.createLinearGradient(receptorX - 12 * u, 0, receptorX + 12 * u, 0);
  cursorGlow.addColorStop(0, 'rgba(240, 100, 73, 0)');
  cursorGlow.addColorStop(0.5, 'rgba(240, 100, 73, 0.30)');
  cursorGlow.addColorStop(1, 'rgba(240, 100, 73, 0)');
  ctx.fillStyle = cursorGlow;
  ctx.fillRect(receptorX - 12 * u, top, 24 * u, bottom - top);
  ctx.fillStyle = CORAL;
  ctx.fillRect(receptorX - 1.9 * u, top, 3.8 * u, bottom - top);
  triangle(ctx, receptorX, top - 7 * u, 12 * u, CORAL);
  if (active('vocals') && scene.lyricWords.length && visibility > 0.001) {
    drawSungLine(ctx, scene, layout, frame.time, visibility);
  }
  ctx.restore();
}

function renderRhythmGameHero(
  ctx: CanvasRenderingContext2D, scene: StageScene, sourceFrame: StageFrameState,
  width: number, height: number, options?: StageRenderOptions,
): StageFrameState {
  const lanes = scene.activeLanes;
  const mask = options?.activeLanes ? new Set(options.activeLanes.filter(lane => lanes.includes(lane))) : null;
  const active = (lane: StageRhythmLaneKey) => lanes.includes(lane) && (!mask || mask.has(lane));
  const frame = layerFrame(scene, sourceFrame, mask, options);
  const layout = editorialLayout(lanes, width, height);
  const colors = pigments(layout.expanded);
  const motion = scoreMotion(scene, frame, options);
  const position = (at: number) => layout.receptorX + motion.horizontal(at) * (layout.right - layout.left);
  const visibility = options?.handoffVisibility ?? 1;
  const hasWaterfall = lanes.some(lane => lane !== 'drums');
  const veil = Math.sin((options?.handoffPhase ?? 0) * Math.PI);
  const activeMaskKey = lanes.map((l) => `${l}:${active(l) ? 1 : 0}`).join(',');
  const bakeStatic = hasCanvasSurface() && veil <= 0.001 ? {
    key: `${width}:${height}:${layout.expanded ? 1 : 0}:${scene.harmonyLabel}:${activeMaskKey}:${hasWaterfall ? 1 : 0}`,
    draw: (fc: CanvasRenderingContext2D) => {
      const { u, rows, left, right, staffHeight, keyLeft, keyRight, waterfallTop, keyTop, expanded } = layout;
      if (!expanded) {
        fc.textAlign = 'left';
        fc.textBaseline = 'middle';
        for (const lane of scene.activeLanes) {
          const index = STAGE_LANE_KEYS.indexOf(lane);
          const y = rows[index];
          const color = colors[lane];
          const playing = active(lane);
          const drums = lane === 'drums';
          fc.save();
          fc.globalAlpha = playing ? 1 : 0.42;
          const title = laneTitle(scene, lane);
          drawInstrumentIcon(fc, title, keyLeft + 18 * u, y, 36 * u, color);
          fc.font = `500 ${43 * u}px ${SERIF}`;
          fc.letterSpacing = 0.65 * u + 'px';
          fc.fillStyle = playing ? PAPER : '#eadbce';
          const labelX = keyLeft + 48 * u;
          fc.fillText(title, labelX, y, left - labelX - 24 * u);
          const lines = drums ? [-1, 0, 1] : [-2, -1, 0, 1, 2];
          for (const i of lines) {
            const lineY = y + i * (drums ? 31 * u : staffHeight / 4);
            fc.fillStyle = hexToRgba(PAPER, i === 0 ? 0.20 : 0.125);
            fc.fillRect(left, lineY - 0.65 * u, right - left, 1.3 * u);
          }
          fc.restore();
        }
      }
      if (hasWaterfall) {
        const keys = keyboardGeometry(keyLeft, keyRight);
        const bedTop = expanded ? Math.max(waterfallTop, keyTop - 165 * u) : waterfallTop;
        const bed = fc.createLinearGradient(0, bedTop, 0, keyTop);
        bed.addColorStop(0, 'rgba(9,7,13,0)');
        bed.addColorStop(1, expanded ? 'rgba(9,7,13,0.34)' : 'rgba(9,7,13,0.42)');
        fc.fillStyle = bed;
        fc.fillRect(keyLeft, bedTop, keyRight - keyLeft, keyTop - bedTop);
        const guide = fc.createLinearGradient(0, waterfallTop, 0, keyTop);
        guide.addColorStop(0, 'rgba(248,233,206,0)');
        guide.addColorStop(1, 'rgba(248,233,206,0.16)');
        fc.fillStyle = guide;
        for (const k of keys) {
          if (k.midi % 12 === 0) {
            fc.fillRect(k.center - 0.6 * u, waterfallTop, 1.2 * u, keyTop - waterfallTop);
          }
        }
        const bakedKb = getBakedKeybed(keys, layout);
        if (bakedKb) {
          fc.drawImage(bakedKb.canvas, bakedKb.x, bakedKb.y);
        }
      }
    },
  } : undefined;
  ctx.save();
  const staticBaked = drawRoom(ctx, scene, frame, width, height, options?.displayTime ?? frame.time, motion.rush, options?.artwork, bakeStatic, options?.prebakedRoom);
  if (veil > 0) {
    mist(ctx, width * 0.32, height * 0.49, width * 0.64, height * 0.9, '#f4b482', veil * 0.22);
  }
  // Non-DOM consumers still draw the header shade inline; cached room frames fold it in.
  if (!hasCanvasSurface()) {
    const shade = ctx.createLinearGradient(0, 0, 0, 140 * layout.u);
    shade.addColorStop(0, 'rgba(10, 8, 14, 0.44)');
    shade.addColorStop(0.55, 'rgba(10, 8, 14, 0.22)');
    shade.addColorStop(1, 'rgba(10, 8, 14, 0)');
    ctx.fillStyle = shade;
    ctx.fillRect(0, 0, width, 140 * layout.u);
  }
  drawHeader(ctx, scene, frame, layout, active, colors, options);
  if (!layout.expanded) {
    drawMeasures(ctx, scene, layout, frame.time, position, visibility);
    drawBand(ctx, scene, frame, layout, active, colors, position, visibility, width, height, staticBaked);
  }
  if (active('harmony') && visibility > 0.001) {
    drawChordRail(ctx, scene, layout, frame.time, position, visibility);
  }
  if (hasWaterfall) {
    drawWaterfall(ctx, scene, frame.time, layout, active, colors, motion, visibility, options?.activeAudioStems, staticBaked);
  }
  ctx.restore();
  return frame;
}


/**
 * Pure, deterministic 60fps Single-Hero Canvas 2D stage renderer.
 * Defaults to the album-inspired Stage MV mode ('rhythmgame') and supports
 * ('pianoroll', 'melody', 'core', 'ribbons', 'horizon') + 4 adaptive genre styles.
 */
export function renderStageCanvasFrame(
  ctx: CanvasRenderingContext2D,
  baseScene: StageScene,
  time: number,
  width = 1920,
  height = 1080,
  options?: StageRenderOptions,
): StageFrameState {
  const mode: StageVisualMode = options?.mode ?? 'rhythmgame';
  const scene = options?.style ? applyStageStyle(baseScene, options.style) : baseScene;
  const frame = evaluateStageFrame(scene, time);

  if (mode === 'pianoroll') {
    renderPianoRollHero(ctx, scene, frame, width, height);
  } else if (mode === 'rhythmgame') {
    return renderRhythmGameHero(ctx, scene, frame, width, height, options);
  } else if (mode === 'melody') {
    renderGlidingMelodyHero(ctx, scene, frame, width, height);
  } else if (mode === 'ribbons') {
    renderFlowingRibbonsHero(ctx, scene, frame, width, height);
  } else if (mode === 'horizon') {
    render3DHorizonHero(ctx, scene, frame, width, height);
  } else {
    renderCentralCoreHero(ctx, scene, frame, width, height);
  }

  if (options?.showTitleWatermark !== false && mode !== 'pianoroll') {
    drawMinimalistWatermark(ctx, scene, frame, width, height);
  }

  return frame;
}
