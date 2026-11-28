import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { constants, crc32, deflateSync, inflateSync } from 'node:zlib';

const signature = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);

type Encoding = {
  colourType: number;
  channels: number;
  pixels: Buffer;
  palette?: Buffer;
  transparency?: Buffer;
};

type Trial = { encoding: Encoding; raw: Buffer; compressed: Buffer; size: number };

function paeth(left: number, above: number, corner: number): number {
  const leftDistance = Math.abs(above - corner);
  const aboveDistance = Math.abs(left - corner);
  const cornerDistance = Math.abs(left + above - 2 * corner);
  if (leftDistance <= aboveDistance && leftDistance <= cornerDistance) return left;
  return aboveDistance <= cornerDistance ? above : corner;
}

function readRgba(png: Buffer) {
  if (!png.subarray(0, 8).equals(signature) || png.toString('ascii', 12, 16) !== 'IHDR' ||
      png[24] !== 8 || png[25] !== 6 || png[26] !== 0 || png[27] !== 0 || png[28] !== 0) {
    throw new Error('Expected a non-interlaced RGBA8 PNG.');
  }
  const width = png.readUInt32BE(16);
  const height = png.readUInt32BE(20);
  const stride = width * 4;
  const rowLength = stride + 1;
  const chunks: Buffer[] = [];
  for (let offset = 8; offset + 12 <= png.length;) {
    const length = png.readUInt32BE(offset);
    const type = png.toString('ascii', offset + 4, offset + 8);
    if (offset + length + 12 > png.length) throw new Error('Truncated PNG chunk.');
    if (type === 'IDAT') chunks.push(png.subarray(offset + 8, offset + 8 + length));
    if (type === 'IEND') break;
    offset += length + 12;
  }
  const raw = inflateSync(Buffer.concat(chunks), { maxOutputLength: rowLength * height });
  if (raw.length !== rowLength * height) throw new Error('Unexpected PNG pixel data length.');
  const pixels = Buffer.alloc(stride * height);
  for (let y = 0; y < height; y++) {
    const line = y * stride;
    const start = y * rowLength;
    const filter = raw[start];
    if (filter === 0) {
      raw.copy(pixels, line, start + 1, start + rowLength);
      continue;
    }
    if (filter > 4) throw new Error('Unknown PNG filter.');
    for (let x = 0; x < stride; x++) {
      const left = x >= 4 ? pixels[line + x - 4] : 0;
      const above = y > 0 ? pixels[line + x - stride] : 0;
      const corner = y > 0 && x >= 4 ? pixels[line + x - stride - 4] : 0;
      let predictor = left;
      if (filter === 2) predictor = above;
      if (filter === 3) predictor = (left + above) >>> 1;
      if (filter === 4) predictor = paeth(left, above, corner);
      pixels[line + x] = raw[start + 1 + x] + predictor;
    }
  }
  return { width, height, pixels };
}

function directEncoding(rgba: Buffer): Encoding | undefined {
  let greyscale = true;
  let opaque = true;
  let canUseTransparentKey = true;
  let transparentColour = -1;
  for (let p = 0; p < rgba.length; p += 4) {
    const [red, green, blue, alpha] = [rgba[p], rgba[p + 1], rgba[p + 2], rgba[p + 3]];
    greyscale &&= red === green && green === blue;
    if (alpha === 255) continue;
    opaque = false;
    if (!canUseTransparentKey) continue;
    const colour = (red << 16) | (green << 8) | blue;
    if (alpha !== 0 || (transparentColour !== -1 && colour !== transparentColour)) {
      canUseTransparentKey = false;
    } else {
      transparentColour = colour;
    }
  }

  if (!opaque && canUseTransparentKey) {
    for (let p = 0; p < rgba.length; p += 4) {
      if (rgba[p + 3] === 255 && (rgba.readUInt32BE(p) >>> 8) === transparentColour) {
        canUseTransparentKey = false;
        break;
      }
    }
  }

  const omitAlpha = opaque || canUseTransparentKey;
  if (!greyscale && !omitAlpha) return;
  const channels = (greyscale ? 1 : 3) + (omitAlpha ? 0 : 1);
  const pixels = Buffer.allocUnsafe(rgba.length / 4 * channels);
  for (let p = 0, q = 0; p < rgba.length; p += 4) {
    pixels[q++] = rgba[p];
    if (!greyscale) {
      pixels[q++] = rgba[p + 1];
      pixels[q++] = rgba[p + 2];
    }
    if (!omitAlpha) pixels[q++] = rgba[p + 3];
  }

  let transparency: Buffer | undefined;
  if (!opaque && omitAlpha) {
    transparency = greyscale
      ? Buffer.from([0, transparentColour & 255])
      : Buffer.from([0, transparentColour >>> 16, 0, (transparentColour >>> 8) & 255, 0, transparentColour & 255]);
  }
  return { colourType: greyscale ? (omitAlpha ? 0 : 4) : 2, channels, pixels, transparency };
}

function indexedEncodings(rgba: Buffer): Encoding[] {
  const frequencies = new Map<number, number>();
  for (let p = 0; p < rgba.length; p += 4) {
    const colour = rgba.readUInt32BE(p);
    frequencies.set(colour, (frequencies.get(colour) ?? 0) + 1);
    if (frequencies.size > 256) return [];
  }

  const original = [...frequencies.keys()];
  const byColour = [...original].sort((a, b) => a - b);
  const byFrequency = [...original].sort((a, b) => frequencies.get(b)! - frequencies.get(a)! || a - b);
  const layouts = [original, byColour, byFrequency].filter((colours, index, all) =>
    !all.slice(0, index).some(previous => previous.every((value, i) => value === colours[i])),
  );
  return layouts.map(colours => {
    const palette = Buffer.allocUnsafe(colours.length * 3);
    const alpha = Buffer.allocUnsafe(colours.length);
    const indexes = new Map<number, number>();
    let alphaSize = 0;
    colours.forEach((colour, index) => {
      indexes.set(colour, index);
      palette[index * 3] = colour >>> 24;
      palette[index * 3 + 1] = colour >>> 16;
      palette[index * 3 + 2] = colour >>> 8;
      alpha[index] = colour & 255;
      if (alpha[index] !== 255) alphaSize = index + 1;
    });
    const pixels = Buffer.allocUnsafe(rgba.length / 4);
    for (let p = 0, q = 0; p < rgba.length; p += 4, q++) pixels[q] = indexes.get(rgba.readUInt32BE(p))!;
    return { colourType: 3, channels: 1, pixels, palette, transparency: alphaSize ? alpha.subarray(0, alphaSize) : undefined };
  });
}

function filterTrials(encoding: Encoding, width: number, height: number): Buffer[] {
  const { pixels, channels } = encoding;
  const stride = width * channels;
  const rowLength = stride + 1;
  const fixed = Array.from({ length: 5 }, () => Buffer.allocUnsafe(height * rowLength));
  const magnitude = Buffer.allocUnsafe(height * rowLength);
  const context = Buffer.allocUnsafe(height * rowLength);
  const counters = new Uint32Array(256);
  const information = new Float64Array(stride + 1);
  for (let i = 1; i <= stride; i++) information[i] = i * Math.log2(i);
  let lastFilter = 4;

  for (let y = 0; y < height; y++) {
    const line = y * stride;
    const row = y * rowLength;
    const previousRow = row - rowLength;
    for (let filter = 0; filter < 5; filter++) fixed[filter][row] = filter;
    for (let x = 0; x < stride; x++) {
      const value = pixels[line + x];
      const left = x >= channels ? pixels[line + x - channels] : 0;
      const above = y > 0 ? pixels[line + x - stride] : 0;
      const corner = y > 0 && x >= channels ? pixels[line + x - stride - channels] : 0;
      const out = row + 1 + x;
      fixed[0][out] = value;
      fixed[1][out] = value - left;
      fixed[2][out] = value - above;
      fixed[3][out] = value - ((left + above) >>> 1);
      fixed[4][out] = value - paeth(left, above, corner);
    }

    // Prefer a small residual in one trial, and repetition between neighbouring rows in another.
    let minMagnitude = Infinity;
    let maxContext = -Infinity;
    let magnitudeFilter = 0;
    let contextFilter = 0;
    for (let filter = 0; filter < 5; filter++) {
      const data = fixed[filter];
      let sum = 0;
      let matches = 0;
      counters.fill(0);
      for (let x = 1; x < rowLength; x++) {
        const value = data[row + x];
        sum += Math.min(value, 256 - value);
        counters[value]++;
        if (y > 0 && value === context[previousRow + x]) matches++;
        if (x > channels && value === data[row + x - channels]) matches++;
      }
      let contextScore = matches * 0.8 + (lastFilter === filter ? 12 : 0);
      for (const count of counters) contextScore += information[count];
      if (sum < minMagnitude) {
        minMagnitude = sum;
        magnitudeFilter = filter;
      }
      if (contextScore > maxContext) {
        maxContext = contextScore;
        contextFilter = filter;
      }
    }
    fixed[magnitudeFilter].copy(magnitude, row, row, row + rowLength);
    fixed[contextFilter].copy(context, row, row, row + rowLength);
    lastFilter = contextFilter;
  }
  return [...fixed, magnitude, context];
}

function totalSize(encoding: Encoding, compressed: Buffer): number {
  return 57 + compressed.length +
    (encoding.palette ? 12 + encoding.palette.length : 0) +
    (encoding.transparency ? 12 + encoding.transparency.length : 0);
}

function pngChunk(name: string, data: Buffer): Buffer {
  const chunk = Buffer.allocUnsafe(12 + data.length);
  chunk.writeUInt32BE(data.length, 0);
  chunk.write(name, 4, 'ascii');
  data.copy(chunk, 8);
  chunk.writeUInt32BE(crc32(chunk.subarray(4, -4)), chunk.length - 4);
  return chunk;
}

function encodePng(trial: Trial, width: number, height: number): Buffer {
  const header = Buffer.alloc(13);
  header.writeUInt32BE(width, 0);
  header.writeUInt32BE(height, 4);
  header[8] = 8;
  header[9] = trial.encoding.colourType;
  const chunks = [signature, pngChunk('IHDR', header)];
  if (trial.encoding.palette) chunks.push(pngChunk('PLTE', trial.encoding.palette));
  if (trial.encoding.transparency) chunks.push(pngChunk('tRNS', trial.encoding.transparency));
  return Buffer.concat([...chunks, pngChunk('IDAT', trial.compressed), pngChunk('IEND', Buffer.alloc(0))]);
}

function squeeze(png: Buffer): Buffer {
  const { pixels, width, height } = readRgba(png);
  const rgba: Encoding = { colourType: 6, channels: 4, pixels };
  const reduced = directEncoding(pixels);
  const encodings = [rgba, ...(reduced ? [reduced] : []), ...indexedEncodings(pixels)];
  const finalists: Trial[] = [];
  let baseline: Trial | undefined;
  for (const encoding of encodings) {
    const trials = filterTrials(encoding, width, height).map((raw, filter): Trial => {
      const compressed = deflateSync(raw, { level: 6 });
      const trial = { encoding, raw, compressed, size: totalSize(encoding, compressed) };
      if (encoding === rgba && filter === 4) baseline = trial;
      return trial;
    });
    trials.sort((a, b) => a.size - b.size);
    finalists.push(...trials.slice(0, 3));
  }

  finalists.sort((a, b) => a.size - b.size);
  let best = finalists[0];
  const shortlist = finalists.slice(0, 4);
  if (baseline && !shortlist.includes(baseline)) shortlist.push(baseline);

  for (const trial of shortlist) {
    const options = [
      { level: 9 },
      { level: 9, memLevel: 9 },
      { level: 9, memLevel: 9, strategy: constants.Z_FILTERED },
      { level: 8, memLevel: 8 },
    ];
    for (const option of options) {
      const compressed = deflateSync(trial.raw, option);
      const size = totalSize(trial.encoding, compressed);
      if (size < best.size) best = { ...trial, compressed, size };
    }
  }
  return encodePng(best, width, height);
}

const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const instance of readdirSync(inputDir, { withFileTypes: true }).filter(entry => entry.isDirectory()).map(entry => entry.name).sort()) {
  const result = squeeze(readFileSync(join(inputDir, instance, 'image.png')));
  const target = join(outputDir, instance);
  mkdirSync(target, { recursive: true });
  writeFileSync(join(target, 'image.png'), result);
}
