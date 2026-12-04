// Pure-JS local binary provenance & AI metadata inspector (images, video, audio).
// Mirrors forensix/provenance/metadata.py honesty rules:
// - Positive AI generator tags / IPTC trainedAlgorithmicMedia -> verdict="ai_generated", label="fake"
// - C2PA JUMBF container presence -> noted clearly (full crypto verification available in Python/API)
// - Absence of metadata NEVER claims "real" -> verdict="no_decisive_evidence", label=null.

const AI_GENERATORS_RE = /\b(midjourney|dall[- ]?e(?:\s*[23])?|stable\s*diffusion|automatic1111|comfyui|invokeai|novelai|adobe\s*firefly|ideogram|leonardo\.ai|runway\s*gen[- ]?\d|sora|kling\s*ai|pika\s*labs|luma\s*dream\s*machine|flux\.1|elevenlabs|suno|udio|heygen|synthesia|remaker)\b/i;
const EDITORS_RE = /\b(adobe\s*photoshop|gimp|lightroom|canva|capcut|premiere|davinci\s*resolve|ffmpeg|lavf\d+)\b/i;
// IPTC digital source types, as forensix/provenance (c2pa_check.py, metadata.py): these declare generative AI ...
const IPTC_AI_RE = /digitalsourcetype\/(trainedAlgorithmicMedia|compositeWithTrainedAlgorithmicMedia|compositeSynthetic|trainedAlgorithmicData)\b|\b(trainedAlgorithmicMedia|compositeWithTrainedAlgorithmicMedia|compositeSynthetic|trainedAlgorithmicData)\b/i;
// ... and these declare algorithmic processing that isn't generative AI (Python: "ai_enhanced", not "fake").
const IPTC_ENHANCED_RE = /digitalsourcetype\/(algorithmicallyEnhanced|algorithmicMedia)\b/i;
const A1111_RE = /Steps:\s*\d+.*Sampler:/is;
const COMFY_RE = /"class_type"\s*:\s*"(?:KSampler|CLIPTextEncode|CheckpointLoaderSimple|VAEDecode)"/;

function readAscii(bytes, start, len) {
  let out = "";
  const end = Math.min(bytes.length, start + len);
  for (let i = start; i < end; i++) {
    const c = bytes[i];
    out += (c >= 32 && c <= 126) || c === 10 || c === 13 || c === 9 ? String.fromCharCode(c) : " ";
  }
  return out;
}

function parsePngChunks(bytes) {
  const texts = [];
  let hasC2pa = false;
  if (bytes.length < 8 || bytes[0] !== 0x89 || bytes[1] !== 0x50 || bytes[2] !== 0x4e || bytes[3] !== 0x47) {
    return { texts, hasC2pa };
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let off = 8;
  while (off + 8 <= bytes.length) {
    const len = view.getUint32(off);
    const type = readAscii(bytes, off + 4, 4);
    const dataStart = off + 8;
    const dataEnd = Math.min(bytes.length, dataStart + len);
    if (type === "tEXt" || type === "iTXt") {
      texts.push(readAscii(bytes, dataStart, Math.min(len, 65536)));
    } else if (type === "caBX") {
      hasC2pa = true;
    }
    if (type === "IEND") break;
    off = dataEnd + 4;
  }
  return { texts, hasC2pa };
}

function parseJpegSegments(bytes) {
  const texts = [];
  let hasC2pa = false;
  if (bytes.length < 4 || bytes[0] !== 0xff || bytes[1] !== 0xd8) {
    return { texts, hasC2pa };
  }
  let off = 2;
  while (off + 4 <= bytes.length) {
    if (bytes[off] !== 0xff) break;
    while (off < bytes.length && bytes[off] === 0xff) off++;
    if (off >= bytes.length) break;
    const marker = bytes[off++];
    if (marker === 0xda || marker === 0xd9) break; // SOS / EOI
    if (off + 2 > bytes.length) break;
    const segLen = (bytes[off] << 8) | bytes[off + 1];
    const dataStart = off + 2;
    const dataLen = Math.max(0, segLen - 2);
    if (marker === 0xe1 || marker === 0xfe || marker === 0xed) {
      texts.push(readAscii(bytes, dataStart, Math.min(dataLen, 65536)));
    } else if (marker === 0xeb) {
      // APP11 JUMBF box (C2PA Content Credentials)
      // the whole segment: a C2PA manifest's assertions (e.g. digitalSourceType) sit far past its first 4 KB
      const seg = readAscii(bytes, dataStart, dataLen);
      if (seg.includes("c2pa") || seg.includes("jumb")) {
        hasC2pa = true;
        texts.push(seg);
      }
    }
    off += segLen;
  }
  return { texts, hasC2pa };
}

// Metadata is text, so the scan keeps only runs of at least MIN_TEXT_RUN printable bytes (like `strings`).
// Reading raw compressed media as text matched short generator names such as "sora" or "udio" by chance:
// 6 of 10,751 real audio/video files were labelled AI-generated. With runs of 8+, none were, and metadata
// such as "Made with Sora" (MP4), "udio" (FLAC) and "ElevenLabs" (MP3) is still found.
const MIN_TEXT_RUN = 8;
function textRuns(bytes, start, len) {
  const out = [];
  const end = Math.min(bytes.length, start + len);
  let runStart = -1;
  for (let i = start; i <= end; i++) {
    const c = i < end ? bytes[i] : 0;
    const printable = (c >= 32 && c <= 126) || c === 9 || c === 10 || c === 13;
    if (printable && runStart < 0) runStart = i;
    if (!printable && runStart >= 0) {
      if (i - runStart >= MIN_TEXT_RUN) out.push(readAscii(bytes, runStart, i - runStart));
      runStart = -1;
    }
  }
  return out.join("\n");
}

function scanGenericHeader(bytes) {
  // Scan the text in the first 128 KB and last 64 KB for XMP/IPTC/C2PA/MP4 udta metadata atoms
  const head = textRuns(bytes, 0, 131072);
  const tailStart = Math.max(0, bytes.length - 65536);
  const tail = tailStart > 0 ? textRuns(bytes, tailStart, bytes.length - tailStart) : "";
  const combined = head + "\n" + tail;
  const hasC2pa = /c2pa\.claim|c2pa\.actions|jumb.*c2pa/i.test(combined);
  return { texts: [combined], hasC2pa };
}

export function inspectProvenance(arrayBuffer) {
  const bytes = new Uint8Array(arrayBuffer);
  const findings = [];
  let texts = [];
  let hasC2pa = false;

  if (bytes.length >= 8 && bytes[0] === 0x89 && bytes[1] === 0x50) {
    const p = parsePngChunks(bytes);
    texts = p.texts;
    hasC2pa = p.hasC2pa;
  } else if (bytes.length >= 4 && bytes[0] === 0xff && bytes[1] === 0xd8) {
    const j = parseJpegSegments(bytes);
    texts = j.texts;
    hasC2pa = j.hasC2pa;
  } else {
    const g = scanGenericHeader(bytes);
    texts = g.texts;
    hasC2pa = g.hasC2pa;
  }

  const blob = texts.join("\n");

  if (A1111_RE.test(blob)) {
    findings.push({ code: "meta.sd_parameters", severity: "high", detail: "Automatic1111 / Stable Diffusion generation parameters found in metadata." });
  }
  if (COMFY_RE.test(blob)) {
    findings.push({ code: "meta.comfyui", severity: "high", detail: "ComfyUI generation workflow graph found in metadata." });
  }
  const iptcAi = blob.match(IPTC_AI_RE);
  if (iptcAi) {
    findings.push({ code: "meta.iptc_ai", severity: "high", detail: `IPTC digital source type declares generative-AI media (${iptcAi[1] || iptcAi[2]}).` });
  } else {
    const iptcEnh = blob.match(IPTC_ENHANCED_RE);
    if (iptcEnh) {
      findings.push({ code: "meta.iptc_enhanced", severity: "info", detail: `IPTC digital source type declares algorithmic processing (${iptcEnh[1]}), not generative AI.` });
    }
  }
  const genMatch = blob.match(AI_GENERATORS_RE);
  if (genMatch) {
    findings.push({ code: "meta.generator_tool", severity: "high", detail: `AI generator signature found in file metadata: "${genMatch[0]}".` });
  }
  const edMatch = blob.match(EDITORS_RE);
  if (edMatch) {
    findings.push({ code: "meta.editor", severity: "info", detail: `Editing or re-encoding tool noted in metadata: "${edMatch[0]}".` });
  }
  if (hasC2pa) {
    findings.push({
      code: "c2pa.present",
      severity: "info",
      detail: "C2PA Content Credentials container detected (use ForensiX Python/CLI for full X.509 cryptographic signature verification).",
    });
  }

  const aiHit = findings.some((f) => f.severity === "high");
  if (aiHit) {
    return {
      verdict: "ai_generated",
      label: "fake",
      hasC2pa,
      findings,
      summary: findings.find((f) => f.severity === "high").detail,
    };
  }
  if (findings.length > 0) {
    return {
      verdict: "edited_or_c2pa",
      label: null,
      hasC2pa,
      findings,
      summary: findings[0].detail,
    };
  }
  return {
    verdict: "no_decisive_evidence",
    label: null,
    hasC2pa: false,
    findings: [],
    summary: "No AI generator metadata or C2PA credentials found (absence does not prove authenticity; social platforms strip metadata).",
  };
}
