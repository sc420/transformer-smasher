export function lastTokenLogits(logits: {
  data: Float32Array;
  dims: readonly number[];
}): Float32Array {
  const vocab = logits.dims[logits.dims.length - 1];
  const seq = logits.dims[logits.dims.length - 2];
  const offset = (seq - 1) * vocab;
  return logits.data.subarray(offset, offset + vocab);
}

export function pickNextToken(
  lastLogits: Float32Array,
  banned: ReadonlySet<number>,
  nthBest: number,
): number | null {
  const rank = healthyNthBest(nthBest);
  const ranked: { id: number; value: number }[] = [];
  for (let id = 0; id < lastLogits.length; id += 1) {
    if (banned.has(id)) {
      continue;
    }
    const value = lastLogits[id];
    if (value === Number.NEGATIVE_INFINITY) {
      continue;
    }
    ranked.push({ id, value });
  }
  if (ranked.length === 0) {
    return null;
  }
  ranked.sort((left, right) => right.value - left.value || left.id - right.id);
  const index = Math.min(rank, ranked.length) - 1;
  return ranked[index].id;
}

function healthyNthBest(nthBest: number): number {
  if (!Number.isFinite(nthBest) || nthBest < 1) {
    return 1;
  }
  return Math.floor(nthBest);
}
