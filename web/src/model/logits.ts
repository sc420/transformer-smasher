type TokenScore = {
  id: number;
  value: number;
};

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
  const best: TokenScore[] = [];
  for (let id = 0; id < lastLogits.length; id += 1) {
    if (banned.has(id)) {
      continue;
    }
    const value = lastLogits[id];
    if (value === Number.NEGATIVE_INFINITY) {
      continue;
    }
    keepBest(best, { id, value }, rank);
  }
  if (best.length === 0) {
    return null;
  }
  best.sort((left, right) => right.value - left.value || left.id - right.id);
  const index = Math.min(rank, best.length) - 1;
  return best[index].id;
}

function healthyNthBest(nthBest: number): number {
  if (!Number.isFinite(nthBest) || nthBest < 1) {
    return 1;
  }
  return Math.floor(nthBest);
}

function keepBest(best: TokenScore[], candidate: TokenScore, rank: number): void {
  if (best.length < rank) {
    best.push(candidate);
    return;
  }
  const worst = worstIndex(best);
  if (isBetter(candidate, best[worst])) {
    best[worst] = candidate;
  }
}

function worstIndex(best: TokenScore[]): number {
  let worst = 0;
  for (let i = 1; i < best.length; i += 1) {
    if (isBetter(best[worst], best[i])) {
      worst = i;
    }
  }
  return worst;
}

function isBetter(left: TokenScore, right: TokenScore): boolean {
  return left.value > right.value || (left.value === right.value && left.id < right.id);
}
