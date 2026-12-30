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

  // Rank 1 is healthy decode. Argmax is faster than keeping the top n.
  if (rank === 1) {
    return argmaxToken(lastLogits, banned);
  }
  return nthBestToken(lastLogits, banned, rank);
}

function healthyNthBest(nthBest: number): number {
  if (!Number.isFinite(nthBest) || nthBest < 1) {
    return 1;
  }
  return Math.floor(nthBest);
}

function argmaxToken(
  lastLogits: Float32Array,
  banned: ReadonlySet<number>,
): number | null {
  // Empty bans skip Set.has. That lookup slows a full vocab scan.
  if (banned.size === 0) {
    return argmaxWithoutBans(lastLogits);
  }
  let bestId = -1;
  let bestValue = Number.NEGATIVE_INFINITY;
  for (let id = 0; id < lastLogits.length; id += 1) {
    if (banned.has(id)) {
      continue;
    }
    const value = lastLogits[id];
    if (value > bestValue) {
      bestValue = value;
      bestId = id;
    }
  }
  return bestId < 0 ? null : bestId;
}

function argmaxWithoutBans(lastLogits: Float32Array): number | null {
  let bestId = -1;
  let bestValue = Number.NEGATIVE_INFINITY;
  for (let id = 0; id < lastLogits.length; id += 1) {
    const value = lastLogits[id];
    if (value > bestValue) {
      bestValue = value;
      bestId = id;
    }
  }
  return bestId < 0 ? null : bestId;
}

function nthBestToken(
  lastLogits: Float32Array,
  banned: ReadonlySet<number>,
  rank: number,
): number | null {
  const best: TokenScore[] = [];
  const checkBans = banned.size > 0;
  for (let id = 0; id < lastLogits.length; id += 1) {
    if (checkBans && banned.has(id)) {
      continue;
    }
    const value = lastLogits[id];
    if (value === Number.NEGATIVE_INFINITY) {
      continue;
    }
    keepBest(best, id, value, rank);
  }
  if (best.length === 0) {
    return null;
  }
  best.sort((left, right) => right.value - left.value || left.id - right.id);
  const index = Math.min(rank, best.length) - 1;
  return best[index].id;
}

function keepBest(best: TokenScore[], id: number, value: number, rank: number): void {
  if (best.length < rank) {
    best.push({ id, value });
    return;
  }
  const worst = worstIndex(best);
  const current = best[worst];
  if (value > current.value || (value === current.value && id < current.id)) {
    current.id = id;
    current.value = value;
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
