"use strict";
// Every number the page shows. All from the Banking77 run; nothing here is estimated unless it says so.
(() => {
  const D = (globalThis.Distiller ??= {});

  const TOTAL = 1959;                         // held-out test requests
  const PICK = { kept: 1783, wrong: 70, cutoff: 0.7705 }; // what Distiller chose for the 0.5B student

  // The two students, on the same requests: runs/banking77/models/{llm-lora,encoder}/routing.json
  const BATCHES = [
    { name: "Batch 1", by: "Qwen2.5-0.5B with LoRA", kept: PICK.kept, wrong: PICK.wrong },
    { name: "Batch 2", by: "RoBERTa classifier", kept: 1824, wrong: 88 },
  ];

  // runs/banking77/models/llm-lora/routing.json: [share kept, accuracy on kept, cut-off]
  const CURVE = [
    [0.05, 0.9796, 1], [0.1001, 0.9898, 1], [0.1501, 0.9932, 1], [0.2001, 0.9923, 1], [0.2501, 0.9939, 0.9997],
    [0.3002, 0.9932, 0.9992], [0.3502, 0.9927, 0.9985], [0.4002, 0.9923, 0.9979], [0.4502, 0.9921, 0.9959], [0.4997, 0.9918, 0.9928],
    [0.5498, 0.9916, 0.9888], [0.5998, 0.9906, 0.9833], [0.6498, 0.9882, 0.9734], [0.6998, 0.9854, 0.9575], [0.7499, 0.9843, 0.9315],
    [0.7999, 0.9789, 0.905], [0.8499, 0.973, 0.8765], [0.8999, 0.9626, 0.7926], [PICK.kept / TOTAL, 1 - PICK.wrong / PICK.kept, PICK.cutoff],
    [0.95, 0.9452, 0.6462], [1, 0.9158, 0],
  ];

  // Line the requests up from least sure (rank 0) to most sure, and mark the ones the student got wrong.
  // The run reports totals at each point of the curve, so counts there are exact; which request inside
  // a step was wrong is not recorded, so wrong ones are spread evenly within it.
  const wrong = new Uint8Array(TOTAL);
  let keptBefore = 0, wrongBefore = 0;
  for (const [share, accuracy] of CURVE) {
    const kept = Math.round(share * TOTAL), bad = Math.round(kept * (1 - accuracy)), size = kept - keptBefore, add = bad - wrongBefore;
    for (let i = 0; i < add; i++) wrong[TOTAL - 1 - keptBefore - Math.floor(((i + 0.5) / add) * size)] = 1;
    keptBefore = kept; wrongBefore = bad;
  }
  const wrongFrom = new Uint16Array(TOTAL + 1); // wrong answers among ranks >= i
  for (let i = TOTAL - 1; i >= 0; i--) wrongFrom[i] = wrongFrom[i + 1] + wrong[i];

  // What happens when the student keeps every request from this rank up.
  function at(rank) {
    rank = Math.max(0, Math.min(TOTAL - 98, Math.round(rank)));
    const kept = TOTAL - rank, bad = wrongFrom[rank], share = kept / TOTAL;
    let k = 1;
    while (k < CURVE.length - 1 && CURVE[k][0] < share) k++;
    const [s0, , c0] = CURVE[k - 1], [s1, , c1] = CURVE[k], t = Math.max(0, Math.min(1, (share - s0) / (s1 - s0)));
    return { rank, kept, returned: rank, wrong: bad, right: kept - bad, share, accuracy: 1 - bad / kept, cutoff: c0 + (c1 - c0) * t };
  }

  D.data = { TOTAL, PICK, BATCHES, CURVE, wrong, at, pickRank: TOTAL - PICK.kept, target: 0.95 };
})();
