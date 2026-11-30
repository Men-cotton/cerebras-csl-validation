# Whole ogbn-arxiv host completion

The original `arxiv-whole-p32` case supplies 169,343 vertices, 2,315,598
directed arcs per sparse layer and the trained 128 → 16 → 40 GraphSAGE
checkpoint. Each call performs 441 windows of raw feature projection,
441 of first-layer aggregation with ReLU, and 441 of final aggregation and
classification. The model uses the nine live hidden channels of the frozen
input. The worker reconstructs the complete 16-channel hidden tensor for audit.

The 32 compute PEs keep their weights across 10 full warmups and 30 timed
passes of the original input. Tungsten adds a row of 32 collection PEs.
Its owner and collector now use a 32-bit outer frame counter for 52,920
frames in a single boot. The three numerical phases and the wire format
come from the original 32-PE implementation.

The worker reads a monotonic host clock before packing the first window.
The primary stop is the synchronous return of the last logits window.
A second stop follows original-ID placement of the last output. Both include
input-window construction, transfers, all intermediate host gathers,
redistribution, and final reply transfer. Input files, schedule preparation,
program loading, FP64 checks and archiving are outside the interval.
Only the first warmup uploads the weights. On the H100, graph and features
also fit on the device, and the final CUDA event completes before logits are
copied to the host.

Every repetition checks all hidden values and logits against the original
16-channel model in FP64 and checks all classes. The return contains both
clock endpoints per pass, medians and output hashes plus the final tensors.
The appliance adapter rechecks the timings and tensors after download.
