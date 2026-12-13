from pathlib import Path
from microtensor_subnet.validator import duplicates as D
W = Path("/workspace/sn129/work"); base = W / "Qwen3.5-4B"
a = D.sketch_weights(W / "slm_step9998", base); b = D.sketch_weights(W / "slm_step9997", base)
print("sketch similarity, receipt-pass model vs committed model:", round(D.similarity(a, b), 4), "(duplicate at >=", D.SKETCH_SIMILARITY, ")")
