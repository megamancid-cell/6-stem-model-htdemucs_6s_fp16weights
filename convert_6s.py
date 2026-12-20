import torch
import coremltools as ct
from demucs.pretrained import get_model

# Stereo 44.1 kHz chunk size matching HTDemucs 6s (~7.8s window)
SEGMENT_SAMPLES = 343980

class HTDemucs6sWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, wav):
        # Input:  [1, 2, 343980] float32 stereo waveform
        # Output: [1, 6, 2, 343980] (drums, bass, other, vocals, guitar, piano)
        return self.model(wav)

def main():
    print("Loading htdemucs_6s from PyTorch...")
    bag = get_model("htdemucs_6s")
    model = bag.models[0] if hasattr(bag, "models") else bag
    model.eval().cpu()

    print("Stem order:", getattr(model, "sources", "unknown"))

    wrapper = HTDemucs6sWrapper(model).eval()
    example = torch.zeros(1, 2, SEGMENT_SAMPLES, dtype=torch.float32)

    print("Tracing model...")
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, example, check_trace=False)

    print("Converting to CoreML (.mlpackage, FP16)...")
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="audio", shape=example.shape, dtype=float)],
        outputs=[ct.TensorType(name="stems", dtype=float)],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.ALL,
        minimum_deployment_target=ct.target.iOS16,
    )

    out_path = "separator-6s.mlpackage"
    mlmodel.save(out_path)
    print(f"Saved {out_path}")
    print("Spec inputs :", [(i.name, str(i.type)) for i in mlmodel.get_spec().description.input])
    print("Spec outputs:", [(o.name, str(o.type)) for o in mlmodel.get_spec().description.output])

if __name__ == "__main__":
    main()
