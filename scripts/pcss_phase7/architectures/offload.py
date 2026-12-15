"""B06 pinned-memory saved-tensor transport, with counts for the current J0 update."""
import torch

from tools.exp18.common import require


class Capture:
    """A call-scoped wrapper. No hooks persist into validation or serialization."""

    def __init__(self, model, step):
        self.predict = model.predict
        self.step = step
        self.calls = self.packed = self.unpacked = self.bytes_out = self.bytes_in = 0

    def __call__(self, image, *args, **kwargs):
        require(not self.calls and torch.is_grad_enabled() and torch.is_autocast_enabled("cuda")
                and image.is_cuda and tuple(image.shape) == (28 if self.step % 21 == 0 else 32, 3, 640, 640),
                "Expected one native A image batch under CUDA AMP")
        self.calls += 1
        transport = torch.autograd.graph.save_on_cpu(pin_memory=True)
        pack, unpack = transport.pack_hook, transport.unpack_hook

        def count_out(tensor):
            device, saved = pack(tensor)
            if device.type == "cuda":
                require(saved.device.type == "cpu" and saved.is_pinned() and saved.dtype == tensor.dtype,
                        "Expected lossless pinned tensor transport")
                self.packed += 1
                self.bytes_out += saved.numel() * saved.element_size()
            return device, saved

        def count_in(saved):
            value = unpack(saved)
            if saved[0].type == "cuda":
                require(value.device == saved[0] and value.dtype == saved[1].dtype, "Saved tensor return device")
                self.unpacked += 1
                self.bytes_in += value.numel() * value.element_size()
            return value

        transport.pack_hook, transport.unpack_hook = count_out, count_in
        with transport:
            return self.predict(image, *args, **kwargs)

    def receipt(self):
        require(self.calls == 1 and min(self.packed, self.unpacked, self.bytes_out, self.bytes_in) > 0,
                "No native forward saved-tensor round trip")
        return dict(scope="native_A_predict_only", pin_memory=True, calls=self.calls, packed=self.packed,
                    unpacked=self.unpacked, device_to_host_bytes=self.bytes_out, host_to_device_bytes=self.bytes_in)
