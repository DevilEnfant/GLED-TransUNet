import time
import torch
from torch.profiler import profile, ProfilerActivity


def efficiency_metrics(model):
    warmup, iters, repeats = (50, 200, 3)
    params = sum((p.numel() for p in model.parameters())) / 1000000.0
    device = next(model.parameters()).device
    if device.type != 'cuda':
        return ({'Params_M': params, 'GFLOPs_512': None, 'FPS_4090_BS1': None}, {'error': 'CUDA GPU required for 512 profiling/FPS'})
    model.eval()
    x = torch.randn(1, 3, 512, 512, device=device)
    notes = {'input': [1, 3, 512, 512],
        'precision': 'FP32',
        'device_name': torch.cuda.get_device_name(device),
        'torch': torch.__version__,
        'profiling_note': 'torch.profiler with_flops counts eligible convolution/matmul operations; some pointwise, normalization and interpolation operators may be uncounted. Report as estimated FLOPs.',
        'fps_eligible': 'RTX 4090' in torch.cuda.get_device_name(device)}
    try:
        with torch.inference_mode():
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                with_flops=True,
                record_shapes=False) as prof:
                model(x)
                torch.cuda.synchronize(device)
        total = sum((evt.flops for evt in prof.key_averages() if getattr(evt, 'flops', 0)))
        flop = total / 1000000000.0 if total > 0 else None
        notes['flops_source'] = 'torch.profiler (eligible aten operators)'
        notes['counted_flops'] = int(total)
    except Exception as exc:
        flop = None
        notes['flops_error'] = repr(exc)
    fps = None
    if notes['fps_eligible']:
        samples = []
        with torch.inference_mode():
            for _ in range(repeats):
                for _ in range(warmup):
                    model(x)
                torch.cuda.synchronize(device)
                start = time.perf_counter()
                for _ in range(iters):
                    model(x)
                torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - start
                samples.append(iters / elapsed)
        fps = sum(samples) / len(samples)
        notes['fps_repeats'] = samples
        notes['fps_warmup'] = warmup
        notes['fps_forward_iters_each_repeat'] = iters
    return ({'Params_M': params, 'GFLOPs_512': flop, 'FPS_4090_BS1': fps}, notes)
