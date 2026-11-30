import torch
from torch.overrides import TorchFunctionMode
import numpy as np
from io import BytesIO
from pkgutil import get_data

_DEVICE_CONSTRUCTOR = {
    # standard ones
    torch.empty,
    torch.empty_strided,
    torch.empty_quantized,
    torch.empty_like,
    torch.ones,
    torch.arange,
    torch.bartlett_window,
    torch.blackman_window,
    torch.eye,
    torch.fft.fftfreq,
    torch.fft.rfftfreq,
    torch.full,
    torch.fill,
    torch.hamming_window,
    torch.hann_window,
    torch.kaiser_window,
    torch.linspace,
    torch.logspace,
    torch.nested.nested_tensor,
    # torch.normal,
    torch.ones,
    torch.rand,
    torch.randn,
    torch.randint,
    torch.randperm,
    torch.range,
    torch.sparse_coo_tensor,
    torch.sparse_compressed_tensor,
    torch.sparse_csr_tensor,
    torch.sparse_csc_tensor,
    torch.sparse_bsr_tensor,
    torch.sparse_bsc_tensor,
    torch.tril_indices,
    torch.triu_indices,
    torch.vander,
    torch.zeros,
    torch.zeros_like,
    torch.asarray,
    # weird ones
    torch.tensor,
    torch.as_tensor,
}



class DeviceMode(TorchFunctionMode):
    def __init__(self, device):
        self.device = torch.device(device)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        if func in _DEVICE_CONSTRUCTOR:
            if kwargs.get('device') is None:
                kwargs['device'] = self.device
            return func(*args, **kwargs)
        return func(*args, **kwargs)
    

def setDevice():
    if torch.cuda.is_available(): # cuda gpus
        device = torch.device("cuda")
        #torch.cuda.set_device(int(gpu_id))
        torch.set_default_tensor_type('torch.cuda.FloatTensor')
    elif torch.backends.mps.is_available(): # mac gpus
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    torch.set_grad_enabled(True)
    return device


def forward_differences(ubar, D : int):

    diffs = []

    for dim in range(int(D)):
        #zeros_shape = torch.jit.annotate(List[int], [])
        zeros_shape = list(ubar.shape)
        zeros_shape[dim] = 1
        # for j in range(ubar.dim()): 
        #     if j == dim:
        #         zeros_shape.append(1)
        #     else:
        #         zeros_shape.append(ubar.shape[j])
        zeros = np.zeros(zeros_shape)
        diff = np.concatenate((np.diff(ubar, axis=dim), zeros), axis=dim)
        diffs.append(diff)

    # Stack the results along a new dimension (first dimension)
    u_star = np.stack(diffs, axis=0)

    return u_star

def arraysToTensors(y, iter, level, lmbda, nu, tol, device):
    f = torch.tensor(y, device = device, dtype = torch.float32)
    repeats = torch.tensor(iter, device = device, dtype = torch.int32)
    level = torch.tensor(level, device = device, dtype = torch.int32)
    lmbda = torch.tensor(lmbda, device = device, dtype = torch.float32)
    nu = torch.tensor(nu, device = device, dtype = torch.float32)
    tol = torch.tensor(tol, device = device, dtype = torch.float32)

    return f, repeats, level, lmbda, nu, tol
    
def interpolate(k, uk0, uk1, l):
    """Interpolate the half-level crossing given the left sample coordinate k/l."""
    return (k + (0.5 - uk0) / (uk1 - uk0)) / l


def _reconstruct_surface(u, level, grid_y, legacy_label_offset, interpolate_at):
    mask = (u[..., :-1] > 0.5) & (u[..., 1:] <= 0.5)
    mask[..., 1:] &= mask.cumsum(-1)[..., :-1] < 1  # first downward crossing
    indices = np.nonzero(mask)
    # Difference i -> i+1 carries fidelity at (i+1)/S. Its two lift samples
    # are centered at (i+0.5)/S and (i+1.5)/S.
    left = indices[-1] + (1 if legacy_label_offset else 0.5)
    result = interpolate_at(left, u[..., :-1][indices], u[..., 1:][indices], level)
    return result.reshape(grid_y.shape[:-1])


def isosurface(u, level, grid_y, legacy_label_offset=False):
    return _reconstruct_surface(u, level, grid_y, legacy_label_offset, interpolate)


def load_model(fn, device):
    model_bytes = get_data(__package__, 'models/' + fn)
    model = torch.jit.load(BytesIO(model_bytes), map_location=device)
    return model
