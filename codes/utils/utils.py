import os
import torch
import numpy as np
import pyexr
from skimage.io import imsave
import time
from math import ceil
from glob import glob
import re
import matplotlib.pyplot as plt


# get_spp = lambda p: int(re.search(r'-(\d+).exr.npy', file_name(p)).group(1))
get_spp = lambda p: int(re.search(r'-(\d+)spp.exr.npy', file_name(p)).group(1))

# -------------------------------
# clock
# -------------------------------
class Clock():
    def __init__(self):
        self.delta_t = 0.
        self.start()
    
    def start(self):
        self.t = time.time()

    def stop(self):
        t = time.time()
        self.delta_t = t - self.t
        self.t = t

# -------------------------------
# crop
# -------------------------------
def crop_like(data, like):
    if isinstance(data, dict):
        for k, v in data.items():
            data[k] = crop_like(v, like)
    else:
        if data.shape[-2:] != like.shape[-2:]:
            # crop
            cx, cy = data.shape[-2] // 2, data.shape[-1] // 2
            dx, dy = like.shape[-2] // 2, like.shape[-1] // 2
            data = data[:, :, cx-dx:cx+dx, cy-dy:cy+dy]
    return data


def crop(data, pos, patch_size, tensor=False):
    half_patch = patch_size // 2
    sx, sy = half_patch, half_patch
    px, py = pos

    if isinstance(data, dict):
        if tensor:
            if list(data.values())[0].dim() == 4:
                return {
                    key: val[:,:,(py-sy):(py+sy),(px-sx):(px+sx)] \
                    for key, val in data.items()
                }
            else:
                return {
                    key: val[:,(py-sy):(py+sy),(px-sx):(px+sx)] \
                    for key, val in data.items()
                }
        else:
            return {key: val[(py-sy):(py+sy),(px-sx):(px+sx),:] \
                    # if isinstance(val, (list, tuple, np.ndarray)) \
                    # else crop(data[key], pos, patch_size) \
                    for key, val in data.items()}
    else:
        if tensor:
            if data.dim() == 4:
                return data[:,:,(py-sy):(py+sy),(px-sx):(px+sx)]
            elif data.dim() == 3:
                return data[:,(py-sy):(py+sy),(px-sx):(px+sx)]
        else:
            return data[(py-sy):(py+sy),(px-sx):(px+sx),:]


def sample_patches_strided(img_dim, patch_size, patches_per_image):
    height = img_dim[0]
    width = img_dim[1]
    half_size = patch_size//2

    x_start = np.random.randint(half_size, patch_size)
    y_start = np.random.randint(half_size, patch_size)

    x = np.arange(x_start, width-half_size, int(np.ceil((width-half_size-x_start)/np.sqrt(patches_per_image))))
    y = np.arange(y_start, height-half_size, int(np.ceil((height-half_size-y_start)/np.sqrt(patches_per_image))))

    xv, yv = np.meshgrid(x, y)
    xv = xv.flatten()
    yv = yv.flatten()

    pos = np.stack([xv, yv], axis=1)

    return pos


        

# -------------------------------
# Path operator
# -------------------------------

def join_path(path, file) ->str:
    return os.path.join(path, file)

def path_ext(path) -> str:
    return os.path.splitext(path)[1][1:]

def path_folder(path) -> str:
    return os.path.split(path)[0]

def file_name(path) -> str:
    return os.path.split(path)[-1]

def file_name_wo_suffix(path) -> str:
    fn = file_name(path)
    return fn[:fn.find('.')]

def path_exits(path) -> bool:
    return os.path.exists(path)

def isdir(path) -> bool:
    return os.path.isdir(path)

def mkdir(path):
    os.makedirs(path, exist_ok=True)


# ------------------------------------
# Image operations
# ------------------------------------

def image_to_tensor(image, batch=False, device=torch.device('cpu')):
    # Reorder from HWC to CHW
    image = torch.from_numpy(image).float().permute([2, 0, 1]).to(device)
    if batch:
        return image.unsqueeze(0)
    else:
        return image 

def tensor_to_image(image: torch.Tensor):
    if len(image.shape) == 4:
        image = image.squeeze(0)
    # Reorder from CHW to HWc
    return image.permute([1, 2, 0]).detach().cpu().numpy()


def compare_images(a, b, metric):
    if metric == 'l1':
        return (a - b).abs().mean()
    elif metric == 'mse':
        return ((a - b) ** 2).mean()
    elif metric == 'rmse':
        return (((a - b) ** 2).mean()).sqrt()
    elif metric == 'psnr':
        mse = ((a - b) ** 2).mean()
        return 10 * np.log10(1. / mse.item())
    else:
        raise ValueError('invalid error metric')
    

# ------------------------------------
# Image io
# ------------------------------------
def process_img(image, squeeze_var=True):
    image['default'] = np.clip(image['default'], 0, np.max(image['default']))
    if 'colorA' in image.keys():
        image['colorA'] = np.clip(image['colorA'], 0, np.max(image['colorA']))
    image['default'] = np.clip(image['default'], 0, np.max(image['default']))
    if 'albedo' in image.keys():
        image['albedo'] = np.clip(image['albedo'], 0, np.max(image['albedo']))
    if 'albedoA' in image.keys():
        image['albedoA'] = np.clip(image['albedoA'], 0, np.max(image['albedoA']))
    if 'diffuse' in image.keys():
        image['diffuse'] = np.clip(image['diffuse'], 0, np.max(image['diffuse']))
    if 'diffuseA' in image.keys():
        image['diffuseA'] = np.clip(image['diffuseA'], 0, np.max(image['diffuseA']))
    if 'specular' in image.keys():
        image['specular'] = np.clip(image['specular'], 0, np.max(image['specular']))
    if 'specularA' in image.keys():
        image['specularA'] = np.clip(image['specularA'], 0, np.max(image['specularA']))
    if 'colorVariance' in image.keys():
        image['colorVariance'] = np.clip(image['colorVariance'], 0, np.max(image['colorVariance']))
        if squeeze_var:
            cc = image['colorVariance'].shape[2]
            image['colorVariance'] = np.expand_dims(np.sum(image['colorVariance'] / cc**2, axis=2), axis=2)
    if 'albedoVariance' in image.keys():
        image['albedoVariance'] = np.clip(image['albedoVariance'], 0, np.max(image['albedoVariance']))
        if squeeze_var:
            cc = image['albedoVariance'].shape[2]
            image['albedoVariance'] = np.expand_dims(np.sum(image['albedoVariance'] / cc**2, axis=2), axis=2)
    if 'diffuseVariance' in image.keys():
        image['diffuseVariance'] = np.clip(image['diffuseVariance'], 0, np.max(image['diffuseVariance']))
        if squeeze_var:
            cc = image['diffuseVariance'].shape[2]
            image['diffuseVariance'] = np.expand_dims(np.sum(image['diffuseVariance'] / cc**2, axis=2), axis=2)
    if 'specularVariance' in image.keys():
        image['specularVariance'] = np.clip(image['specularVariance'], 0, np.max(image['specularVariance']))
        if squeeze_var:
            cc = image['specularVariance'].shape[2]
            image['specularVariance'] = np.expand_dims(np.sum(image['specularVariance'] / cc**2, axis=2), axis=2)
    if 'normalVariance' in image.keys():
        image['normalVariance'] = np.clip(image['normalVariance'], 0, np.max(image['normalVariance']))
        if squeeze_var:
            cc = image['normalVariance'].shape[2]
            image['normalVariance'] = np.expand_dims(np.sum(image['normalVariance'] / cc**2, axis=2), axis=2)
    if 'diffuseVarianceA' in image.keys():
        image['diffuseVarianceA'] = np.clip(image['diffuseVarianceA'], 0, np.max(image['diffuseVarianceA']))
        if squeeze_var:
            cc = image['diffuseVarianceA'].shape[2]
            image['diffuseVarianceA'] = np.expand_dims(np.sum(image['diffuseVarianceA'] / cc**2, axis=2), axis=2)
    if 'specularVarianceA' in image.keys():
        image['specularVarianceA'] = np.clip(image['specularVarianceA'], 0, np.max(image['specularVarianceA']))
        if squeeze_var:
            cc = image['specularVarianceA'].shape[2]
            image['specularVarianceA'] = np.expand_dims(np.sum(image['specularVarianceA'] / cc**2, axis=2), axis=2)
    if 'normalVarianceA' in image.keys():
        image['normalVarianceA'] = np.clip(image['normalVarianceA'], 0, np.max(image['normalVarianceA']))
        if squeeze_var:
            cc = image['normalVarianceA'].shape[2]
            image['normalVarianceA'] = np.expand_dims(np.sum(image['normalVarianceA'] / cc**2, axis=2), axis=2)
    if 'diffuseVarianceB' in image.keys():
        image['diffuseVarianceB'] = np.clip(image['diffuseVarianceB'], 0, np.max(image['diffuseVarianceB']))
        if squeeze_var:
            cc = image['diffuseVarianceB'].shape[2]
            image['diffuseVarianceB'] = np.expand_dims(np.sum(image['diffuseVarianceB'] / cc**2, axis=2), axis=2)
    if 'specularVarianceB' in image.keys():
        image['specularVarianceB'] = np.clip(image['specularVarianceB'], 0, np.max(image['specularVarianceB']))
        if squeeze_var:
            cc = image['specularVarianceB'].shape[2]
            image['specularVarianceB'] = np.expand_dims(np.sum(image['specularVarianceB'] / cc**2, axis=2), axis=2)
    if 'normalVarianceB' in image.keys():
        image['normalVarianceB'] = np.clip(image['normalVarianceB'], 0, np.max(image['normalVarianceB']))
        if squeeze_var:
            cc = image['normalVarianceB'].shape[2]
            image['normalVarianceB'] = np.expand_dims(np.sum(image['normalVarianceB'] / cc**2, axis=2), axis=2)

    if isinstance(image, dict):
        for v in image.keys():
            image[v] = np.nan_to_num(image[v])
    else:
        image = np.nan_to_num(image)
    return image
    

def load_image(f, ref=False):
    if ref:
        image = pyexr.read(f, 'default')
        image = np.clip(image, 0, np.max(image))
        image = np.nan_to_num(image)
    else:
        image = pyexr.open(f).get_all()
        process_img(image)

    return image


def save_image(f, image, hdr=False, show_info=True):
    ext = path_ext(f)
    folder = path_folder(f)
    if folder != '':
        mkdir(folder)

    if isinstance(image, torch.Tensor):
        image = tensor_to_image(image)

    if ext == 'exr':
        pyexr.write(f, image)
    elif ext == 'png':
        beta = 0.454545 if hdr else 1
        image = np.uint8(255 * np.clip(image, 0, 1)**beta)
        imsave(f, image)
    
    if show_info:
        print(f'save image to {f}')


# ----------------------------------------------------------------------
# Container for objects that we want to checkpoint
# ----------------------------------------------------------------------

class State:
    def __init__(self, model, cfg, optimizer) -> None:
        self.epoch = -1
        self.model = model
        self.opitmizer = optimizer
        self.cfg = cfg


    def capture_snapshot(self):
        return {
            "epoch": self.epoch,
            "state_dict": self.model.state_dict(),
            "cfg": self.cfg,
            "optimizer": self.opitmizer.state_dict()
        }
    

    def apply_snapshot(self, obj):
        self.epoch = obj["epoch"]
        self.cfg = obj["cfg"]
        self.state_dict = obj["state_dict"]
        self.model.load_state_dict(obj["state_dict"])
        self.opitmizer.load_state_dict(obj["optimizer"])

        
    def save(self, f, show_info=True):
        from os.path import split
        from os import makedirs
        makedirs(split(f)[0], exist_ok=True)
        torch.save(self.capture_snapshot(), f)
        if show_info: print(f"-> save state to {f}")


    def load(self, f, device_id, distributed=False, show_info=True):
        from os.path import isfile
        if isfile(f):
            if show_info: print(f"loading checkpoint file: {f}")
            state_dict = torch.load(f, map_location=f"cuda:{device_id}")
            # ddp remove 'module.'
            if distributed:
                snapshot = state_dict
            else:
                from collections import OrderedDict
                snapshot = OrderedDict()
                snapshot['state_dict'] = OrderedDict()
                for k, v in state_dict.items():
                    if k != 'state_dict':
                        snapshot[k] = v
                for k, v in state_dict['state_dict'].items():
                    name = k[7:] if 'module.' in k else k # remove 'module.' of DataParallel/DistributedDataParallel
                    snapshot['state_dict'][name] = v
            self.apply_snapshot(snapshot)
            if show_info: print(f"done restoring from previous checkpoint")
        else:
            if show_info: print(f"not find checkpint file: {f}")


## -----------------------------------------------------------------------------
# Transfer Options
## -----------------------------------------------------------------------------

HDR_Y_MAX = 65504. # maximum HDR value

class TransferFunction: pass

fea_trans = {
    'default': 'log',
    'color': 'log',
    'albedo': 'log',
    'normal': 'linear',
    'colorVariance': 'log',
    'albedoVariance': 'log',
    'normalVariance': 'log',
    'diffuse': 'log',
    'specular': 'log',
    'diffuseVariance': 'log',
    'specularVariance': 'log',
    'visibility': 'linear',
    'visibilityVariance': 'log',
    'depth': 'linear',
    'depthVariance': 'log',
    'spp': 'log',
}

def preprocess_depth(depth):
    depth = torch.nan_to_num(depth)
    depth = torch.clamp(depth, 0.0, torch.max(depth))
    max_depth = torch.max(depth)
    if max_depth != 0:
        depth /= max_depth
    return depth


def forward_trans(y, type):
    func = get_transfer_function(fea_trans[type])
    return func.forward(y)


def inverse_trans(x, type):
    func = get_transfer_function(fea_trans[type])
    return func.inverse(x)


def get_transfer_function(type):
    if type == 'linear':
        return LinearTransferFunction()
    elif type == 'log':
        return LogTransferFunction()
    elif type == 'atan':
        return AtanTransferFunction()
    elif type == 'acot':
        return AcotTransferFunction()
    elif type == 'depth':
        return DepthTransferFunction()
    else:
        assert False, f'invalid transfer type {type}'

## -----------------------------------------------------------------------------
## Transfer function: Linear
## -----------------------------------------------------------------------------

class LinearTransferFunction(TransferFunction):
  def forward(self, y):
    return y

  def inverse(self, x):
    return x


## -----------------------------------------------------------------------------
## Transfer function: Log
## -----------------------------------------------------------------------------

def log_forward(y):
    if isinstance(y, torch.Tensor):
        assert(torch.sum(y < 0) == 0)
        # if torch.sum(y < 0) != 0:
        #     y = torch.clamp(y, 0)
        return torch.log(y + 1.)
    else:
        assert(np.sum(y < 0) == 0)
        # if np.sum(y < 0) != 0:
        #     y = np.clip(y, 0, np.max(y))
        return np.log(y + 1.)

def log_inverse(x):
    if isinstance(x, torch.Tensor):
        return torch.exp(x) - 1.
    else:
        return np.exp(x) - 1.

LOG_NORM_SCALE = 1. / log_forward(torch.tensor(HDR_Y_MAX)).item()

class LogTransferFunction(TransferFunction):
  def forward(self, y):
    return log_forward(y) * LOG_NORM_SCALE

  def inverse(self, x):
    return log_inverse(x / LOG_NORM_SCALE)

## -----------------------------------------------------------------------------
## Transfer function: Atan
## -----------------------------------------------------------------------------

class AtanTransferFunction(TransferFunction):
  def forward(self, y):
    if isinstance(y, torch.Tensor):
        return torch.atan(y)
    else:
        return np.arctan(y)

  def inverse(self, x):
    if isinstance(x, torch.Tensor):
        return torch.tan(x)
    else:
        return np.tan(x)

## -----------------------------------------------------------------------------
## Transfer function: Acot
## -----------------------------------------------------------------------------

class AcotTransferFunction(TransferFunction):
  def forward(self, y):
    if isinstance(y, torch.Tensor):
        return torch.pi / 2 - torch.arctan(y)
    else:
        return np.pi / 2 - np.arctan(y)

  def inverse(self, x):
    if isinstance(x, torch.Tensor):
        return torch.tan(torch.pi/2 - x)
    else:
        return np.tan(np.pi/2 - x)


## -----------------------------------------------------------------------------
## Transfer function: Acot
## -----------------------------------------------------------------------------

class DepthTransferFunction(TransferFunction):
    def forward(self, depth):
        if isinstance(depth, torch.Tensor):
            depth_max = depth.max()
            torch.clamp(depth, 0, depth_max)
        else:
            depth_max = np.max(depth)
            np.clip(depth, 0, depth_max)
        if depth_max != 0:
            depth /= depth_max
        return depth
            


## -----------------------------------------------------------------------------
# Common options
## -----------------------------------------------------------------------------

def get_parameter_number(model: torch.nn.Module):
    total_num = sum(p.numel() for p in model.parameters())
    trainable_num = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_num, trainable_num


def dict_to_tensor(data: dict, batch=False, device=torch.device('cpu')):
    result = dict()
    for k, v in data.items():
        result[k] = image_to_tensor(v, batch=batch, device=device)

    return result


def ceil_division(a, b):
    assert(b != 0)
    return ceil(a / b)


def send_to_device(data, device: torch.device):
    if isinstance(data, dict):
        for k in data.keys():
            if isinstance(data[k], torch.Tensor):
                data[k] = send_to_device(data[k], device)
    elif isinstance(data, list):
        for i, v in enumerate(data):
            if isinstance(v, torch.Tensor):
                data[i] = data[i].to(device)
            elif isinstance(v, dict):
                data[i] = send_to_device(data[i], device)
    elif isinstance(data, torch.Tensor):
        data = data.to(device)
    return data


def process_npy_scene(scene: str, device: torch.device):
    exr_list = sorted(list(glob(f'{scene}-*.exr.npy')), key=get_spp)
    # exr_list = sorted(list(glob(f'{scene}_*spp.exr')), key=get_spp)
    spp_list = sorted(list(set(get_spp(exr) for exr in exr_list)))

    data = list()
    for img in exr_list:
        image = np.load(img, allow_pickle=True).item()
        data.append(dict_to_tensor(image, batch=True))
    return send_to_device(data, device), spp_list


def process_scene(scene: str, device: torch.device):
    # get_spp = lambda p: int(re.search(r'(\d+)spp', file_name(p)).group(1))
    # get_spp = lambda p: int(re.search(r'_(\d+).exr', file_name(p)).group(1))
    get_spp = lambda p: int(re.search(r'-(\d+).exr', file_name(p)).group(1))
    # exr_list = sorted(list(glob(f'{scene}_*.exr')), key=get_spp)
    exr_list = sorted(list(glob(f'{scene}*.exr')), key=get_spp)
    spp_list = sorted(list(set(get_spp(exr) for exr in exr_list)))

    data = list()
    for img in exr_list:
        image = load_image(img)
        data.append(dict_to_tensor(image, batch=True, device=device))
    return data, spp_list


def get_scene_name_list(path, suffix='exr'):
    return sorted(list(set(exr_file[:exr_file.rfind('-')] for exr_file in glob(join_path(path, f'*.{suffix}')))))
    # return sorted(list(set(exr_file[:exr_file.rfind('_')] for exr_file in glob(join_path(path, f'*.{suffix}')))))


def freeze_model(model: torch.nn.Module, show_info=True):
    if show_info:
        print(f"-> freeze module: {model.__class__.__name__}")
    for layer in model.modules():
        if isinstance(layer, torch.nn.Conv2d):
            for parma in layer.parameters():
                parma.requires_grad = False


def falsecolor(error, clip, eps=1e-2):
    """Compute false color heatmap."""
    cmap = plt.get_cmap('viridis')
    mean = np.mean(error.cpu().numpy(), axis=2)
    min_val, max_val = clip
    val = np.clip((mean - min_val) / (max_val - min_val + eps), 0, 1)
    return cmap(val)