import threading

from utils.utils import *
from tqdm import tqdm

# each buffer store one input image and one target image
class Multiple_buffer():
    BUFFER = None
    buffer = list()
    w_buffer = 0
    r_buffer = 0
    def __init__(self, num_buffer, path_pair, device, patch_size, patches_per_image):
        super().__init__()
        self.num_buffer = num_buffer
        self.device = device
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image
        for _ in range(self.num_buffer):
            Multiple_buffer.buffer.append(dict())
        self.path_idx = 0
        self.num_path = 0
        Multiple_buffer.w_buffer = 0
        Multiple_buffer.r_buffer = 0
        self.delay = 1e-3
        self.path_pair = path_pair
        self.num_path = len(self.path_pair)
        # self.reload_buffer()
    

    def reload_buffer(self):
        Multiple_buffer.BUFFER = None
        for i in range(self.num_buffer):
            Multiple_buffer.buffer[i].clear()
        self.path_idx = 0
        Multiple_buffer.w_buffer = 0
        Multiple_buffer.r_buffer = 0

        for _ in tqdm(range(self.num_buffer), 'load_buffer'):
            self.write()


    def write(self):
        # waiting until buffer is empty
        while Multiple_buffer.buffer[Multiple_buffer.w_buffer%self.num_buffer]:
            time.sleep(self.delay)
        
        if self.path_idx >= self.num_path:
            return False
        
        # load
        in_file, gt_file = self.path_pair[self.path_idx]
        # t = time.time()
        in_data = load_image(in_file)
        in_data['spp'] = np.ones_like(in_data['colorVariance'], dtype=np.float32) * np.float32(get_spp(in_file))
        gt_data = load_image(gt_file)['default']
        # to tensor and send to device
        in_data = dict_to_tensor(in_data, device=self.device)
        gt_data = image_to_tensor(gt_data, device=self.device)
        Multiple_buffer.buffer[Multiple_buffer.w_buffer%self.num_buffer]['patches_pos'] = sample_patches_strided(gt_data.shape[1:], self.patch_size, self.patches_per_image)
        assert len(Multiple_buffer.buffer[Multiple_buffer.w_buffer%self.num_buffer]['patches_pos']) == self.patches_per_image, \
                f"patches num {len(Multiple_buffer.buffer[Multiple_buffer.w_buffer%self.num_buffer]['patches_pos'])} not equal to {self.patches_per_image}"
        Multiple_buffer.buffer[Multiple_buffer.w_buffer%self.num_buffer][in_file] = list()
        Multiple_buffer.buffer[Multiple_buffer.w_buffer%self.num_buffer][gt_file] = list()        
        for pos in Multiple_buffer.buffer[Multiple_buffer.w_buffer%self.num_buffer]['patches_pos']:
            Multiple_buffer.buffer[Multiple_buffer.w_buffer%self.num_buffer][in_file].append(crop(in_data, pos, self.patch_size, tensor=True))
            Multiple_buffer.buffer[Multiple_buffer.w_buffer%self.num_buffer][gt_file].append(crop(gt_data, pos, self.patch_size, tensor=True))

        # move pointer
        self.path_idx += 1
        Multiple_buffer.w_buffer = (Multiple_buffer.w_buffer + 1) % self.num_buffer
        return True
    

    def read(self):
        if Multiple_buffer.r_buffer >= self.num_path:
            return False

        while len(Multiple_buffer.buffer[Multiple_buffer.r_buffer%self.num_buffer]) != 3:
            time.sleep(self.delay)
        
        Multiple_buffer.BUFFER = Multiple_buffer.buffer[Multiple_buffer.r_buffer%self.num_buffer]
        Multiple_buffer.r_buffer += 1

        return True
    

class Write_buffer(threading.Thread):
    def __init__(self, mul_buffer: Multiple_buffer) -> None:
        super().__init__()
        self.mul_buffer = mul_buffer

    def run(self):
        while self.mul_buffer.write():
            time.sleep(self.mul_buffer.delay)


class Read_buffer(threading.Thread):
    def __init__(self, mul_buffer: Multiple_buffer) -> None:
        super().__init__()
        self.mul_buffer = mul_buffer

    def run(self):
        while True:
            if not Multiple_buffer.BUFFER:
                if not self.mul_buffer.read():
                    break
            time.sleep(self.mul_buffer.delay)