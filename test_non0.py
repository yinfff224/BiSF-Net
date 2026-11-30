import time
import torch
import argparse
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.utils import save_image
import os
from PIL import Image
import numpy as np
from torchvision.transforms import Compose, ToTensor, Resize
import torch.utils.data as data


class ValDatanon(data.Dataset):
    def __init__(self, dataset_name, val_data_dir, target_size=(512, 512)):
        super().__init__()
        self.dataset_name = dataset_name
        self.target_size = target_size
        val_list = os.path.join(val_data_dir, 'data_list.txt')
        with open(val_list) as f:
            contents = f.readlines()
            lowlight_names = [i.strip() for i in contents]

        self.lowlight_names = lowlight_names
        self.val_data_dir = val_data_dir

    def get_images(self, index):
        lowlight_name = self.lowlight_names[index]
        lowlight_img = Image.open(os.path.join(self.val_data_dir, lowlight_name)).convert('RGB')

        padding = 8
        orig_h, orig_w = lowlight_img.size[1], lowlight_img.size[0]
        crop_h = orig_h - np.mod(orig_h, padding)
        crop_w = orig_w - np.mod(orig_w, padding)
        lowlight_crop_img = lowlight_img.crop((0, 0, crop_w, crop_h))
        
        lowlight_resize_img = lowlight_crop_img.resize(self.target_size, Image.BICUBIC)

        transform_lowlight = Compose([ToTensor()])
        lowlight_img = transform_lowlight(lowlight_resize_img)

        return lowlight_img, lowlight_name

    def __getitem__(self, index):
        res = self.get_images(index)
        return res

    def __len__(self):
        return len(self.lowlight_names)


# --- Parse hyper-parameters  --- #
parser = argparse.ArgumentParser(description='PyTorch implementation of BiSF-Net')
parser.add_argument('-d', '--dataset-name', help='name of dataset',
                    choices=['C60', 'U45', 'UCCS', 'APP'], default='C60')
parser.add_argument('-t', '--test-image-dir', help='test images path', default='./data/uieb/test/')
parser.add_argument('-c', '--ckpts-dir', help='ckpts path', default='./ckpts/best.pt')

parser.add_argument('-val_batch_size', help='Set the validation/test batch size', default=8, type=int)
parser.add_argument('-o', '--output-dir', help='output directory to save results', default='./results')
parser.add_argument('-target_size', help='Fixed size for all images (w h), must be divisible by 8', nargs=2, type=int, default=[256, 256])
args = parser.parse_args()

val_batch_size = args.val_batch_size
dataset_name = args.dataset_name
output_dir = args.output_dir
target_size = tuple(args.target_size)

# --- Set dataset-specific hyper-parameters  --- #
val_data_dir = args.test_image_dir


ckpts_dir = args.ckpts_dir

# --- Create output directory if it doesn't exist --- #
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# --- Gpu device --- #
device_ids = [Id for Id in range(torch.cuda.device_count())]
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# --- Validation data loader --- #
val_data_loader = DataLoader(
    ValDatanon(dataset_name, val_data_dir, target_size=target_size), 
    batch_size=val_batch_size, 
    shuffle=False,
    num_workers=0
)

# --- Define the network --- #
if dataset_name in ['C60', 'U45', 'UCCS', 'APP']:
    from BiSF_UIE_arch import BiSFNet
net = BiSFNet()

# --- Multi-GPU --- #
net = net.to(device)
net = nn.DataParallel(net, device_ids=device_ids)
net.load_state_dict(torch.load(ckpts_dir, map_location=device), strict=False)

# --- Use the evaluation model in testing --- #
net.eval()
print('--- Testing starts! ---')
start_time = time.time()

# --- Process each image and save the output --- #
with torch.no_grad():
    for i, (input_img, filename) in enumerate(val_data_loader):
        input_img = input_img.to(device)
        output_img, out_scale = net(input_img)
        
        for img_idx in range(output_img.shape[0]):
            single_output = output_img[img_idx:img_idx+1]
            single_filename = filename[img_idx].split('.')[0]
            save_path = os.path.join(output_dir, f'{single_filename}.png')
            save_image(single_output, save_path, normalize=True)
            print(f'Processed {single_filename}.png')

end_time = time.time() - start_time
print('Testing complete. Time taken: {:.4f} seconds'.format(end_time))