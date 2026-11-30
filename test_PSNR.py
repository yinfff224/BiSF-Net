import time
import torch
import argparse
import torch.nn as nn
from torch.utils.data import DataLoader
# --------------------------
# --------------------------
from val_data import ValData, TestData  
from utils import validation_PSNR, generate_filelist
import os

# --- Parse hyper-parameters  --- #
parser = argparse.ArgumentParser(description='PyTorch implementation of BiSF-Net')
parser.add_argument('-d', '--dataset-name', help='name of dataset',
                    choices=['our_test', 'UIEB', 'LSUI', 'UFO'], default='UIEB')
parser.add_argument('-t', '--test-image-dir', help='test images path', default='./results')
parser.add_argument('-c', '--ckpts-dir', help='ckpts path', default='./ckpts/best.pt')
parser.add_argument('-val_batch_size', help='Set the validation/test batch size', default=1, type=int)
parser.add_argument('-num_workers', help='Number of data loading workers', default=0, type=int)
args = parser.parse_args()

val_batch_size = args.val_batch_size
dataset_name = args.dataset_name
num_workers = args.num_workers

# --- Set dataset-specific hyper-parameters  --- #
if dataset_name == 'UFO':
    val_data_dir = './data/UFO/'
elif dataset_name == 'UIEB':
    val_data_dir = './data/uieb/test/'
elif dataset_name == 'LSUI':
    val_data_dir = './data/lsui/test/'
else:
    val_data_dir = args.test_image_dir
ckpts_dir = args.ckpts_dir

if not os.path.exists(os.path.join(val_data_dir, 'data_list.txt')):
    generate_filelist(val_data_dir, valid=True)

# --- Gpu device --- #
device_ids = [Id for Id in range(torch.cuda.device_count())]
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if device.type == 'cuda' and len(device_ids) > 0:
    print(f"Using GPU devices: {device_ids}")

def custom_collate_fn(batch):
    if len(batch[0]) != 3:
        raise ValueError(f"each sample should return 3 values, got {len(batch[0])}")
    
    lowlight = batch[0][0].unsqueeze(0)
    gt = batch[0][1].unsqueeze(0)
    image_names = [item[2] for item in batch]
    
    return lowlight, gt, image_names

# --- Validation data loader --- #
# --------------------------
# --------------------------
val_dataset = TestData(dataset_name, val_data_dir)  
val_data_loader = DataLoader(
    val_dataset, 
    batch_size=val_batch_size, 
    shuffle=False,
    num_workers=num_workers,
    collate_fn=custom_collate_fn
)

# --- Define the network --- #
if dataset_name in ['LOLv1', 'LOLv2', 'UIEB', 'LSUI']:
    from BiSF_UIE_arch import BiSFNet
else:
    raise ValueError(f"Network not defined for dataset: {dataset_name}")

net = BiSFNet()

# --- Multi-GPU --- #
net = net.to(device)
if len(device_ids) > 1:
    net = nn.DataParallel(net, device_ids=device_ids)

try:
    net.load_state_dict(torch.load(ckpts_dir), strict=False)
    print(f"Successfully loaded checkpoint from {ckpts_dir}")
except Exception as e:
    print(f"Error loading checkpoint: {e}")
    raise

# --- Use the evaluation model in testing --- #
net.eval()
print('--- Testing starts! ---')

try:
    start_time = time.time()
    val_psnr, val_ssim = validation_PSNR(net, val_data_loader, device, dataset_name, save_tag=True)
    end_time = time.time() - start_time
    print(f'val_psnr: {val_psnr:.2f}, val_ssim: {val_ssim:.4f}')
    print(f'validation time is {end_time:.4f} seconds')
except Exception as e:
    print(f"Error during validation: {e}")
    import traceback
    traceback.print_exc()