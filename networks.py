import torch
import torch.nn as nn
import torch.nn.functional as F
import utils

class VGG19(nn.Module):
    def __init__(self, init_weights=None, feature_mode=False, batch_norm=False, num_classes=1000):
        super(VGG19, self).__init__()
        self.cfg = [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 'M', 512, 512, 512, 512, 'M', 512, 512, 512, 512, 'M']
        self.init_weights = init_weights
        self.feature_mode = feature_mode
        self.batch_norm = batch_norm
        self.num_classes = num_classes
        
        try:
            self.features = self.make_layers(self.cfg, batch_norm)
            print(f"Features module created with {len(self.features)} layers")
        except Exception as e:
            raise RuntimeError(f"Failed to create features: {e}")
        
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(4096, num_classes),
        )
        
        if init_weights is not None:
            try:
                state_dict = torch.load(init_weights, map_location='cpu')
                print(f"Loaded pretrained weights: {init_weights} ({len(state_dict)} keys)")
                self.load_state_dict(state_dict, strict=False)
                
                target_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
                for param in self.parameters():
                    param.data = param.data.to(target_device, dtype=torch.float32)
                print(f"Weights moved to device {target_device}, dtype=float32")
            except Exception as e:
                print(f"Error loading weights: {e}")

    def make_layers(self, cfg, batch_norm=False):
        layers = []
        in_channels = 3
        for v in cfg:
            if v == 'M':
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                if not isinstance(v, int) or v <= 0:
                    raise ValueError(f"Invalid channel configuration: {v}, must be a positive integer")
                conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=1)
                if batch_norm:
                    layers.extend([conv2d, nn.BatchNorm2d(v), nn.ReLU(inplace=False)])
                else:
                    layers.extend([conv2d, nn.ReLU(inplace=False)])
                in_channels = v
        if not layers:
            raise ValueError("make_layers produced an empty layer list; check cfg")
        return nn.Sequential(*layers)

    def forward(self, x):
        if not hasattr(self, 'features'):
            raise RuntimeError("VGG19 instance has no 'features' attribute; check initialization")
        
        if self.feature_mode:
            feat_idx = self._get_feature_indices()
            x = self.features[:feat_idx](x)
        else:
            x = self.features(x)
            x = x.view(x.size(0), -1)
            x = self.classifier(x)
        return x

    def _get_feature_indices(self):
        indices = []
        block = 1
        layer = 1
        for i, module in enumerate(self.features):
            if isinstance(module, nn.Conv2d):
                indices.append((block, layer, i))
                layer += 1
            elif isinstance(module, nn.MaxPool2d):
                block += 1
                layer = 1
        for b, l, i in indices:
            if b == 4 and l == 4:
                return i + 1
        return 27  #  fallback


class PatchDiscriminator(nn.Module):
    def __init__(self, in_nc, out_nc, nf=32):
        super(PatchDiscriminator, self).__init__()  
        self.input_nc = in_nc
        self.output_nc = out_nc
        self.nf = nf
        
        self.convs = nn.Sequential(
            nn.Conv2d(in_nc, nf, 3, 1, 1),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(nf, nf * 2, 3, 2, 1),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(nf * 2, nf * 4, 3, 1, 1),
            nn.InstanceNorm2d(nf * 4),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(nf * 4, nf * 4, 3, 2, 1),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(nf * 4, nf * 8, 3, 1, 1),
            nn.InstanceNorm2d(nf * 8),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(nf * 8, nf * 8, 3, 1, 1),
            nn.InstanceNorm2d(nf * 8),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(nf * 8, out_nc, 3, 1, 1),
            nn.Sigmoid(),
        )

        try:
            utils.initialize_weights(self)
        except Exception as e:
            print(f"Error initializing weights: {e}")

    def forward(self, input):
        return self.convs(input)
