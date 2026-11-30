import torch,torch.nn as nn
_old_conv=nn.Conv2d.forward
_old_lrelu=nn.LeakyReLU.forward
def _safe_conv(self,x):
    if x.numel()==0:return torch.empty(0,device=x.device,dtype=x.dtype)
    return _old_conv(self,x)
def _safe_lrelu(self,x):
    if x.numel()==0:return x
    return _old_lrelu(self,x)
nn.Conv2d.forward=_safe_conv
nn.LeakyReLU.forward=_safe_lrelu

class _FakeDP(nn.Module):
    def __init__(self,module,*a,**k):super().__init__();self.module=module
    def forward(self,*a,**k):return self.module(*a,**k)
    def __getattr__(self,name):return getattr(self.module,name)
import torch.nn.parallel.data_parallel as dp,sys
dp.DataParallel=_FakeDP
sys.modules['torch.nn.parallel.data_parallel'].DataParallel=_FakeDP

exec(open('train.py').read())
