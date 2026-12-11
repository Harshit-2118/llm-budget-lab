"""Small CPU causality diagnostic reconstructed from the learning exercise."""
import torch
from torch import nn
class CausalAttention(nn.Module):
    def __init__(self,width):
        super().__init__();self.query=nn.Linear(width,width,bias=False);self.key=nn.Linear(width,width,bias=False);self.value=nn.Linear(width,width,bias=False)
    def forward(self,x,mask_enabled=True):
        _,positions,width=x.shape;q=self.query(x);k=self.key(x);v=self.value(x)
        scores=q@k.transpose(-2,-1)/(width**.5)
        if mask_enabled:
            future=torch.ones(positions,positions,device=x.device,dtype=torch.bool).triu(diagonal=1)
            scores=scores.masked_fill(future,float('-inf'))
        weights=scores.softmax(-1);return weights@v,weights
def main():
    torch.manual_seed(42);a=CausalAttention(32);x=torch.randn(1,8,32);changed=x.clone();changed[:,-1]+=10*torch.randn(32)
    with torch.no_grad():
        for enabled in (True,False):
            out,w=a(x,enabled);other,_=a(changed,enabled);delta=(out[:,:-1]-other[:,:-1]).abs().max().item()
            print(f'Mask enabled: {enabled} | Earlier-position change: {delta:.6f}')
            if enabled:assert delta<1e-6
            else:assert delta>1e-3
if __name__=='__main__':main()
