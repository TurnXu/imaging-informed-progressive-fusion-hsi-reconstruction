import torch.nn as nn
import torch
import torch.nn.functional as F
from typing import List, Optional
import math
import warnings
import numbers
from torch import einsum
import numpy as np
from torch import Tensor, int32
from torch.nn import Module
from einops import rearrange, pack, unpack
from torch.autograd import Function

def _no_grad_trunc_normal_(tensor, mean, std, a, b):
    def norm_cdf(x):
        return (1. + math.erf(x / math.sqrt(2.))) / 2.

    if (mean < a - 2 * std) or (mean > b + 2 * std):
        warnings.warn("mean is more than 2 std from [a, b] in nn.init.trunc_normal_. "
                      "The distribution of values may be incorrect.",
                      stacklevel=2)
    with torch.no_grad():
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)
        tensor.uniform_(2 * l - 1, 2 * u - 1)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
        return tensor


def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
                                                          
    return _no_grad_trunc_normal_(tensor, mean, std, a, b)


class LocalMSA(nn.Module):

    def __init__(self,
                 dim,
                 num_heads,
                 window_size,
                 ):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=False)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=False)

        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=True)

        self.pos_emb = nn.Parameter(
            torch.Tensor(1, num_heads, window_size[0] * window_size[1], window_size[0] * window_size[1]))

        trunc_normal_(self.pos_emb)

    def forward(self, x):
        b, c, h, w = x.shape

        q, k, v = self.qkv_dwconv(self.qkv(x)).chunk(3, dim=1)

        q, k, v = map(lambda t: rearrange(t, 'b c (h b0) (w b1) -> (b h w) (b0 b1) c',
                                          b0=self.window_size[0], b1=self.window_size[1]), (q, k, v))

        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.num_heads), (q, k, v))


        q *= self.scale
        sim = einsum('b h i d, b h j d -> b h i j', q, k)
        sim = sim + self.pos_emb
        attn = sim.softmax(dim=-1)

        out = einsum('b h i j, b h j d -> b h i d', attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')

        out = rearrange(out, '(b h w) (b0 b1) c -> b c (h b0) (w b1)', h=h // self.window_size[0],
                        w=w // self.window_size[1],
                        b0=self.window_size[0])
        out = self.project_out(out)

        return out


                               
         
                                                                                                                                                              
         
 
                        
                       
                             
                             
                     
                            
                        
                                      
                                    
                                     
                                       
                                   
                                                                       
                                                                                                                       
                                                                          
                                  
                                      
                                                                                            
                                     
 
                           
             
                      
                               
             
                              
 
                                                                
 
                                                                                        
                                                                                                       
 
                                                                                                    
 
                         
                                                           
                           
                                  
                                    
 
                                                              
                                                      
 
                                                                                                    
                                                     
                                                 
                                     
 
                    
class NonLocalMSA(nn.Module):

    def __init__(self,
                 dim,
                 num_heads,
                 window_size,
                 ):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=False)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=False)

        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=True)

        self.pos_emb = nn.Parameter(
            torch.Tensor(1, num_heads, dim // num_heads, dim // num_heads))

        trunc_normal_(self.pos_emb)

    def forward(self, x):
        b, c, h, w = x.shape
        x = x.roll(shifts=4, dims=2).roll(shifts=4, dims=3)
        q, k, v = self.qkv_dwconv(self.qkv(x)).chunk(3, dim=1)

        q, k, v = map(lambda t: rearrange(t, 'b c (h b0) (w b1) -> (b h w) (b0 b1) c',
                                          b0=self.window_size[0], b1=self.window_size[1]), (q, k, v))

        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h d n', h=self.num_heads), (q, k, v))


        q *= self.scale
        sim = einsum('b h i n, b h j n -> b h i j', q, k)
                                            
        sim = sim + self.pos_emb
        attn = sim.softmax(dim=-1)

        out = einsum('b h i j, b h j n -> b h i n', attn, v)
        out = rearrange(out, 'b h d n -> b n (h d)')

        out = rearrange(out, '(b h w) (b0 b1) c -> b c (h b0) (w b1)', h=h // self.window_size[0],
                        w=w // self.window_size[1],
                        b0=self.window_size[0])
        out = self.project_out(out)
        out = out.roll(shifts=-4, dims=2).roll(shifts=-4, dims=3)
        return out

def FFN_FN(ffn_name, dim):
    if ffn_name == "Gated_Dconv_FeedForward":
        return Gated_Dconv_FeedForward(dim, ffn_expansion_factor=2.66)
    elif ffn_name == "FeedForward":
        return FeedForward(dim=dim)


class Gated_Dconv_FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor=2.66):
        super(Gated_Dconv_FeedForward, self).__init__()

        hidden_features = int(dim * ffn_expansion_factor)

        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=False)

        self.dwconv = nn.Conv2d(hidden_features * 2, hidden_features * 2, kernel_size=3, stride=1, padding=1,
                                groups=hidden_features * 2, bias=True)

        self.act_fn = nn.GELU()

        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=False)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = self.act_fn(x1) * x2
        x = self.project_out(x)
        return x


class GELU(nn.Module):
    def forward(self, x):
        return F.gelu(x)


class FeedForward(nn.Module):
    def __init__(self, dim, mult=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(dim, dim * mult, 1, 1, bias=False),
            GELU(),
            nn.Conv2d(dim * mult, dim * mult, 3, 1, 1, bias=False, groups=dim * mult),
            GELU(),
            nn.Conv2d(dim * mult, dim, 1, 1, bias=False),
        )

    def forward(self, x):
        out = self.net(x)
        return out


def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')


def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
                         
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


class PreNorm(nn.Module):
    def __init__(self, dim, fn, layernorm_type='WithBias'):
        super().__init__()
        self.fn = fn
        self.layernorm_type = layernorm_type
        if layernorm_type == 'BiasFree' or layernorm_type == 'WithBias':
            self.norm = LayerNorm(dim, layernorm_type)
        else:
            self.norm = nn.LayerNorm(dim)

    def forward(self, x, *args, **kwargs):
        if self.layernorm_type == 'BiasFree' or self.layernorm_type == 'WithBias':
            x = self.norm(x)
        else:
            h, w = x.shape[-2:]
            x = to_4d(self.norm(to_3d(x)), h, w)
        return self.fn(x, *args, **kwargs)
def find_duplicate_vectors(tensor):
                        
    vectors = tensor.view(-1, tensor.size(-1)).tolist()

                       
    vector_dict = {}
    indices = [None] * len(vectors)

    for index, vector in enumerate(vectors):
                                    
        vector_tuple = tuple(vector)
                      
        if vector_tuple in vector_dict:
                             
            vector_dict[vector_tuple].append(index)
        else:
                          
            vector_dict[vector_tuple] = [index]
                            
            indices[index] = len(vector_dict) - 1

                      
    index_list = []
    for vector_tuple in vector_dict:
        index_list.append(vector_dict[vector_tuple])

    return index_list, vector_dict


                  

def exists(v):
    return v is not None


def default(*args):
    for arg in args:

        if exists(arg):
            return arg
    return None


def pack_one(t, pattern):
    return pack([t], pattern)


def unpack_one(t, ps, pattern):
    return unpack(t, ps, pattern)[0]


                

def round_ste(z: Tensor) -> Tensor:
    zhat = z.round()
    return z + (zhat - z).detach()


            

class FSQ(Module):
    def __init__(
            self,
            levels: List[int],             
            dim: Optional[int] = None,
            num_codebooks=1,
            keep_num_codebooks_dim: Optional[bool] = None,
            scale: Optional[float] = None
    ):
        super().__init__()
        _levels = torch.tensor(levels, dtype=int32)
        self.register_buffer("_levels", _levels, persistent=False)

        _basis = torch.cumprod(torch.tensor([1] + levels[:-1]), dim=0, dtype=int32)
                                                                                        
                               
        self.register_buffer("_basis", _basis, persistent=False)

        self.scale = scale

        codebook_dim = len(levels)         

        self.codebook_dim = codebook_dim

        effective_codebook_dim = codebook_dim * num_codebooks

        self.num_codebooks = num_codebooks     
        self.effective_codebook_dim = effective_codebook_dim

        keep_num_codebooks_dim = default(keep_num_codebooks_dim, num_codebooks > 1)

        assert not (num_codebooks > 1 and not keep_num_codebooks_dim)
        self.keep_num_codebooks_dim = keep_num_codebooks_dim

        self.dim = default(dim, len(_levels) * num_codebooks)     

        has_projections = self.dim != effective_codebook_dim
        self.project_in = nn.Linear(self.dim, effective_codebook_dim) if has_projections else nn.Identity()
        self.project_out = nn.Linear(effective_codebook_dim, self.dim) if has_projections else nn.Identity()
        self.has_projections = has_projections

        self.codebook_size = self._levels.prod().item()        

                                                                                                        
                                                                                        
                     

                                                              
                                                      
                                                     
                                                               
                                         
                                                     
    def bound(self, z: Tensor, eps: float = 1e-3) -> Tensor:
        half_l = (self._levels - 1) * (1 - eps) / 2
        offset = torch.where(self._levels % 2 == 0, 0.5, 0.0)
        a = (offset / half_l)
        a_min = torch.min(a)
        a_max = torch.max(a)
        shift = 2*(a-a_min)/(a_max-a_min+1e-6)-1       
        z_ = z + shift
        z_min = torch.min(z_)
        z_max = torch.max(z_)
        z_shift = 2*(z_-z_min)/(z_max-z_min+1e-6)-1       
        return z_shift * half_l - offset

    def quantize(self, z: Tensor) -> Tensor:
        quantized = round_ste(self.bound(z))
        half_width = self._levels // 2                           
        return quantized / half_width

    def _scale_and_shift(self, zhat_normalized: Tensor) -> Tensor:
        half_width = self._levels // 2
        return (zhat_normalized * half_width) + half_width

    def _scale_and_shift_inverse(self, zhat: Tensor) -> Tensor:
        half_width = self._levels // 2
        return (zhat - half_width) / half_width

    def codes_to_indices(self, zhat: Tensor) -> Tensor:
        assert zhat.shape[-1] == self.codebook_dim
        zhat = self._scale_and_shift(zhat)
        return (zhat * self._basis).sum(dim=-1).to(int32)

    def indices_to_codes(
            self,
            indices: Tensor,
            project_out=True
    ) -> Tensor:

        is_img_or_video = indices.ndim >= (3 + int(self.keep_num_codebooks_dim))               
                                  
        indices = rearrange(indices, '... -> ... 1')          

        codes_non_centered = (indices // self._basis) % self._levels                      
                                                     
        codes = self._scale_and_shift_inverse(codes_non_centered)              

        if self.keep_num_codebooks_dim:
            codes = rearrange(codes, '... c d -> ... (c d)')

        if project_out:         
            codes = self.project_out(codes)          

        if is_img_or_video:
            codes = rearrange(codes, 'b ... d -> b d ...')

        return codes

    def forward(self, z: Tensor) -> Tensor:

        is_img_or_video = z.ndim >= 4

                                                                 

        if is_img_or_video:
            z = rearrange(z, 'b d ... -> b ... d')
            z, ps = pack_one(z, 'b * d')

        assert z.shape[-1] == self.dim, f'expected dimension of {self.dim} but found dimension of {z.shape[-1]}'

        z = self.project_in(z)            

        z = rearrange(z, 'b n (c d) -> b n c d', c=self.num_codebooks)   

        codes = self.quantize(z)   
        indices = self.codes_to_indices(codes)   

        codes = rearrange(codes, 'b n c d -> b n (c d)')

        out = self.project_out(codes)

                                                

        if is_img_or_video:
            out = unpack_one(out, ps, 'b * d')
            out = rearrange(out, 'b ... d -> b d ...')

            indices = unpack_one(indices, ps, 'b * c')

        if not self.keep_num_codebooks_dim:
            indices = rearrange(indices, '... 1 -> ...')

        return out, indices
def index_reverse(index):
    index_r = torch.zeros_like(index)
    ind = torch.arange(0, index.shape[-1]).to(index.device)
    for i in range(index.shape[0]):
        index_r[i, index[i, :]] = ind
    return index_r

def feature_shuffle(x, index):
    dim = index.dim()
    assert x.shape[:dim] == index.shape, "x ({:}) and index ({:}) shape incompatible".format(x.shape, index.shape)

    for _ in range(x.dim() - index.dim()):
        index = index.unsqueeze(-1)
    index = index.expand(x.shape)

    shuffled_x = torch.gather(x, dim=dim-1, index=index)
    return shuffled_x
class WindowAttention(nn.Module):
    def __init__(self, dim, window_size, num_heads, qkv_bias=True):

        super().__init__()
        self.dim = dim
        self.window_size = window_size          
        self.num_heads = num_heads
        self.qkv_bias = qkv_bias
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

                                                            
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))                       

        self.proj = nn.Linear(dim, dim)

        trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, qkv, mask=None):
        b_, n, c3 = qkv.shape
        c = c3 // 3
        qkv = qkv.reshape(b_, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]                                                       
        q, k, v = map(lambda t: rearrange(t, 'b h (w n) c -> (b n) h w c',
                                          w=self.window_size[0]*self.window_size[1]), (q, k, v))

        q = q * self.scale

        attn = (q @ k.transpose(-2, -1))

                                                                                        
                                                                                                                         
                                                                                                           
                                                           

        if mask is not None:
            nw = mask.shape[0]
            attn = attn.view(b_ // nw, nw, self.num_heads, n, n) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, n, n)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)
        out = attn @ v
        out = rearrange(out,'(b n) h w c -> b (n w) (h c)',b = b_)
                                                         
        x = self.proj(out)
        return x

    def extra_repr(self) -> str:
        return f'dim={self.dim}, window_size={self.window_size}, num_heads={self.num_heads}, qkv_bias={self.qkv_bias}'

    def flops(self, n):
        flops = 0
                                          
        flops += self.num_heads * n * (self.dim // self.num_heads) * n
                         
        flops += self.num_heads * n * n * (self.dim // self.num_heads)
                          
        flops += n * self.dim * self.dim
        return flops
class ATD_CA(nn.Module):

    def __init__(self, dim, num_tokens=64, reducted_dim=10, qkv_bias=True):
        super().__init__()
        self.dim = dim
        self.num_tokens = num_tokens
        self.rc = reducted_dim
        self.qkv_bias = qkv_bias

        self.wq = nn.Linear(dim, dim, bias=qkv_bias)
        self.wk = nn.Linear(dim, dim, bias=qkv_bias)
        self.wv = nn.Linear(dim, dim, bias=qkv_bias)
        self.wa = nn.Linear(dim, dim, bias=qkv_bias)

                                                                                           
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, x_decode):
                      
                           
                                  
                      

                    
        q = self.wq(x)
                    
        k = self.wk(x)
                    
        v = self.wv(x)

                                                         

                 
        attn1 = (F.normalize(q, dim=-1).transpose(-2, -1) @ F.normalize(k, dim=-1))              
                                              
                                                              
        attn1 = self.softmax(attn1)

                                                                                                   
                                               
         
                                                                                                 
                                                                              
                                                    

                  
                                           
        x = v @ attn1
        return x        

    def flops(self, n):
        n_tk = self.num_tokens
        flops = 0
                          
        flops += n * self.dim * self.rc
                         
        flops += n_tk * self.dim * self.rc
                         
        flops += n_tk * self.dim * self.dim
                                          
        flops += n * self.dim * self.rc
                         
        flops += n * n_tk * self.dim

        return flops

class AC_MSA(nn.Module):

    def __init__(self, dim, num_tokens=64, num_heads=4, category_size=128, qkv_bias=True):
        super().__init__()
        self.dim = dim
        self.num_tokens = num_tokens
        self.num_heads = num_heads
        self.category_size = category_size

                                                            
        self.proj = nn.Linear(dim, dim, bias=qkv_bias)

        self.logit_scale = nn.Parameter(torch.log(10 * torch.ones((1, 1))), requires_grad=True)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, qkv, indices):

                      
        b, n, c3 = qkv.shape
        c = c3 // 3
        b, h, w = indices.shape
        tk_id = indices.flatten(1)
                            
        gs = min(n, self.category_size)              
        ng = (n + gs - 1) // gs
                                                                     
                                                         
                               
        x_sort_values, x_sort_indices = torch.sort(tk_id, dim=-1)
        x_sort_indices_reverse = index_reverse(x_sort_indices)
        shuffled_qkv = feature_shuffle(qkv, x_sort_indices)            
        pad_n = ng * gs - n
        paded_qkv = torch.cat((shuffled_qkv, torch.flip(shuffled_qkv[:, n - pad_n:n, :], dims=[1])), dim=1)
        y = paded_qkv.reshape(b, -1, gs, c3)

        qkv = y.reshape(b, ng, gs, 3, self.num_heads, c // self.num_heads).permute(3, 0, 1, 4, 2, 5)                           
        q, k, v = qkv[0], qkv[1], qkv[2]

                 
        attn = (q @ k.transpose(-2, -1))                     

        logit_scale = torch.clamp(self.logit_scale, max=torch.log(torch.tensor(1. / 0.01)).to(qkv.device)).exp()
        attn = attn * logit_scale

                 
        attn = self.softmax(attn)                     

                  
        y = (attn @ v).permute(0, 1, 3, 2, 4).reshape(b, n + pad_n, c)[:, :n, :]

        x = feature_shuffle(y, x_sort_indices_reverse)
        x = self.proj(x)

        return x

    def flops(self, n):
        flops = 0

                                          
        flops += n * self.dim * self.category_size
                         
        flops += n * self.dim * self.category_size
                          
        flops += n * self.dim * self.dim

        return flops
class FSQTransformerLayer(nn.Module):

    def __init__(self,
                 dim,
                 num_heads,
                 category_size,
                 num_tokens,
                 reducted_dim,
                 qkv_bias=True
                 ):
        super().__init__()

        self.dim = dim
        self.window_size = 8
        self.shift_size = 0
        self.wqkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
                                                                                          
        self.attn_aca = AC_MSA(
            self.dim,
            num_tokens=num_tokens,
            num_heads=num_heads,
            category_size=category_size,
            qkv_bias=qkv_bias,
        )


    def forward(self, x,indices):
        b, c, h, w = x.shape
        c3 = 3 * c
        x = x.flatten(2).permute(0,2,1)                   

        shortcut = x
        qkv = self.wqkv(x)

                                     
                
        x_aca = self.attn_aca(qkv, indices)

        x = shortcut + x_aca
        x = x.permute(0,2,1).reshape(b,c,h,w)

        return x

    def flops(self, input_resolution=None):
        flops = 0
        h, w = self.input_resolution if input_resolution is None else input_resolution

                            
        flops += self.dim * 3 * self.dim * h * w

                                      
        nw = h * w / self.window_size / self.window_size
        flops += nw * self.attn_win.flops(self.window_size * self.window_size)
        flops += self.attn_atd.flops(h * w)
        flops += self.attn_aca.flops(h * w)

             
        flops += 2 * h * w * self.dim * self.dim * self.mlp_ratio
        flops += h * w * self.dim * self.convffn_kernel_size ** 2 * self.mlp_ratio

        return flops
class Resblock(nn.Module):
    def __init__(self,dim):
        super(Resblock, self).__init__()
        self.conv1 = nn.Conv2d(dim,dim,3,1,1)
        self.conv2 = nn.Conv2d(dim,dim,3,1,1)
        self.gelu = nn.GELU()
    def forward(self, x):
        inter = self.conv1(x)
        inter = self.gelu(inter)
        inter = self.conv2(inter)+x
        return inter


class _Memory_Block(nn.Module):
    def __init__(self, hdim, kdim, moving_average_rate=0.999):
        super().__init__()
        kernel_size = 3
        self.c = hdim
        self.k = kdim

        self.moving_average_rate = moving_average_rate

        self.units = nn.Embedding(kdim, hdim)
        self.relu = nn.ReLU()
        self.power = nn.Parameter(torch.zeros(size=(1, 1, 1, hdim)))
        self.alpha = 4
        self.g = nn.Linear(hdim, hdim)
        self.dwc = nn.Conv2d(in_channels=hdim, out_channels=hdim, kernel_size=kernel_size,
                             groups=hdim, padding=kernel_size // 2)
    def update(self, x, score, m=None):
        if m is None:
            m = self.units.weight.data
        x = x.detach()
        embed_ind = torch.max(score, dim=1)[1]         
        embed_onehot = F.one_hot(embed_ind, self.k).type(x.dtype)          
        embed_onehot_sum = embed_onehot.sum(0)
        embed_sum = x.transpose(0, 1) @ embed_onehot          
        embed_mean = embed_sum / (embed_onehot_sum + 1e-6)
        new_data = m * self.moving_average_rate + embed_mean.t() * (1 - self.moving_average_rate)
        if self.training:
            self.units.weight.data = new_data
        return new_data

    def forward(self, x, update_flag=True):

        b, c, h, w = x.size()
        assert c == self.c
        k, c = self.k, self.c
        kernel_function = nn.ReLU()
        power = 1 + self.alpha * nn.functional.sigmoid(self.power)
        x = x.permute(0, 2, 3, 1)
        x = x.reshape(-1, c)          
        g = self.g(x)
        m = self.units.weight.data          

        xn = F.normalize(x, dim=1)          
        mn = F.normalize(m, dim=1)          
        score = torch.matmul(xn, mn.t())          

        if update_flag:
            m = self.update(x, score, m)
            mn = F.normalize(m, dim=1)          
                                                       

        q_pos = kernel_function(xn) ** power
        q_neg = kernel_function(-xn) ** power
        k_pos = kernel_function(mn) ** power
        k_neg = kernel_function(-mn) ** power
        q_sim = torch.cat([q_pos, q_neg],dim=-1)
        q_opp = torch.cat([q_neg, q_pos],dim=-1)
        k = torch.cat([k_pos, k_neg],dim=-1)
        v1, v2 = torch.chunk(m, 2, dim=-1)

        z = 1 / (q_sim @ k.mean(dim=-2, keepdim=True).transpose(-2, -1) + 1e-6)
                                          
        kv = (k.transpose(-2, -1) * (x.shape[0] ** -0.5)) @ (v1 * (x.shape[0] ** -0.5))
        x_sim = q_sim @ kv * z
        z = 1 / (q_opp @ k.mean(dim=-2, keepdim=True).transpose(-2, -1) + 1e-6)
                                          
        kv = (k.transpose(-2, -1) * (x.shape[0] ** -0.5)) @ (v2 * (x.shape[0] ** -0.5))
        x_opp = q_opp @ kv * z

        x = torch.cat([x_sim, x_opp], dim=-1)
        g = g.view(b, h, w, c).permute(0, 3, 1, 2)
                                     
                                                 
                                             
                                                    
        out = x.view(b, h, w, c).permute(0, 3, 1, 2)
        out = out+ self.dwc(out)
        out = out*g

        return out, score

class MEMBlock(nn.Module):
    def __init__(
            self,
            dim,
            num_heads=8,
            window_size=(8, 8),
            window_num=(8, 8),
            num_blocks=2,
            layernorm_type="WithBias",
    ):
        super().__init__()

        self.window_size = window_size
        self.window_num = window_num

        self.blocks = nn.ModuleList([])
        for _ in range(num_blocks):
            self.blocks.append(nn.ModuleList([
                PreNorm(dim, LocalMSA(dim=dim, window_size=window_size, num_heads=num_heads),
                        layernorm_type=layernorm_type),
                FSQTransformerLayer(dim=dim,
                                    num_heads=num_heads,
                                    category_size=dim,
                                    num_tokens=128,
                                    reducted_dim=dim // 2),
                                                                                                 
                                                         
                PreNorm(dim, FFN_FN(ffn_name="Gated_Dconv_FeedForward", dim=dim), layernorm_type=layernorm_type),
                PreNorm(dim, FFN_FN(ffn_name="Gated_Dconv_FeedForward", dim=dim), layernorm_type=layernorm_type)

            ]))
        self.r = 4
        self.levels = [8 for _ in range(self.r)]
                                                  
        self.fsq = FSQ(levels=self.levels)

        self.non_linear = nn.Sigmoid()
                                                
        self.fea_encoding = nn.Sequential(nn.Conv2d(dim,self.r,3,1,1),nn.GELU(),nn.Conv2d(self.r,self.r,3,1,1))
                                        
    def forward(self, x):
        x_encoding = self.fea_encoding(x)
                                            
        min_x = torch.min(x_encoding)
        max_x = torch.max(x_encoding)
        scale_x = (x_encoding-min_x)/(max_x-min_x)
        b,c,h,w = scale_x.shape
        quant_x = torch.round(scale_x * 32)
        flattened = quant_x.permute(0,2,3,1).reshape(b*h*w,c)            

        unique_vectors, inverse_indices = torch.unique(flattened, return_inverse=True, dim=0)

        indices = inverse_indices.reshape(b,h, w)
                                 
                                                                      
                                 
                                                                      
                                                         
         
                       
                                           
                                                                         
                                                              
         
                            
                                                                                 
         
                                             
                                               
                                                                            
         
                        
                                           
         
                
                                     
                                                                       
                                 
                                                
                    
                                      
        for (local_msa, nonlocal_msa, ffn1, ffn2) in self.blocks:
            x = x + ffn1(x)
            x = x + local_msa(x)
            x = x + ffn2(x)
            x = nonlocal_msa(x,indices)
        return x
class Block(nn.Module):
    def __init__(
            self,
            dim,
            num_heads=2,
            window_size=(8, 8),
            window_num=(8, 8),
            num_blocks=1,
            layernorm_type="WithBias",
    ):
        super().__init__()

        self.window_size = window_size
        self.window_num = window_num

        self.blocks = nn.ModuleList([])
        for _ in range(num_blocks):
            self.blocks.append(nn.ModuleList([
                PreNorm(dim, LocalMSA(dim=dim, window_size=window_size, num_heads=num_heads),
                        layernorm_type=layernorm_type),
                PreNorm(dim, FFN_FN(ffn_name="Gated_Dconv_FeedForward", dim=dim), layernorm_type=layernorm_type)

            ]))

    def forward(self, x):
        for (local_msa, ffn1) in self.blocks:
            x = x + ffn1(x)
            x = x + local_msa(x)

        return x
class Resblock(nn.Module):
    def __init__(self,dim):
        super(Resblock, self).__init__()
        self.conv1 = nn.Conv2d(dim,dim,3,1,1)
        self.conv2 = nn.Conv2d(dim,dim,3,1,1)
        self.gelu = nn.GELU()
    def forward(self, x):
        inter = self.conv1(x)
        inter = self.gelu(inter)
        inter = self.conv2(inter)+x
        return inter
class Encoder(nn.Module):
    def __init__(self,dim):
        super(Encoder, self).__init__()
        self.block1 = Block(dim)
        self.block2 = Block(dim)
        self.down = nn.Conv2d(dim,dim,4,2,1)
        self.gelu = nn.GELU()
    def forward(self, x):
        inter = self.block1(x)
        inter = self.down(inter)
        inter = self.block2(inter)
        return inter
class Decoder(nn.Module):
    def __init__(self,dim):
        super(Decoder, self).__init__()
        self.block1 = Block(dim)
        self.block2 = Block(dim)
        self.up = nn.ConvTranspose2d(dim, dim, stride=2, kernel_size=2, padding=0, output_padding=0)
        self.gelu = nn.GELU()
    def forward(self, x):
        inter = self.block1(x)
        inter = self.up(inter)
        inter = self.block2(inter)
        return inter
def get_WB_filter(size):
    ligne = []
    colonne = []
    for i in range(size):
        if (i + 1) <= np.floor(math.sqrt(16)):
            ligne.append(i + 1)
            colonne.append(i + 1)
        else:
            ligne.append(ligne[i - 1] - 1.0)
            colonne.append(colonne[i - 1] - 1.0)
    BilinearFilter = np.zeros(size * size)
    for i in range(size):
        for j in range(size):
            BilinearFilter[(j + i * size)] = (ligne[i] * colonne[j] / 16)
    filter0 = np.reshape(BilinearFilter, (size, size))
    return torch.from_numpy(filter0).float()
def mask_input(GT_image, msfa_size):
    mask = np.zeros((GT_image.shape[0], GT_image.shape[1], msfa_size ** 2), dtype=np.float32)
    for i in range(0,msfa_size):
        for j in range(0,msfa_size):
            mask[i::msfa_size, j::msfa_size, i*msfa_size+j] = 1
    input_image = mask * GT_image
    return input_image
class spa_memv3_polaq1_real11(nn.Module):

    def __init__(self, args):
        super(spa_memv3_polaq1_real11, self).__init__()
        num_blocks = 6
        dim = 48
        kdim = 512
        moving_average_rate = 0.999
        self.denoiser = nn.ModuleList([])
        for _ in range(num_blocks):
            self.denoiser.append(
                MEMBlock(
                    dim=dim,
                    num_heads=2,
                    window_size=[8,8],
                    window_num=[8,8],
                    layernorm_type="WithBias",
                    num_blocks=1
                )
            )                                                                
                                       
                                                                    
        self.embedding = nn.Conv2d(args.num_bands,dim,3,1,1)
        self.proj = nn.Conv2d(dim,args.num_bands,3,1,1)

        self.memory = nn.ModuleList([])
        self.alpha = nn.ModuleList([])
        self.beta = nn.ModuleList([])
        self.fusion = nn.ModuleList([])
        for _ in range(num_blocks//2):
            self.alpha.append(
                nn.Conv2d(dim,dim,3,1,1)
            )
            self.beta.append(
                nn.Conv2d(dim,dim,3,1,1)
            )
            self.fusion.append(
                nn.Conv2d(2*dim,dim,3,1,1)
            )
            self.memory.append(
                _Memory_Block(dim, kdim, moving_average_rate)
            )
                                               
                                              
                                                  

        self.apply(self._init_weights)
        self.WB_Conv = nn.Conv2d(in_channels=args.num_bands, out_channels=args.num_bands, kernel_size=7, stride=1, padding=3, bias=False,
                                 groups=16)
        cout, cin, h, w = self.WB_Conv.weight.data.size()
        self.WB_Conv.weight.data = get_WB_filter(7).view(1, 1, h, w).repeat(cout, cin, 1, 1)
        self.WB_Conv.requires_grad = False

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Conv2d):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Conv2d) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
    def forward(self, y, mask=None):
        alpha_list = []
        beta_list = []
        mask = torch.zeros(y.shape[0],16,y.shape[2],y.shape[3]).to(y.device)
        msfa_size = 4
        for i in range(0, msfa_size):
            for j in range(0, msfa_size):
                mask[:, i * msfa_size + j,i::msfa_size, j::msfa_size] = 1
        input_image = mask * y
                                             
        Xt1 = self.WB_Conv(input_image)
        
        fea = self.embedding(Xt1)
        for i in range(len(self.denoiser)):
            if i<=2:
                mem,_ = self.memory[i](fea)
                alpha = self.alpha[i](mem)
                beta = self.beta[i](mem)
                                            
                alpha_list.append(alpha)
                beta_list.append(beta)
                                                                     
            if i>2:
                mem_affine = alpha_list[5-i] * fea + beta_list[5-i]
                fea = self.fusion[i-3](torch.cat([mem_affine,fea],dim=1))
            fea = fea + self.denoiser[i](fea)
        Xt = self.proj(fea) + Xt1
                                                    
                                                  
                    
        return Xt
                                      
             
                               
                                    
                                      
                                         
             
                                              
                                                 
                                 
                                         
                                               
                                                 
                                   
                                  
     
     
                   


if __name__ == '__main__':
    import scipy.io as sio
                              
    import os
    import time
    import matplotlib.pyplot as plt
    from fvcore.nn import FlopCountAnalysis
    import hdf5storage
    from collections import OrderedDict
    from matplotlib.colors import ListedColormap
    from collections import Counter
    def load_raw(filepath):
        mat = hdf5storage.loadmat(filepath)
        img = mat['mosaic']
        return img
    def load_target(filepath):
        mat = hdf5storage.loadmat(filepath)
                      
        img = mat['cube']
        norm_factor = mat['norm_factor']

                          
                               
                                 
                                                
        return img, norm_factor
    def gen_mask(msfa, size, device):
        _, w, h = size
        p = msfa.size(1)
        quotient_w, remainder_w = divmod(w, p)
        quotient_h, remainder_h = divmod(h, p)
        if remainder_w == 0 and remainder_h == 0:
            mask = msfa.repeat(1, quotient_w, quotient_h)
        else:
            mask = torch.zeros(size=size)               
            mask[:, :(quotient_w * p), :(quotient_h * p)] = msfa.repeat(1, quotient_w, quotient_h)
            if remainder_w > 0:
                mask[:, -remainder_w:, :] = mask[:, 0:remainder_w, :]
            if remainder_h > 0:
                mask[:, :, -remainder_h:] = mask[:, :, 0:remainder_h]
        return mask.numpy()
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = spa_memv3_polaq1_real1().cuda()
                                                       
    input = torch.randn(1,1,256,256).cuda().float()
                                                                                
    mask = torch.randn(1,16,256,256).cuda().float()
                      
                          
                 
    print('Parameters number is ', sum(param.numel() for param in model.parameters()))

    for i in range(1):
        with torch.no_grad():
            start = time.time()
            x_rec = model(input, mask)
                                      
            end = time.time()
            print('time:', end - start)
    print(x_rec.shape)
    with torch.no_grad():
                                                                
                                                                           
                                                                        
         
        flops = FlopCountAnalysis(model, inputs=((input, mask)))
        n_param = sum([p.nelement() for p in model.parameters()])
        print("FLOPs=", str(flops.total() / (1024 * 1024 * 1024)) + '{}'.format("G"))
        print("params=", str(n_param / (1024 * 1024)) + '{}'.format("M"))
    '''os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    height = 256
    width = 256
    msfa_path = 'G:/Dataset/MSFA_16.mat'#'/home/liumengzu/Data/MSFA/MSFA_16.mat'#'/home/liumengzu/Data/MSFA/MSFA_16.mat'#'G:/Dataset/MSFA_16.mat'#'/home/liumengzu/Data/MSFA/MSFA_16.mat'
    raw_path = 'G:/Dataset/ARAD_testing/test_mosaic/ARAD_1K_0901.raw.mat'
    target_path = 'G:/Dataset/ARAD_testing/test_spectral_16/ARAD_1K_0901_16.mat'
    model_path = 'G:/Code/my_test_code/2025/demosaicing/light/model_checkpoint/DERNN_v2_spafsq2v1.pth'
    raw = load_raw(raw_path)
    target,_ = load_target(target_path)
    model_state_dict = torch.load(model_path)
    new_state_dict = OrderedDict()
    for k, v in model_state_dict['model'].items():
        name = k[7:] 
        new_state_dict[name] = v
    mask = gen_mask(torch.from_numpy(sio.loadmat(msfa_path)['msfa']).permute(2, 0, 1),
                         (16, 480, 512), 'cuda')
    print(raw.shape,target.shape)
    model = spa_memv3_polaq1().cuda()
    #model.load_state_dict(new_state_dict,strict=False)
    input = torch.from_numpy(raw).unsqueeze(0).unsqueeze(0).cuda().float()
    gt = torch.from_numpy(target).unsqueeze(0).permute(0,3,1,2).float()#.cuda()
    mask = torch.from_numpy(mask).unsqueeze(0).cuda().float()
    #print(mask.shape)
    # model = model.cuda()
    #print(model)
    print('Parameters number is ', sum(param.numel() for param in model.parameters()))

    for i in range(1):
        with torch.no_grad():
            start = time.time()
            x_rec = model(input, mask)
            # print(x1.shape,x2.shape)
            end = time.time()
            print('time:', end - start)
    print(x_rec.shape)
    with torch.no_grad():
        # flops, params = profile(model, inputs=(input, (mask)))
        # print("FLOPs=", str(flops / (1024*1024*1024)) + '{}'.format("G"))
        # print("params=", str(params / (1024*1024)) + '{}'.format("M"))
        #
        flops = FlopCountAnalysis(model, inputs=((x, m)))
        n_param = sum([p.nelement() for p in model.parameters()])
        print("FLOPs=", str(flops.total() / (1024 * 1024 * 1024)) + '{}'.format("G"))
        print("params=", str(n_param / (1024 * 1024)) + '{}'.format("M"))'''
                                                    
                                                                                                                                          

                                             
                                             

class DWT_Function(Function):
    @staticmethod
    def forward(ctx, x, w_ll, w_lh, w_hl, w_hh):
        ctx.save_for_backward(w_ll, w_lh, w_hl, w_hh)
        ctx.shape = x.shape

        dim = x.shape[1]
        x_ll = torch.nn.functional.conv2d(x, w_ll.expand(dim, -1, -1, -1), stride=2, groups=dim)
        x_lh = torch.nn.functional.conv2d(x, w_lh.expand(dim, -1, -1, -1), stride=2, groups=dim)
        x_hl = torch.nn.functional.conv2d(x, w_hl.expand(dim, -1, -1, -1), stride=2, groups=dim)
        x_hh = torch.nn.functional.conv2d(x, w_hh.expand(dim, -1, -1, -1), stride=2, groups=dim)
        x = torch.cat([x_ll, x_lh, x_hl, x_hh], dim=1)
        return x

    @staticmethod
    def backward(ctx, dx):
        if ctx.needs_input_grad[0]:
            w_ll, w_lh, w_hl, w_hh = ctx.saved_tensors
            _, C, _, _ = ctx.shape
            dx_ll, dx_lh, dx_hl, dx_hh = dx[:, :C], dx[:, C:C * 2], dx[:, C * 2:C * 3], dx[:, C * 3:]

            dx_x_ll = torch.nn.functional.conv_transpose2d(dx_ll, w_ll.expand(C, -1, -1, -1) * 4, stride=2, groups=C)
            dx_x_lh = torch.nn.functional.conv_transpose2d(dx_lh, w_lh.expand(C, -1, -1, -1) * 4, stride=2, groups=C)
            dx_x_hl = torch.nn.functional.conv_transpose2d(dx_hl, w_hl.expand(C, -1, -1, -1) * 4, stride=2, groups=C)
            dx_x_hh = torch.nn.functional.conv_transpose2d(dx_hh, w_hh.expand(C, -1, -1, -1) * 4, stride=2, groups=C)
            return dx_x_ll + dx_x_lh + dx_x_hl + dx_x_hh, None, None, None, None
        else:
            return dx, None, None, None, None


class DWT_2D(nn.Module):
    def __init__(self):
        super(DWT_2D, self).__init__()
        w_ll = torch.tensor([[[[0.25, 0.25], [0.25, 0.25]]]], dtype=torch.float32, requires_grad=False)
        w_lh = torch.tensor([[[[0.25, 0.25], [-0.25, -0.25]]]], dtype=torch.float32, requires_grad=False)
        w_hl = torch.tensor([[[[0.25, -0.25], [0.25, -0.25]]]], dtype=torch.float32, requires_grad=False)
        w_hh = torch.tensor([[[[0.25, -0.25], [-0.25, 0.25]]]], dtype=torch.float32, requires_grad=False)

        self.register_buffer('w_ll', w_ll)
        self.register_buffer('w_lh', w_lh)
        self.register_buffer('w_hl', w_hl)
        self.register_buffer('w_hh', w_hh)

        self.w_ll = w_ll.to(dtype=torch.float32)
        self.w_lh = w_lh.to(dtype=torch.float32)
        self.w_hl = w_hl.to(dtype=torch.float32)
        self.w_hh = w_hh.to(dtype=torch.float32)

    def forward(self, x):
        return DWT_Function.apply(x, self.w_ll, self.w_lh, self.w_hl, self.w_hh)


class IDWT_Function(Function):
    @staticmethod
    def forward(ctx, x, filters):
        ctx.save_for_backward(filters)
        ctx.shape = x.shape

        _, C, _, _ = x.shape
        w_ll, w_lh, w_hl, w_hh = torch.unbind(filters, dim=0)
        x_ll, x_lh, x_hl, x_hh = x[:, :C // 4], x[:, C // 4:C * 2 // 4], x[:, C * 2 // 4:C * 3 // 4], x[:, C * 3 // 4:]
        x_1_ll = torch.nn.functional.conv_transpose2d(x_ll, w_ll.expand(C // 4, -1, -1, -1), stride=2, groups=C // 4)
        x_1_lh = torch.nn.functional.conv_transpose2d(x_lh, w_lh.expand(C // 4, -1, -1, -1), stride=2, groups=C // 4)
        x_1_hl = torch.nn.functional.conv_transpose2d(x_hl, w_hl.expand(C // 4, -1, -1, -1), stride=2, groups=C // 4)
        x_1_hh = torch.nn.functional.conv_transpose2d(x_hh, w_hh.expand(C // 4, -1, -1, -1), stride=2, groups=C // 4)
        return x_1_ll + x_1_lh + x_1_hl + x_1_hh

    @staticmethod
    def backward(ctx, dx):
        if ctx.needs_input_grad[0]:
            filters = ctx.saved_tensors
            filters = filters[0]
            _, C, _, _ = ctx.shape
            C //= 4

            w_ll, w_lh, w_hl, w_hh = torch.unbind(filters, dim=0)
            x_ll = torch.nn.functional.conv2d(dx, w_ll.unsqueeze(1).expand(C, -1, -1, -1) / 4, stride=2, groups=C)
            x_lh = torch.nn.functional.conv2d(dx, w_lh.unsqueeze(1).expand(C, -1, -1, -1) / 4, stride=2, groups=C)
            x_hl = torch.nn.functional.conv2d(dx, w_hl.unsqueeze(1).expand(C, -1, -1, -1) / 4, stride=2, groups=C)
            x_hh = torch.nn.functional.conv2d(dx, w_hh.unsqueeze(1).expand(C, -1, -1, -1) / 4, stride=2, groups=C)
            dx = torch.cat([x_ll, x_lh, x_hl, x_hh], dim=1)
        return dx, None


class IDWT_2D(nn.Module):
    def __init__(self):
        super(IDWT_2D, self).__init__()
        w_ll = torch.tensor([[[[1, 1], [1, 1]]]], dtype=torch.float32, requires_grad=False)
        w_lh = torch.tensor([[[[1, 1], [-1, -1]]]], dtype=torch.float32, requires_grad=False)
        w_hl = torch.tensor([[[[1, -1], [1, -1]]]], dtype=torch.float32, requires_grad=False)
        w_hh = torch.tensor([[[[1, -1], [-1, 1]]]], dtype=torch.float32, requires_grad=False)

        filters = torch.cat([w_ll, w_lh, w_hl, w_hh], dim=0)
        self.register_buffer('filters', filters)
        self.filters = filters

    def forward(self, x):
        return IDWT_Function.apply(x, self.filters)


class raise_channel(nn.Module):
    def __init__(self, in_channel, target_channel):
        super(raise_channel, self).__init__()
        self.raise_conv = nn.Sequential(
            nn.Conv2d(in_channel, target_channel, 5, 1, 2, bias=True),
            nn.PReLU(num_parameters=target_channel, init=0.01),
            nn.Conv2d(target_channel, target_channel, 3, 1, 1, bias=True),
        )

    def forward(self, x):
        x = self.raise_conv(x)
        return x


class reduce_channel(nn.Module):
    def __init__(self, ms_target_channel, L_up_channel):
        super(reduce_channel, self).__init__()
        self.reduce_conv = nn.Sequential(
            nn.Conv2d(ms_target_channel, ms_target_channel, 3, 1, 1, bias=True),
            nn.PReLU(num_parameters=ms_target_channel, init=0.01),
            nn.Conv2d(ms_target_channel, L_up_channel, 3, 1, 1, bias=True),
            nn.Conv2d(L_up_channel, L_up_channel, 3, 1, 1, bias=True),
        )

    def forward(self, x):
        return self.reduce_conv(x)


class FFN(nn.Module):
    def __init__(self, in_channel, FFN_channel, out_channel):
        super(FFN, self).__init__()
        self.FFN_channel, self.out_channel = FFN_channel, out_channel
        self.linear_1 = nn.Linear(in_channel, FFN_channel)
        self.conv1 = nn.Conv2d(FFN_channel, FFN_channel, 3, 1, 1, bias=True)
        self.conv2 = nn.Conv2d(FFN_channel, FFN_channel, 1, 1, 0, bias=True)
        self.linear_2 = nn.Linear(FFN_channel, out_channel)
        self.act = nn.PReLU(num_parameters=FFN_channel, init=0.01)

    def forward(self, x):
        B, C, H, W = x.shape
        rs1 = self.linear_1(x.permute(0, 2, 3, 1).reshape(B, -1, C)).permute(0, 2, 1).reshape(B, self.FFN_channel, H, W)
        rs2 = self.act(self.conv1(rs1))
        rs3 = self.conv2(rs2) + rs1
        rs4 = self.linear_2(rs3.permute(0, 2, 3, 1).reshape(B, -1, self.FFN_channel)).permute(0, 2, 1).reshape(B, self.out_channel, H, W)
        return rs4


class FFN_2(nn.Module):
    def __init__(self, in_channel, FFN_channel, out_channel):
        super(FFN_2, self).__init__()
        self.conv1 = nn.Conv2d(in_channel, FFN_channel, 3, 1, 2, bias=True, dilation=2)
        self.conv2 = nn.Conv2d(FFN_channel, FFN_channel, 3, 1, 1, bias=True)
        self.conv3 = nn.Conv2d(FFN_channel, FFN_channel, 1, 1, 0, bias=True)
        self.conv4 = nn.Conv2d(FFN_channel, out_channel, 3, 1, 1, bias=True)
        self.act = nn.PReLU(num_parameters=FFN_channel, init=0.01)

    def forward(self, x):
        rs1 = self.conv1(x)
        rs2 = self.act(self.conv2(rs1))
        rs3 = self.conv3(rs2) + rs1
        rs4 = self.conv4(rs3)
        return rs4


class conv_IDWT(nn.Module):
    def __init__(self, channel):
        super(conv_IDWT, self).__init__()
        self.res_block = resblock(channel=channel)
        self.IDWT = IDWT_2D()

    def forward(self, x):
        rs1 = self.IDWT(x)
        rs2 = self.res_block(rs1)
        return rs2


class resblock(nn.Module):
    def __init__(self, channel):
        super(resblock, self).__init__()
        self.conv1 = nn.Conv2d(channel, channel, 3, 1, 1, bias=True)
        self.conv2 = nn.Conv2d(channel, channel, 3, 1, 1, bias=True)
        self.act = nn.PReLU(num_parameters=channel, init=0.01)

    def forward(self, x):
        rs1 = self.act(self.conv1(x))
        rs2 = self.conv2(rs1) + x
        return rs2


class DWC(nn.Module):
    def __init__(self, channel):
        super(DWC, self).__init__()
        self.linear = nn.Linear(channel, channel, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        B, C, H, W = x.shape
        rs1 = self.linear(x.permute(0, 2, 3, 1).reshape(B, -1, C))
        rs2 = self.sigmoid(rs1).permute(0, 2, 1).reshape(B, C, H, W)
        return rs2


class Attention(nn.Module):
    def __init__(self, channel, head_channel, dropout):
        super(Attention, self).__init__()
        self.head_channel, self.channel = head_channel, channel
        self.q = nn.Sequential(
            nn.LayerNorm(channel),
            nn.Linear(channel, channel * 2, bias=True),
            nn.LeakyReLU(0.01),
            nn.Linear(channel * 2, channel, bias=True),
            nn.Dropout(dropout),
        )
        self.k = nn.Sequential(
            nn.LayerNorm(channel),
            nn.Linear(channel, channel * 2, bias=True),
            nn.LeakyReLU(0.01),
            nn.Linear(channel * 2, channel, bias=True),
            nn.Dropout(dropout),
        )
        self.v = nn.Sequential(
            nn.LayerNorm(channel),
            nn.Linear(channel, channel * 2, bias=True),
            nn.LeakyReLU(0.01),
            nn.Linear(channel * 2, channel, bias=True),
            nn.Dropout(dropout),
        )
        self.scale = head_channel ** 0.5
        self.num_head = channel // self.head_channel
        self.mlp_1 = nn.Sequential(
            nn.Linear(channel, channel * 2, bias=True),
            nn.LeakyReLU(0.01),
            nn.Linear(channel * 2, channel, bias=True),
            nn.Dropout(dropout),
        )
        self.mlp_2 = nn.Sequential(
            nn.Linear(channel, channel * 2, bias=True),
            nn.LeakyReLU(0.01),
            nn.Linear(channel * 2, channel, bias=True),
            nn.Dropout(dropout),
        )

    def forward(self, q, k, v):
        B, q_C, H, W = q.shape
        _, v_C, _, _ = v.shape
        q_attn = self.q(q.permute(0, 2, 3, 1).reshape(B, -1, q_C)).reshape(B, -1, self.num_head, self.head_channel).permute(0, 2, 1, 3)
        k_attn = self.k(k.permute(0, 2, 3, 1).reshape(B, -1, q_C)).reshape(B, -1, self.num_head, self.head_channel).permute(0, 2, 3, 1)
        v_attn_1 = self.v(v.permute(0, 2, 3, 1).reshape(B, -1, v_C))
        v_attn = v_attn_1.reshape(B, -1, self.num_head, self.head_channel).permute(0, 2, 1, 3)
        attn = ((q_attn @ k_attn) / self.scale).softmax(dim=-1)
        x = (attn @ v_attn).permute(0, 2, 1, 3).reshape(B, -1, v_C)
        rs1 = v_attn_1.permute(0, 2, 1).reshape(B, q_C, H, W) + self.mlp_1(x).permute(0, 2, 1).reshape(B, v_C, H, W)
        rs2 = rs1 + self.mlp_2(rs1.permute(0, 2, 3, 1).reshape(B, -1, v_C)).permute(0, 2, 1).reshape(B, v_C, H, W)
        return rs2


class combine(nn.Module):
    def __init__(self, channel):
        super(combine, self).__init__()
        self.resblock = resblock(channel=channel)
        self.a = nn.Parameter(torch.tensor(0.33), requires_grad=True)
        self.b = nn.Parameter(torch.tensor(0.33), requires_grad=True)

    def forward(self, x1, x2, x3):
        rs1 = self.a * x1 + self.b * x2 + (1 - self.a - self.b) * x3
        rs2 = self.resblock(rs1)
        return rs2


class S_MWiT(nn.Module):
    def __init__(self, pan_ll_channel, L_up_channel, head_channel, dropout):
        super(S_MWiT, self).__init__()
        self.pan_ll_channel = pan_ll_channel
        self.WD = DWT_2D()
        self.v_ll_attn = Attention(channel=L_up_channel, head_channel=head_channel, dropout=dropout)
        self.v_lh_attn = Attention(channel=L_up_channel, head_channel=head_channel, dropout=dropout)
        self.v_hl_attn = Attention(channel=L_up_channel, head_channel=head_channel, dropout=dropout)
        self.v_hh_attn = Attention(channel=L_up_channel, head_channel=head_channel, dropout=dropout)
        self.conv_idwt_pan = conv_IDWT(channel=pan_ll_channel)
        self.wd_ll_conv = DWC(channel=pan_ll_channel)
        self.wd_lh_conv = DWC(channel=pan_ll_channel)
        self.wd_hl_conv = DWC(channel=pan_ll_channel)
        self.wd_hh_conv = DWC(channel=pan_ll_channel)
        self.conv_idwt_up = conv_IDWT(channel=L_up_channel)
        self.combine = combine(channel=L_up_channel)
        self.resblock = resblock(channel=L_up_channel)
        self.resblock_1 = resblock(channel=L_up_channel)
        self.mlp = FFN(in_channel=L_up_channel, FFN_channel=L_up_channel // 2, out_channel=L_up_channel)
        self.conv_x = FFN_2(in_channel=L_up_channel, FFN_channel=L_up_channel // 2, out_channel=L_up_channel)
        self.conv_v = FFN_2(in_channel=L_up_channel, FFN_channel=L_up_channel // 2, out_channel=L_up_channel)

    def forward(self, pan_ll, L_up, back_img):
        wd_ll, wd_lh, wd_hl, wd_hh = torch.split(self.WD(pan_ll), [self.pan_ll_channel, self.pan_ll_channel, self.pan_ll_channel, self.pan_ll_channel], dim=1)

        pre_v = self.combine(x1=wd_ll, x2=L_up, x3=self.mlp(back_img))
        v = self.resblock(pre_v)

        v_ll = self.v_ll_attn(q=wd_ll, k=wd_ll, v=v)
        v_lh = self.v_lh_attn(q=wd_lh, k=wd_ll, v=v)
        v_hl = self.v_hl_attn(q=wd_hl, k=wd_ll, v=v)
        v_hh = self.v_hh_attn(q=wd_hh, k=wd_ll, v=v)
        v_idwt = self.conv_idwt_up(torch.cat([v_ll, v_lh, v_hl, v_hh], dim=1))

        x_idwt = self.conv_idwt_pan(
            torch.cat([self.wd_ll_conv(wd_ll), self.wd_lh_conv(wd_lh), self.wd_hl_conv(wd_hl), self.wd_hh_conv(wd_hh)],
                      dim=1))
        x_1 = self.conv_x(x_idwt) + self.conv_v(v_idwt)
        x = self.resblock_1(x_1)
        return x


class F_MWiT(nn.Module):
    def __init__(self, pan_channel, L_up_channel, head_channel, dropout):
        super(F_MWiT, self).__init__()
        self.s_mwit = S_MWiT(pan_ll_channel=pan_channel, L_up_channel=L_up_channel, head_channel=head_channel, dropout=dropout)
        self.combine = combine(channel=L_up_channel)
        self.mlp = FFN(in_channel=L_up_channel, FFN_channel=L_up_channel // 2, out_channel=L_up_channel)
        self.resblock = resblock(channel=L_up_channel)

    def forward(self, pan, L_up, back_img, lms):
        x = self.s_mwit(pan_ll=pan, L_up=L_up, back_img=back_img)
        x = self.combine(x1=pan, x2=lms, x3=self.mlp(x))
        x = self.resblock(x)
        return x

             
class L_MWiT(nn.Module):
    def __init__(self, pan_ll_channel, L_up_channel, head_channel, dropout):
        super(L_MWiT, self).__init__()
        self.pan_ll_channel = pan_ll_channel
        self.WD = DWT_2D()
        self.v_ll_attn = Attention(channel=L_up_channel, head_channel=head_channel, dropout=dropout)
        self.v_lh_attn = Attention(channel=L_up_channel, head_channel=head_channel, dropout=dropout)
        self.v_hl_attn = Attention(channel=L_up_channel, head_channel=head_channel, dropout=dropout)
        self.v_hh_attn = Attention(channel=L_up_channel, head_channel=head_channel, dropout=dropout)
        self.mlp = FFN(in_channel=L_up_channel, FFN_channel=L_up_channel // 2, out_channel=L_up_channel)
        self.wd_ll_conv = DWC(channel=pan_ll_channel)
        self.wd_lh_conv = DWC(channel=pan_ll_channel)
        self.wd_hl_conv = DWC(channel=pan_ll_channel)
        self.wd_hh_conv = DWC(channel=pan_ll_channel)
        self.conv_idwt_pan = conv_IDWT(channel=pan_ll_channel)
        self.conv_idwt_up = conv_IDWT(channel=L_up_channel)
        self.combine = combine(channel=L_up_channel)
        self.resblock = resblock(channel=L_up_channel)
        self.resblock_1 = resblock(channel=L_up_channel)
        self.conv_x = FFN_2(in_channel=L_up_channel, FFN_channel=L_up_channel // 2, out_channel=L_up_channel)
        self.conv_v = FFN_2(in_channel=L_up_channel, FFN_channel=L_up_channel // 2, out_channel=L_up_channel)

    def forward(self, pan_ll, back_img, L_up):
        wd_ll, wd_lh, wd_hl, wd_hh = torch.split(self.WD(pan_ll),
                                                 [self.pan_ll_channel, self.pan_ll_channel, self.pan_ll_channel,
                                                  self.pan_ll_channel], dim=1)

        pre_v = self.combine(x1=wd_ll, x2=L_up, x3=self.mlp(back_img))
        v = self.resblock(pre_v)

        v_ll = self.v_ll_attn(q=wd_ll, k=wd_ll, v=v)
        v_lh = self.v_lh_attn(q=wd_lh, k=wd_ll, v=v)
        v_hl = self.v_hl_attn(q=wd_hl, k=wd_ll, v=v)
        v_hh = self.v_hh_attn(q=wd_hh, k=wd_ll, v=v)
        v_idwt = self.conv_idwt_up(torch.cat([v_ll, v_lh, v_hl, v_hh], dim=1))

        x_idwt = self.conv_idwt_pan(
            torch.cat([self.wd_ll_conv(wd_ll), self.wd_lh_conv(wd_lh), self.wd_hl_conv(wd_hl), self.wd_hh_conv(wd_hh)],
                      dim=1))
        x_1 = self.conv_x(x_idwt) + self.conv_v(v_idwt)
        x = self.resblock_1(x_1)
        return x


class HWViT(nn.Module):
    def __init__(self, L_up_channel, pan_channel, pan_target_channel, ms_target_channel, head_channel, dropout):
        super(HWViT, self).__init__()
        self.pan_channel = pan_channel
        self.lms = nn.Sequential(
            nn.Conv2d(L_up_channel, L_up_channel * 4, 3, 1, 1, bias=True),
            nn.PixelShuffle(2),
        )
        self.pan_raise_channel = raise_channel(in_channel=pan_channel, target_channel=pan_target_channel)
        self.lms_raise_channel = raise_channel(in_channel=L_up_channel, target_channel=ms_target_channel)
        self.ms_raise_channel = raise_channel(in_channel=L_up_channel, target_channel=ms_target_channel)
        self.reduce_channel = reduce_channel(ms_target_channel=ms_target_channel, L_up_channel=L_up_channel)
        self.F_MWiT_block = F_MWiT(L_up_channel=ms_target_channel, pan_channel=pan_target_channel, head_channel=head_channel, dropout=dropout)
        self.L_MWiT_block = L_MWiT(L_up_channel=ms_target_channel, pan_ll_channel=pan_target_channel, head_channel=head_channel, dropout=dropout)
        self.lms_down_2 = nn.AvgPool2d(kernel_size=2, stride=2)
        self.lms_down_4 = nn.AvgPool2d(kernel_size=4, stride=4)
        self.pan_down_2 = nn.AvgPool2d(kernel_size=2, stride=2)
        self.act_1 = nn.PReLU(num_parameters=L_up_channel, init=0.01)
        self.act_2 = nn.PReLU(num_parameters=L_up_channel, init=0.01)

    def forward(self, ms, pan):
        lms = torch.nn.functional.interpolate(ms, scale_factor=2, mode='bilinear')
        pan = self.pan_raise_channel(pan)
        lms_1 = self.act_1(self.lms(ms) + lms)
        lms_2 = self.lms_raise_channel(lms_1)
        back_1 = self.L_MWiT_block(pan_ll=self.lms_down_2(pan), back_img=self.lms_down_2(self.ms_raise_channel(ms)), L_up=self.lms_down_4(lms_2))
        back_2 = self.F_MWiT_block(pan=pan, L_up=self.lms_down_2(lms_2), back_img=back_1, lms=lms_2)
        back = self.reduce_channel(back_2)
        result = self.act_2(back + lms_1)
        return result