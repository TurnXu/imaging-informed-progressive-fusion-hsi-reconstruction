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
                                                    
                                                                                                                                          

                                             
                                             

def hp(x):
    C = x.shape[1]
    kernel = torch.zeros(1, 1, 3, 3).to(x.device)
    kernel[0, 0] = torch.tensor([[1., 1., 1.],
                                [1., -8., 1.],
                                [1., 1., 1.]])
    kernel = kernel.repeat(C, 1, 1, 1)
    y = nn.functional.conv2d(x, kernel, stride=1, padding=3//2, groups=C)

    return y

class Generator(nn.Module):                                                      
    def __init__(self, args):
        super(Generator, self).__init__()
        self.scale_factor = args.spatial_ratio
        self.conv1 = nn.Conv2d(args.num_bands+1, 64, 9, 1, 4)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(64 + args.num_bands+1, 32, 5, 1, 2)
        self.bn2 = nn.BatchNorm2d(32)
        self.relu2 = nn.ReLU()
        self.conv3 = nn.Conv2d(32+64+args.num_bands+1, args.num_bands, 5, 1, 2)
        self.tanh = nn.Tanh()

    def forward(self, lrms, pan):
        upms = torch.nn.functional.interpolate(lrms, scale_factor=self.scale_factor, mode="bilinear")
        x0 = torch.cat((upms, pan), 1)
        x1 = self.relu1(self.bn1(self.conv1(x0)))
        x2 = self.relu2(self.bn2(self.conv2(torch.cat((x0, x1), 1))))
        x3 = self.tanh(self.conv3(torch.cat((x0, x1, x2), 1)))
        return x3

class Discriminator_spe(nn.Module):
    def __init__(self, args):
        super(Discriminator_spe, self).__init__()
        self.scale_factor = args.spatial_ratio
        self.conv1 = nn.Conv2d(args.num_bands, 16, 3, 2, 1)
        self.lrelu1 = nn.LeakyReLU(0.2)

        self.conv2 = nn.Conv2d(16, 32, 3, 2, 1)
        self.bn2 = nn.BatchNorm2d(32)
        self.lrelu2 = nn.LeakyReLU(0.2)

        self.conv3 = nn.Conv2d(32, 64, 3, 2, 1)
        self.bn3 = nn.BatchNorm2d(64)
        self.lrelu3 = nn.LeakyReLU(0.2)

        self.conv4 = nn.Conv2d(64, 128, 3, 2, 1)
        self.bn4 = nn.BatchNorm2d(128)
        self.lrelu4 = nn.LeakyReLU(0.2)

        self.conv5 = nn.Conv2d(128, 1, 4, 4, 1)
        self.lrelu5 = nn.LeakyReLU(0.2)

    def forward(self, x):
        x = self.lrelu1(self.conv1(x))
        x = self.lrelu2(self.bn2(self.conv2(x)))
        x = self.lrelu3(self.bn3(self.conv3(x)))
        x = self.lrelu4(self.bn4(self.conv4(x)))
        x = self.lrelu5(self.conv5(x))

        return x

class Discriminator_spa(nn.Module):
    def __init__(self, args):
        super(Discriminator_spa, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, 2, 1)
        self.lrelu1 = nn.LeakyReLU(0.2)

        self.conv2 = nn.Conv2d(16, 32, 3, 2, 1)
        self.bn2 = nn.BatchNorm2d(32)
        self.lrelu2 = nn.LeakyReLU(0.2)

        self.conv3 = nn.Conv2d(32, 64, 3, 2, 1)
        self.bn3 = nn.BatchNorm2d(64)
        self.lrelu3 = nn.LeakyReLU(0.2)

        self.conv4 = nn.Conv2d(64, 128, 3, 2, 1)
        self.bn4 = nn.BatchNorm2d(128)
        self.lrelu4 = nn.LeakyReLU(0.2)

        self.conv5 = nn.Conv2d(128, 1, 4, 4, 1)
        self.lrelu5 = nn.LeakyReLU(0.2)

    def forward(self, x):
        x = self.lrelu1(self.conv1(x))
        x = self.lrelu2(self.bn2(self.conv2(x)))
        x = self.lrelu3(self.bn3(self.conv3(x)))
        x = self.lrelu4(self.bn4(self.conv4(x)))
        x = self.lrelu5(self.conv5(x))

        return x