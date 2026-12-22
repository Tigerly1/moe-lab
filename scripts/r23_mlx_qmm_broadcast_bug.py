"""mx.quantized_matmul with a 2-D x and a 3-D w returns only batch 0, with no error (MLX 0.32.4 and 0.33.0, Metal and CPU).

mx.matmul broadcasts the same shapes. In ops.cpp the inputs are broadcast only when x.ndim() > 2 && w.ndim() > 2.
"""

import mlx.core as mx
mx.random.seed(0)
f=lambda a,c:round((mx.linalg.norm((a-c).flatten())/mx.linalg.norm(c.flatten())).item(),5)
print(mx.__version__)
for K,N,U,M in ((768,2048,2,2),(512,64,2,2),(512,64,2,1),(512,64,1,2),(512,64,3,8)):
    w,s,b=mx.quantize(mx.random.normal((U,N,K)),group_size=64,bits=4)
    x=mx.random.normal((M,K)); W=mx.dequantize(w,s,b,group_size=64,bits=4); ref=x@W.swapaxes(-1,-2)
    q=lambda x,**k:mx.quantized_matmul(x,w,s,b,transpose=True,group_size=64,bits=4,**k)
    bx=mx.broadcast_to(x,(U,M,K))
    print((K,N,U,M),"x 2D",f(q(x),ref),"| broadcast_to",f(q(bx),ref),"| contiguous",f(q(mx.contiguous(bx)),ref),"| cpu",f(q(x,stream=mx.cpu),ref))
