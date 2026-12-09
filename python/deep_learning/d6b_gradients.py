"""Batched straight-line Integrated Gradients and fixed-weight compatibility tests."""
import math
import time
import numpy as np
import torch
from benchmark_d3 import peak_mib


def integrate(fn,x,ref,steps):
    delta=x-ref
    total=torch.zeros_like(x,dtype=torch.float64)
    shape=(-1,)+(1,)*x.ndim
    for start in range(0,steps,16):
        ts=(torch.arange(start,min(start+16,steps),dtype=x.dtype)+.5)/steps
        path=(ref+ts.reshape(shape)*delta).flatten(0,1).detach().requires_grad_(True)
        grad=torch.autograd.grad(fn(path).sum(),path)[0]
        assert torch.isfinite(grad).all()
        total+=grad.reshape(len(ts),*x.shape).double().sum(dim=0)
    return (delta.double()*total/steps).detach()


def checked(fn,x,ref,absolute):
    with torch.no_grad():diff=(fn(x)-fn(ref)).double()
    for n in (32,128,512,2048):
        a=integrate(fn,x,ref,n)
        error=(a.flatten(1).sum(1)-diff).abs()
        fail=error>absolute+.01*diff.abs()
        if not fail.any():break
    fine=integrate(fn,x[:1],ref[:1],2*n)
    delta=(fine-a[:1]).abs().max().item()
    return a.numpy(),dict(steps=n,max_error=error.max().item(),failed=int(fail.sum()),fine_delta=delta,
        fine_flag=delta>absolute+.01*fine.abs().max().item())


def hybrid_base(x,mean,std,s,a):
    raw=x.double()*std+mean
    variance=s*s*(1e-16+a[0])+5*a[1]*raw[:,0].square()+a[2]*raw[:,4].square()+(5/22)*a[3]*raw[:,5].square()
    return variance.sqrt()


def synthetic():
    torch.manual_seed(42);start=time.perf_counter();cpu=time.process_time()
    x=torch.randn(12,8);r=torch.zeros_like(x);w=torch.arange(1,9)
    linear=lambda z:(z*w).sum(-1)
    a=integrate(linear,x,r,32)
    torch.testing.assert_close(a,(x.double()*w))
    cubic=lambda z:z.double().pow(3).sum(-1)
    np.testing.assert_allclose(integrate(cubic,x,r,128),x.double().pow(3),rtol=.0001,atol=1e-6)
    seq=x.reshape(12,4,2);sa=integrate(lambda z:z[:,-1].sum(-1),seq,seq*0,32)
    assert not sa[:,:-1].any() and torch.equal(sa[:,-1],seq[:,-1].double())
    assert (a.abs().sum(1)>=a.sum(1).abs()-1e-12).all()
    pos=lambda z:torch.nn.functional.softplus(z.sum(-1))
    mean=torch.zeros(8,dtype=torch.float64);std=torch.ones_like(mean);coef=torch.tensor([.5,.2,.1,.1]).double()
    b=lambda z:hybrid_base(z,mean,std,1.,coef)
    np.testing.assert_allclose(b(x)**2,.5+x[:,0].double()**2+.1*x[:,4].double()**2+(.5/22)*x[:,5].double()**2,rtol=1e-6)
    hy=lambda z:b(z)*(.3*z[:,1].tanh()).exp()
    for fn in (pos,b,hy):
        q,v=checked(fn,x,r,.00002);assert not v['failed']
    ensemble=lambda z:(hy(z)+pos(z))/2
    np.testing.assert_allclose(integrate(ensemble,x,r,32),(integrate(hy,x,r,32)+integrate(pos,x,r,32))/2,atol=1e-6)
    assert torch.equal(integrate(pos,x,r,32),integrate(pos,x,r,32))
    from lstm import Recurrent
    seq=torch.randn(12,20,8);net=Recurrent(16).eval()
    bench=time.perf_counter();integrate(lambda z:net(z).flatten(),seq,seq*0,32)
    return dict(status='PASS',lstm_12x20x8_32_seconds=time.perf_counter()-bench,seconds=time.perf_counter()-start,
                cpu=time.process_time()-cpu,peak_MiB=peak_mib())


if __name__=='__main__':
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    print(synthetic())
