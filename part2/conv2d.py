import numpy as np
import math

import neuronxcc.nki as nki
import neuronxcc.nki.language as nl
import neuronxcc.nki.isa as nisa
from neuronxcc.nki import baremetal


"""
A fused convolution - maxpool kernel that you need to implement for Part 2.

Parameters:
    X: the input tensor
    W: the weights of the convolution filters.
    bias: the biases of the convolution filters.
    pool_size: the size of the pool filter and pool stride.

expect: X.shape == [batch_size, in_channels, input_height, input_width]
expect: W.shape == [out_channels, in_channels, filter_height, filter_width]
expect: bias.shape == [out_channels]
expect: filter_height == filter_width
expect: pool_size == 1 || pool_size == 2
expect: input_channels % 128 == 0
expect: output_channels % 128 == 0

out_height = input_height - filter_height + 1
out_width = input_width - filter_width + 1

out_pool_height = out_height // pool_size
out_pool_width = out_width // pool_size

The shape of the output should be [batch_size, out_channels, out_pool_height, out_pool_width]

"""
@nki.compiler.skip_middle_end_transformations
@nki.jit
def fused_conv2d_maxpool(X, W, bias, pool_size=1):

    batch_size, in_channels, input_height, input_width = X.shape
    out_channels, in_channels_, filter_height, filter_width = W.shape
    out_channels_ = bias.shape[0]

    assert (
        in_channels_ == in_channels and out_channels_ == out_channels
    ), f"Shape mismatch. {in_channels}, {in_channels_}, {out_channels}, {out_channels_}"

    assert pool_size in (1, 2)
    assert filter_height == filter_width
    assert input_height >= filter_height and input_width >= filter_width

    out_height = input_height - filter_height + 1
    out_width = input_width - filter_width + 1

    out_pool_height = out_height // pool_size
    out_pool_width = out_width // pool_size
    
    # Can assume multiple of 128 to avoid using mask
    assert in_channels % 128 == out_channels % 128 == 0

    # Can assume one PSUM bank can at least fit one row of the pixels
    assert nl.tile_size.gemm_moving_fmax >= out_width

    # Initialize output array
    X_out = nl.ndarray(
        shape=(batch_size, out_channels, out_pool_height, out_pool_width),
        dtype=X.dtype,
        buffer=nl.hbm,
    )

    # Various tiling dimensions (You may want to define more of them)
    c_in_pmax = nl.tile_size.pmax
    n_tiles_c_in = in_channels // c_in_pmax

    # One output-channel tile of weights stays on chip across all images/rows.
    used_width = out_pool_width * pool_size
    for co in nl.affine_range(out_channels // c_in_pmax):
        weights_t = nl.ndarray(
            (c_in_pmax, n_tiles_c_in * filter_height * filter_width * c_in_pmax),
            dtype=W.dtype, buffer=nl.sbuf)
        for ci in nl.affine_range(n_tiles_c_in):
            for fh in nl.affine_range(filter_height):
                for fw in nl.affine_range(filter_width):
                    weight = nl.ndarray((c_in_pmax, c_in_pmax), dtype=W.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(
                        src=W[co*c_in_pmax:(co+1)*c_in_pmax,
                              ci*c_in_pmax:(ci+1)*c_in_pmax, fh, fw], dst=weight)
                    weight_psum = nisa.nc_transpose(weight, engine=nisa.engine.tensor)
                    offset = ((ci * filter_height + fh) * filter_width + fw) * c_in_pmax
                    weights_t[:, offset:offset+c_in_pmax] = nisa.tensor_copy(weight_psum, dtype=W.dtype)
        bias_tile = nl.ndarray((c_in_pmax, 1), dtype=bias.dtype, buffer=nl.sbuf)
        nisa.dma_copy(src=bias[co*c_in_pmax:(co+1)*c_in_pmax], dst=bias_tile)
        for b in nl.affine_range(batch_size):
            for row in nl.affine_range(out_pool_height):
                pooled = nl.full((c_in_pmax, out_pool_width), -np.inf,
                                 dtype=nl.float32, buffer=nl.sbuf)
                for py in nl.sequential_range(pool_size):
                    accum = nl.zeros((c_in_pmax, used_width), dtype=nl.float32, buffer=nl.psum)
                    for ci in nl.sequential_range(n_tiles_c_in):
                        for fh in nl.sequential_range(filter_height):
                            for fw in nl.sequential_range(filter_width):
                                patch = nl.ndarray((c_in_pmax, used_width), dtype=X.dtype, buffer=nl.sbuf)
                                nisa.dma_copy(
                                    src=X[b, ci*c_in_pmax:(ci+1)*c_in_pmax,
                                          row*pool_size+py+fh, fw:fw+used_width], dst=patch)
                                offset = ((ci * filter_height + fh) * filter_width + fw) * c_in_pmax
                                accum += nisa.nc_matmul(weights_t[:, offset:offset+c_in_pmax], patch)
                    row_sbuf = nisa.tensor_copy(accum, dtype=nl.float32)
                    biased = nisa.tensor_scalar(row_sbuf, op0=nl.add, operand0=bias_tile)
                    horizontal = nisa.tensor_reduce(
                        nl.maximum, biased.reshape((c_in_pmax, out_pool_width, pool_size)),
                        axis=(2,))
                    pooled[:, :] = nisa.tensor_tensor(pooled, horizontal, op=nl.maximum)
                output_tile = nisa.tensor_copy(pooled, dtype=X.dtype)
                nisa.dma_copy(
                    src=output_tile,
                    dst=X_out[b, co*c_in_pmax:(co+1)*c_in_pmax, row, :])

    return X_out

