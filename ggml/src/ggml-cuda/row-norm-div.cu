// Ported from unslothai/llama.cpp PR #412 (MIT)
#include "row-norm-div.cuh"
#include "ggml-impl.h"
#include "reduce_rows.cuh"

#include <cstring>

static bool ggml_cuda_elem_overlap_ok(const ggml_tensor * dst, const ggml_tensor * src) {
    const char * d0 = (const char *) dst->data;
    const char * d1 = d0 + ggml_nbytes(dst);
    const char * s0 = (const char *) src->data;
    const char * s1 = s0 + ggml_nbytes(src);
    if (d1 <= s0 || s1 <= d0) {
        return true;
    }
    return d0 == s0 && ggml_is_contiguous(dst) && ggml_is_contiguous(src) && ggml_nelements(dst) == ggml_nelements(src) &&
        dst->type == src->type;
}


// x / f(sum_rows(x)) [* scale + bias], f = SCALE (x*s + b) or CLAMP
// one block per row with the block size of sum_rows_f32_cuda, so the row sum is reduce_row_f32's for the same shape;
// SCALE as scale_f32's FMA, the division as op_div's a / b

template <bool clamp, bool has_scale>
static __global__ void row_norm_div_f32(const float * x_ptr, float * dst_ptr, const int ncols,
        const float p0, const float p1, const float out_scale, const float out_bias) {
    const float * x   = x_ptr;
    float       * dst = dst_ptr;
    const int64_t row = blockIdx.x;

    const float * xr = x + row*ncols;
    const float sum = reduce_row_f32(xr, ncols); // waits for the previous kernel
    __syncthreads();
    ggml_cuda_pdl_lc();

    const float d = clamp ? fminf(fmaxf(sum, p0), p1) : __fmaf_rn(p0, sum, p1);

    for (int col = threadIdx.x; col < ncols; col += blockDim.x) {
        const float v = xr[col] / d;
        dst[row*ncols + col] = has_scale ? __fmaf_rn(out_scale, v, out_bias) : v;
    }
}

int ggml_cuda_match_row_norm_div(const ggml_cgraph * cgraph, int i, ggml_cuda_row_norm_div_match & match, bool check_overlap) {
    if (i + 2 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * sum = cgraph->nodes[i];
    const ggml_tensor * f   = cgraph->nodes[i + 1];
    const ggml_tensor * div = cgraph->nodes[i + 2];
    if (sum->op != GGML_OP_SUM_ROWS || (f->op != GGML_OP_SCALE && f->op != GGML_OP_CLAMP) || div->op != GGML_OP_DIV) {
        return 0;
    }
    const ggml_tensor * x = sum->src[0];
    if (f->src[0] != sum || div->src[0] != x || div->src[1] != f) {
        return 0;
    }
    if (x->type != GGML_TYPE_F32 || sum->type != GGML_TYPE_F32 || f->type != GGML_TYPE_F32 || div->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(div) || !ggml_are_same_shape(x, div) || x->ne[0] > INT_MAX ||
        ggml_nrows(x) > INT_MAX || !ggml_is_contiguous(sum) || !ggml_is_contiguous(f) || ggml_nelements(sum) != ggml_nrows(x)) {
        return 0;
    }

    int n = 3;
    ggml_op ops[5] = { GGML_OP_SUM_ROWS, f->op, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE };
    ggml_tensor * out = cgraph->nodes[i + 2];
    bool has_scale = false;
    if (i + 4 < cgraph->n_nodes) {
        const ggml_tensor * r = cgraph->nodes[i + 3];
        ggml_tensor       * s = cgraph->nodes[i + 4];
        if (r->op == GGML_OP_RESHAPE && r->src[0] == div && s->op == GGML_OP_SCALE && s->src[0] == r &&
            s->type == GGML_TYPE_F32 && ggml_is_contiguous(s) && ggml_nelements(s) == ggml_nelements(div)) {
            n = 5;
            out = s;
            has_scale = true;
        }
    }

    const int outs[1] = { i + n - 1 };
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, outs, 1)) {
        if (n == 5) {
            // the plain division alone
            n = 3;
            out = cgraph->nodes[i + 2];
            has_scale = false;
            const int outs3[1] = { i + 2 };
            if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, outs3, 1)) {
                return 0;
            }
        } else {
            return 0;
        }
    }

    // each thread reads x only at the columns it writes, after the row sum
    if (check_overlap && !ggml_cuda_elem_overlap_ok(out, x)) {
        return 0;
    }

    match.x     = x;
    match.dst   = out;
    match.clamp = f->op == GGML_OP_CLAMP;
    memcpy(&match.p0, (const float *) f->op_params + 0, sizeof(float));
    memcpy(&match.p1, (const float *) f->op_params + 1, sizeof(float));
    match.has_scale = has_scale;
    if (has_scale) {
        memcpy(&match.out_scale, (const float *) out->op_params + 0, sizeof(float));
        memcpy(&match.out_bias,  (const float *) out->op_params + 1, sizeof(float));
    }
    return n;
}

void ggml_cuda_op_row_norm_div(ggml_backend_cuda_context & ctx, const ggml_cuda_row_norm_div_match & match) {
    const ggml_tensor * x = match.x;
    const int     ncols = x->ne[0];
    const int64_t nrows = ggml_nrows(x);

    // the block size of sum_rows_f32_cuda for this shape
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int block_size = (nrows / nsm) < 2 ? 512 : (ncols < 1024 ? 32 : 128);

    const ggml_cuda_kernel_launch_params launch_params =
        ggml_cuda_kernel_launch_params(dim3(nrows, 1, 1), dim3(block_size, 1, 1), 0, ctx.stream());

    auto launch = [&](auto kernel) {
        ggml_cuda_kernel_launch(kernel, launch_params, (const float *) x->data, (float *) match.dst->data, ncols,
            match.p0, match.p1, match.out_scale, match.out_bias);
    };
    if (match.clamp) {
        match.has_scale ? launch(row_norm_div_f32<true, true>) : launch(row_norm_div_f32<true, false>);
    } else {
        match.has_scale ? launch(row_norm_div_f32<false, true>) : launch(row_norm_div_f32<false, false>);
    }
}
