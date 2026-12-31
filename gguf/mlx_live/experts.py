"""Q4 group-64 short prefill. Stable slot order is restored before FP32 reduction."""

import mlx.core as mx


def project(w, p, x, idx):
    t = x.shape[0]
    if t > 1:
        order = mx.argsort(idx.reshape(-1))
        ids = idx.reshape(-1)[order]
        x = x[order // 8][:, None, :]
    else:
        ids = idx
        x = x[:, None, None, :]

    def call(h, key):
        a = p + "experts." + key
        q, s, b = [w[a + "." + u] for u in "qsb"]
        return mx.gather_qmm(h, q, s, b, rhs_indices=ids, sorted_indices=t > 1,
                             bits=4, group_size=64)

    g, u = mx.split(call(x, "gu"), 2, axis=-1)
    y = call(g * mx.sigmoid(g) * u, "down")
    if t > 1:
        y = y[mx.argsort(order)]
    return y.reshape(t, 8, 1536)


# One SIMD group per token. The group score includes the expert bias, the
# mixture coefficient does not. Each lane owns four neighboring experts.
_router = mx.fast.metal_kernel(
    name="live_route",
    input_names=["scores", "bias"],
    output_names=["chosen", "weights"],
    source="""
    uint tid=thread_position_in_grid.x, lane=tid%32, t=tid/32;
    uint group=lane/4, origin=lane*4;
    float4 z=((const device float4*)scores)[tid]+float4(((const device half4*)bias)[lane]);
    float first=-INFINITY, second=-INFINITY;
    for (uint j=0;j<4;++j) {
        second=max(second,min(first,z[j])); first=max(first,z[j]);
    }
    for (ushort bit=1;bit<=2;bit*=2) {
        float a=simd_shuffle_xor(first,bit), b=simd_shuffle_xor(second,bit);
        second=max(max(second,b),min(first,a));first=max(first,a);
    }
    float value=first+second;
    uint rank=0;
    for (ushort j=0;j<8;j++) {
        float other=simd_shuffle(value,ushort(4*j));
        rank+=uint(other>value || (other==value && j<group));
    }
    if(rank>=4)z=float4(-INFINITY);
    float sum=0, held=0;
    for (uint k=0;k<8;k++) {
        float best=simd_max(max(max(z.x,z.y),max(z.z,z.w)));
        uint win=128;
        for(uint j=0;j<4;j++)if(z[j]==best)win=min(win,origin+j);
        win=simd_min(win);
        float p=scores[t*128+win];
        sum+=p;
        if(lane==k){chosen[t*8+k]=win;held=p;}
        if(win/4==lane) z[win%4]=-INFINITY;
    }
    if(lane<8)weights[t*8+lane]=held*(2.5f/sum);
""",
)


def route(scores, bias):
    if scores.shape[1:] != (128,) or bias.shape != (128,) or bias.dtype != mx.float16:
        raise ValueError("Invalid expert router dimensions or bias dtype")
    n = scores.shape[0]
    return _router(
        inputs=[scores, bias],
        grid=(n * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(n, 8), (n, 8)],
        output_dtypes=[mx.uint32, mx.float32],
    )
