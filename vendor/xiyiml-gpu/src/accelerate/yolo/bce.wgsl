struct Params {
    count: u32, channels: u32, plane: u32, nc: u32,
    anchors: u32, start: u32, offset: u32, gain: f32,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read> labels: array<vec2f>;
@group(0) @binding(3) var<storage, read_write> gradient: array<f32>;
@group(0) @binding(4) var<storage, read_write> partials: array<f32>;
var<workgroup> scratch: array<f32, 256>;

@compute @workgroup_size(256)
fn bce(@builtin(workgroup_id) group: vec3u,
       @builtin(num_workgroups) grid: vec3u,
       @builtin(local_invocation_index) lane: u32) {
    var loss = 0.;
    for (var i = group.x * 256u + lane; i < p.count; i += grid.x * 256u) {
        let channel = i / p.plane;
        let c = channel % p.channels;
        if c < 4u || c >= 4u + p.nc {
            gradient[i] = 0.;
            continue;
        }
        let row = p.start + (channel / p.channels) * p.anchors + i % p.plane;
        let pair = labels[row];
        let y = select(0., pair.y, u32(pair.x) == c - 4u);
        let x = logits[i];
        let e = exp(-abs(x));
        let v = 1. + e;
        // Compensate the rounding of 1+e for confident negative logits.
        let tail = select(log(v) * e / (v - 1.), e, v == 1.);
        loss += select(-x * y, x * (1. - y), x >= 0.) + tail;
        // Preserve the small residual for a positive label and a large
        // positive logit. Forming sigmoid(x)-1 would round it to zero.
        let pos = select(e, 1., x >= 0.) / v;
        let neg = select(1., e, x >= 0.) / v;
        gradient[i] = p.gain * select(pos - y, -neg, y == 1.);
    }
    scratch[lane] = loss;
    for (var stride = 128u; stride > 0u; stride /= 2u) {
        workgroupBarrier();
        if lane < stride {
            scratch[lane] += scratch[lane + stride];
        }
    }
    if lane == 0u {
        partials[p.offset + group.x] = p.gain * scratch[0];
    }
}
