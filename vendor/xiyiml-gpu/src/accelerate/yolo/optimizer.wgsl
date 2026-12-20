// Gradients occupy binding 1. The reduction writes (scale, sum of squares
// divided by scale^2) pairs, so even finite gradients near f32::MAX can
// be clipped. A negative scale marks NaN or infinity.
struct Params {
    offset: u32, pairs: u32, clip_a: f32, clip_b: f32,
    rate: f32, decay: f32, momentum: f32,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<storage, read_write> velocity: array<f32>;
var<workgroup> partial: array<vec2f, 256>;

fn combine(a: vec2f, b: vec2f) -> vec2f {
    if a.x < 0.0 || b.x < 0.0 { return vec2f(-1.0, 0.0); }
    if a.x == 0.0 { return b; }
    if b.x == 0.0 { return a; }
    let large = select(a, b, a.x < b.x);
    let small = select(b, a, a.x < b.x);
    // Some Vulkan drivers implement division via a reciprocal and flush
    // subnormals. Keep the reciprocal in normal range even near f32::MAX.
    let scale = select(1.0, 0.00390625, large.x > 1e36);
    let ratio = (small.x * scale) / max(large.x * scale, 1e-36);
    return vec2f(large.x, large.y + (small.y * ratio) * ratio);
}

@compute @workgroup_size(256)
fn norm(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u,
        @builtin(local_invocation_index) lane: u32) {
    var acc = vec2f(0.0);
    let count = select(arrayLength(&input), p.pairs, p.pairs != 0u);
    for (var i = group.x * 256u + lane; i < count; i += groups.x * 256u) {
        if p.pairs == 0u {
            let bits = bitcast<u32>(input[i]) & 0x7fffffffu;
            if bits >= 0x7f800000u {
                acc = vec2f(-1.0, 0.0);
                break;
            }
            acc = combine(acc, vec2f(bitcast<f32>(bits), 1.0));
        } else {
            acc = combine(acc, vec2f(input[2u * i], input[2u * i + 1u]));
        }
    }
    partial[lane] = acc;
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        workgroupBarrier();
        if lane < stride { partial[lane] = combine(partial[lane], partial[lane + stride]); }
    }
    if lane == 0u {
        let start = 2u * (p.offset + group.x);
        output[start] = partial[0].x;
        output[start + 1u] = partial[0].y;
    }
}

// One scratch buffer is shared by all clipped AdamW updates.
@compute @workgroup_size(256)
fn clip(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x + id.y * 65535u * 256u;
    if i < arrayLength(&input) {
        output[i] = (input[i] * p.clip_a) * p.clip_b;
    }
}

@compute @workgroup_size(256)
fn nesterov(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x + id.y * 65535u * 256u;
    if i >= arrayLength(&input) { return; }
    let w = output[i];
    let grad = (input[i] * p.clip_a) * p.clip_b + p.decay * w;
    let v = p.momentum * velocity[i] + grad;
    velocity[i] = v;
    output[i] = w - p.rate * (grad + p.momentum * v);
}
