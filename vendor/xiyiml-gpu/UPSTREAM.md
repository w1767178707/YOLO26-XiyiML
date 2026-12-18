# XiyiML GPU extension

This directory vendors `src/` from the [XiyiML Vulkan extension v0.1.4-alpha](https://github.com/w1767178707/XiyiML/tree/44dd74c92aad5ebb760b7aefa4169488e842d473/crates/xiyiml-gpu), Apache-2.0, and the upstream license. Its CPU dependency is pinned to the matching crates.io release in place of a path to the upstream workspace.

Local changes are confined to the manifest, `src/accelerate/yolo.rs`, two module exports and `BoundCompute::download` in `src/commands.rs`. They expose the existing BatchNorm2d forward, gradients and running-state synchronization to a custom multi-output graph and permit recording and reading several outputs together. All compute shaders are unchanged.
