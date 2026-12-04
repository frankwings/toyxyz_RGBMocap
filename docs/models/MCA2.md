# MCA2 (MoCapAnything V2): animals and custom rigs

[MoCapAnything V2](https://github.com/phongdaot/MocapAnything) (MCA2) predicts
the joints of a **skeleton you supply** from one video. RGB MoCap offers it as an
optional engine for animals and other non-human rigs: choose a rigged FBX, and
the motion is written on that rig's own joints for FBX and BVH export.

For people, use the other engines. In our tests MCA2 was clearly less accurate
than GEM-X on human clips (limb error, jitter and floor contact).

## What you get and its limits

- One subject, one fixed-camera video, a trim of 4–1,800 frames at 30 fps.
- The skeleton is your rig: names, hierarchy and bone lengths. MCA2's joint
  positions are scaled to the rig, each bone keeps its predicted direction,
  each leg is pulled so its paw reaches the predicted paw (FABRIK), and one
  rotation per joint is solved from the positions. MCA2's own rotation branch is
  not used; on custom rigs it does not follow its position output.
- **The root does not travel.** MCA2 crops every frame to the subject and
  predicts root-relative joints with Y up, so there is no camera or world path.
  RGB MoCap keeps the root horizontally at the origin and places the clip's
  lowest paws on the floor with one constant offset. Motion Correction is not
  available for MCA2 results yet.
- Paws slide more than in the source and may not touch the floor in sitting
  poses.

## Setup

1. Run `install.cmd` on Windows. Run `Setup_SAM31.cmd` too: subject masks come
   from SAM 3.1 (or from a mask video you provide).
2. Close RGB MoCap and run `Setup_MCA2.cmd`. It reviews the terms, then
   downloads the pinned MCA2 source (`c99fb22`, MIT) and a small hash-pinned
   package overlay (Transformers 5.3, scikit-image) into `runtime_mca2/`.
   It reuses the ExMR Python and its CUDA PyTorch; nothing else changes.
3. Choose **MCA2 (Animal / Custom Rig)**, open **Model Manager** and download
   its files: the MCA2 V2 weights (MIT), DINOv2-L (Apache-2.0) and T5-base
   (Apache-2.0), about 2.6 GB. The SAM 3.1 model is listed there as well.

RMBG-1.4 is never downloaded or run: frames use the SAM 3.1 or mask-video
alpha, and the one-time rig reference render uses Blender's transparent
background. Truebones Zoo characters (MCA2's training and demo data) are not
included or needed.

## Your rig

Use an FBX with an armature and a mesh skinned to it. RGB MoCap prepares it
once in Blender 4.5 (the character runtime, or `RGBMOCAP_BLENDER`):

- keeps bones that carry skin weights and their ancestors (IK controls and
  helper leaves are dropped, their weights move to the nearest kept bone) and
  drops an unweighted single-child top bone such as `Root`;
- replaces spaces and other characters a BVH cannot keep in bone names with
  `_` (the result lists every rename);
- converts the rig to MCA2's expected FBX convention and runs MCA2's own
  custom-rig preprocessing (`examples/custom_rig`: skeleton, joint-name
  embeddings, scale, one reference render).

This takes about half a minute to a few minutes per rig and is cached under
`cache/mca2/rigs/`, keyed by the FBX bytes and the facing choice.

**Rig Facing** tells MCA2 which way the character faces, in Blender axes
(Z up). Blender characters usually face **-Y**. **Automatic** uses MCA2's
estimate, then checks it: when joints named like a head, neck, jaw or ear end
up behind the root, the facing is reversed and the log says so. If your rig
has no such names, the check is skipped; set the facing explicitly when the
captured motion moves backwards.

## Reconstruct and export

1. Open the video, choose the trim, select the rig FBX and enter the **Subject**
   prompt for SAM 3.1 (for example `dog`).
2. Click **Reconstruct 3D**. The viewport shows the rig's bones.
3. Export **FBX** or **BVH** (Generic profile, the rig's own rest pose). UE5
   Mannequin, Biped, symmetric rest, the FBX compatibility pass and Blender
   bundles are not offered for MCA2 rigs.

The result folder holds `mca2-world.npy` (per-frame joint-to-world transforms
in metres), `mca2-rig.npz`, the scaled MCA2 prediction `mca2-prediction.npy`,
the masks and `mca2-result.json` (rig facing check, solve report, timings).

CLI:

```bat
RGBMoCapCLI.cmd reconstruct dog.mp4 --model mca2 --mca2-rig MyDog.fbx --mca2-prompt dog --json
RGBMoCapCLI.cmd export <project> --model mca2 --format bvh --output dog.bvh
```

`--mca2-facing` accepts `auto`, `y-` (Blender front), `y+`, `x+`, `x-`, `z+`,
`z-`. `--mca2-mask-video` replaces SAM 3.1 with a white-on-black mask video of
the same source.

## Measured

On an RTX 5090 (Linux worker validation, 134-frame clip, 40-bone dog rig):
masks 29 s with SAM 3.1, first rig preprocessing 31 s, MCA2 inference 10 s,
peak PyTorch allocation 2.7 GB. MCA2 processes at most 301 frames at once; longer
trims run in overlapping windows that are blended.

## Sources and terms

- MoCapAnything V2 source and V2 weights: MIT
  ([source](https://github.com/phongdaot/MocapAnything/blob/c99fb22c2f6001958c73c197065322b98ca0b93b/LICENSE),
  [weights](https://huggingface.co/kehong/MoCapAnythingV2-weights)).
- [DINOv2-L](https://huggingface.co/facebook/dinov2-large) and
  [T5-base](https://huggingface.co/google-t5/t5-base): Apache-2.0.
- MCA2's RMBG-1.4 preprocessing (BRIA licence) is replaced and never loaded.
