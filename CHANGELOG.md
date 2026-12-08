<!--
SPDX-FileCopyrightText: 2026 James Harton

SPDX-License-Identifier: Apache-2.0
-->

# Change Log

All notable changes to this project will be documented in this file.
See [Conventional Commits](Https://conventionalcommits.org) for commit guidelines.

<!-- changelog -->

## [v0.3.0](https://github.com/beam-bots/bb_estimator_object_detection/compare/v0.2.1...v0.3.0) (2026-12-08)
### Breaking Changes:

* prepare images with `BB.Inference.Image` (#9) by James Harton



## [v0.2.1](https://github.com/beam-bots/bb_estimator_object_detection/compare/v0.2.0...v0.2.1) (2026-12-06)




### Improvements:

* add a `max_rate` option to cap how often frames are examined (#8) by James Harton

* clear the overlay through the estimator's outputs on stop (#7) by James Harton

* make the detection overlay's lifetime configurable, including `:infinity` (#4) (#5) by James Harton

## [v0.2.0](https://github.com/beam-bots/bb_estimator_object_detection/compare/v0.1.0...v0.2.0) (2026-12-02)




### Improvements:

* ship COCO labels as `BB.Estimator.ObjectDetection.Labels` by James Harton

## [v0.1.0](https://github.com/beam-bots/bb_estimator_object_detection/compare/v0.1.0...v0.1.0) (2026-12-01)




### Improvements:

* detect objects in camera frames with any `BB.Inference` model by James Harton
